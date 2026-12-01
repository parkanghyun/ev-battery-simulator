"""Crash-consistent, private simulation checkpoints and observation chunks.

The journal is the recovery authority. A caller commits a complete physical/BMS
and execution checkpoint together with every newly observed row in one SQLite
transaction, and only then mirrors its battery snapshot to HistoryStore. On
restart the caller first reconciles that mirror to the journal's target; it must
never advance the plant again merely because the mirror commit was interrupted.

Only finite JSON data is accepted. No pickle, imported code, or network resource
is needed to restore a run. SQLite DELETE journaling with synchronous=FULL makes
an interrupted transaction visible as either the previous or new complete save.
The last few *unsaved* intervals may require recomputation after an abrupt exit.

Each run is one unfinished simulation segment/cycle. Once its final CSV archive
is verified, finalize() may discard that run's duplicate working chunks. It keeps
the terminal checkpoint, sequence, digest chain, and archive fingerprint. SQLite
reuses the freed pages for later cycles; it does not need a blocking VACUUM.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import zlib


class JournalError(ValueError):
    """Invalid or incompatible private simulation journal."""


class JournalConflict(JournalError):
    """Another writer advanced this run, or a retry changed its content."""


class JournalCorruption(JournalError):
    """Stored bytes, sequence, or digest chain do not agree."""


_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z", re.ASCII)
_EMPTY_CHAIN = hashlib.sha256(b"").hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _identifier(run_id):
    if not isinstance(run_id, str) or not _ID.fullmatch(run_id):
        raise JournalError("run_id needs1..128 ASCII letters, digits, '_' or '-'")
    return run_id


def _json_bytes(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise JournalError("Checkpoint/chunk data must be finite JSON") from exc


def _packed(value):
    raw = _json_bytes(value)
    return gzip.compress(raw, compresslevel=1, mtime=0), hashlib.sha256(raw).hexdigest(), raw


def _unpack(blob, expected, label):
    try:
        raw = gzip.decompress(blob)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise JournalCorruption(f"{label} SHA256 mismatch")
        def invalid_constant(value):
            raise JournalCorruption(f"Non-finite {label}: {value}")
        return json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)
    except JournalCorruption:
        raise
    except (OSError, EOFError, zlib.error, UnicodeError, json.JSONDecodeError, TypeError) as exc:
        raise JournalCorruption(f"Unreadable compressed {label}") from exc


def _commit_hash(checkpoint_hash, delta_hash, status):
    return hashlib.sha256(_json_bytes([checkpoint_hash, delta_hash, status])).hexdigest()


def _chain(previous, commit_hash):
    return hashlib.sha256((previous + commit_hash).encode("ascii")).hexdigest()


class DurableJournal:
    """Transactional per-cycle working data, independent of public CSV exports.

    ``open_run`` starts at sequence0. ``commit(..., expected_seq=n)`` appends
    sequence n+1. A byte-identical retry is idempotent even if its first response
    was lost. A stale writer with different contents raises JournalConflict.
    ``load()['checkpoint']`` is None until a checkpoint is supplied. Its ``seq``
    alias equals ``last_seq``. ``iter_deltas`` yields ``{'seq': n, 'delta': ...}``.

    A checkpoint may carry any caller-owned runtime state, including current
    phase position, counters, RNG, raw stream offsets, and HistoryStore mirror
    transaction details. This class does not interpret or modify that state.
    """

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS durable_runs (
                    run_id TEXT PRIMARY KEY,
                    signature TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    last_seq INTEGER NOT NULL DEFAULT 0 CHECK(last_seq>=0),
                    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN('active','archived')),
                    checkpoint_blob BLOB,
                    checkpoint_sha256 TEXT,
                    checkpoint_status TEXT NOT NULL DEFAULT 'running',
                    last_commit_sha256 TEXT,
                    chain_sha256 TEXT NOT NULL,
                    payloads_retained INTEGER NOT NULL DEFAULT 1 CHECK(payloads_retained IN(0,1)),
                    archive_fingerprint_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS durable_chunks (
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL CHECK(seq>0),
                    checkpoint_blob BLOB NOT NULL,
                    checkpoint_sha256 TEXT NOT NULL,
                    delta_blob BLOB NOT NULL,
                    delta_sha256 TEXT NOT NULL,
                    checkpoint_status TEXT NOT NULL,
                    commit_sha256 TEXT NOT NULL,
                    chain_sha256 TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY(run_id,seq),
                    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id)
                );
            """)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _row(db, run_id):
        row = db.execute("SELECT * FROM durable_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise JournalError(f"Unknown durable run: {run_id}")
        return row

    def open_run(self, run_id, signature, metadata=None, initial_checkpoint=None):
        _identifier(run_id)
        if not isinstance(signature, str) or not signature or len(signature)>1024:
            raise JournalError("A non-empty config/model signature is required")
        if metadata is not None and not isinstance(metadata, dict):
            raise JournalError("metadata must be a JSON object")
        if initial_checkpoint is not None and not isinstance(initial_checkpoint, dict):
            raise JournalError("initial_checkpoint must be a JSON object")
        encoded_metadata = _json_bytes(metadata or {}).decode("utf-8")
        packed = _packed(initial_checkpoint) if initial_checkpoint is not None else (None, None, None)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM durable_runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                now = _now()
                db.execute("""INSERT INTO durable_runs
                    (run_id,signature,metadata_json,checkpoint_blob,checkpoint_sha256,
                     chain_sha256,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)""",
                    (run_id, signature, encoded_metadata, packed[0], packed[1], _EMPTY_CHAIN, now, now))
            elif row["signature"] != signature:
                raise JournalError("Durable checkpoint config/model signature mismatch; refusing reset")
        return self.load(run_id, signature=signature)

    def load(self, run_id, signature=None):
        _identifier(run_id)
        with self._connect() as db:
            row = self._row(db, run_id)
            if signature is not None and row["signature"] != signature:
                raise JournalError("Durable checkpoint config/model signature mismatch")
            checkpoint = (_unpack(row["checkpoint_blob"], row["checkpoint_sha256"], "checkpoint")
                          if row["checkpoint_blob"] is not None else None)
            if row["last_seq"] and row["payloads_retained"]:
                chunk = db.execute("SELECT * FROM durable_chunks WHERE run_id=? AND seq=?",
                                   (run_id, row["last_seq"])).fetchone()
                if chunk is None or any(chunk[name] != row[name] for name in
                    ("checkpoint_sha256", "chain_sha256", "checkpoint_status")):
                    raise JournalCorruption("Latest checkpoint and chunk disagree")
                if chunk["commit_sha256"] != row["last_commit_sha256"]:
                    raise JournalCorruption("Latest commit digest disagrees")
            return dict(run_id=run_id, signature=row["signature"],
                        metadata=json.loads(row["metadata_json"]),
                        seq=row["last_seq"], last_seq=row["last_seq"], status=row["status"],
                        checkpoint_status=row["checkpoint_status"], checkpoint=checkpoint,
                        chain_sha256=row["chain_sha256"],
                        payloads_retained=bool(row["payloads_retained"]),
                        archive_fingerprint=(json.loads(row["archive_fingerprint_json"])
                            if row["archive_fingerprint_json"] is not None else None),
                        created_at=row["created_at"], updated_at=row["updated_at"])

    def commit(self, run_id, expected_seq, checkpoint, delta, status=None):
        _identifier(run_id)
        if type(expected_seq) is not int or expected_seq<0:
            raise JournalError("expected_seq must be a non-negative integer")
        if not isinstance(checkpoint, dict) or not isinstance(delta, dict):
            raise JournalError("checkpoint and delta must be JSON objects")
        status = status if status is not None else checkpoint.get("status", "running")
        if not isinstance(status, str) or not status or len(status)>128:
            raise JournalError("checkpoint status must be a non-empty short string")
        cp_blob, cp_hash, _ = _packed(checkpoint)
        delta_blob, delta_hash, _ = _packed(delta)
        digest = _commit_hash(cp_hash, delta_hash, status)
        seq = expected_seq+1
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            run = self._row(db, run_id)
            existing = db.execute("SELECT commit_sha256 FROM durable_chunks WHERE run_id=? AND seq=?",
                                  (run_id, seq)).fetchone()
            if existing is not None:
                if existing["commit_sha256"] == digest:
                    return seq
                raise JournalConflict("Checkpoint retry changed its chunk/checkpoint content")
            if run["status"] != "active":
                raise JournalConflict("Archived runs cannot append; use the verified CSV archive")
            if run["last_seq"] != expected_seq:
                raise JournalConflict("Durable run advanced; reload before committing")
            chained = _chain(run["chain_sha256"], digest)
            now = _now()
            db.execute("""INSERT INTO durable_chunks VALUES(?,?,?,?,?,?,?,?,?,?)""",
                       (run_id, seq, cp_blob, cp_hash, delta_blob, delta_hash, status, digest, chained, now))
            db.execute("""UPDATE durable_runs SET last_seq=?,checkpoint_blob=?,checkpoint_sha256=?,
                checkpoint_status=?,last_commit_sha256=?,chain_sha256=?,updated_at=? WHERE run_id=?""",
                (seq, cp_blob, cp_hash, status, digest, chained, now, run_id))
        return seq

    def iter_deltas(self, run_id, through_seq=None):
        """Read and validate ordered chunks up to one committed snapshot.

        The caller should pass its loaded last_seq if another writer might run.
        Once payloads are purged, reconstruction must use the verified archive;
        yielding an empty stream would silently discard recorded observations.
        """
        _identifier(run_id)
        with self._connect() as db:
            run = self._row(db, run_id)
            limit = run["last_seq"] if through_seq is None else through_seq
            if type(limit) is not int or not 0<=limit<=run["last_seq"]:
                raise JournalError("through_seq must identify a committed sequence")
            if not run["payloads_retained"] and limit:
                raise JournalError("Working chunks finalized; read the fingerprinted CSV archive")
            previous = _EMPTY_CHAIN
            expected = 1
            cursor = db.execute("SELECT * FROM durable_chunks WHERE run_id=? AND seq<=? ORDER BY seq",
                                (run_id, limit))
            for row in cursor:
                if row["seq"] != expected:
                    raise JournalCorruption("Missing or out-of-order observation chunk")
                _unpack(row["checkpoint_blob"], row["checkpoint_sha256"], f"checkpoint{expected}")
                delta = _unpack(row["delta_blob"], row["delta_sha256"], f"chunk{expected}")
                digest = _commit_hash(row["checkpoint_sha256"], row["delta_sha256"], row["checkpoint_status"])
                previous = _chain(previous, digest)
                if digest != row["commit_sha256"] or previous != row["chain_sha256"]:
                    raise JournalCorruption("Observation checkpoint digest chain mismatch")
                yield dict(seq=expected, delta=delta)
                expected += 1
            if expected != limit+1:
                raise JournalCorruption("Missing final observation chunk")
            if limit == run["last_seq"] and previous != run["chain_sha256"]:
                raise JournalCorruption("Run digest chain mismatch")

    iter_chunks = iter_deltas

    def finalize(self, run_id, archive_fingerprint, purge_chunks=True):
        """Mark a verified completed archive; never delete the archive itself.

        The caller, which knows its archive layout, must verify those files
        before supplying their fingerprint. This module cannot verify arbitrary
        external archive paths on its behalf. Calling again with the same
        fingerprint and purge_chunks=True explicitly compacts retained working
        chunks after the caller has revalidated archive durability.
        """
        _identifier(run_id)
        if not archive_fingerprint:
            raise JournalError("A verified archive fingerprint is required")
        encoded = _json_bytes(archive_fingerprint).decode("utf-8")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            run = self._row(db, run_id)
            if run["status"] == "archived":
                if run["archive_fingerprint_json"] != encoded:
                    raise JournalConflict("Finalized archive fingerprint changed")
                if purge_chunks and run["payloads_retained"]:
                    if run["checkpoint_status"] != "completed":
                        raise JournalCorruption("Archived checkpoint is not terminal/completed")
                    _unpack(run["checkpoint_blob"], run["checkpoint_sha256"], "terminal checkpoint")
                    db.execute("DELETE FROM durable_chunks WHERE run_id=?", (run_id,))
                    db.execute("""UPDATE durable_runs SET payloads_retained=0,updated_at=?
                                  WHERE run_id=?""", (_now(), run_id))
                return
            if not run["last_seq"] or run["checkpoint_status"] != "completed":
                raise JournalError("Only a completed simulation segment can be finalized")
            # Check its latest state before discarding duplicate working data.
            _unpack(run["checkpoint_blob"], run["checkpoint_sha256"], "terminal checkpoint")
            if purge_chunks:
                db.execute("DELETE FROM durable_chunks WHERE run_id=?", (run_id,))
            db.execute("""UPDATE durable_runs SET status='archived',archive_fingerprint_json=?,
                payloads_retained=?,updated_at=? WHERE run_id=?""",
                (encoded, 0 if purge_chunks else 1, _now(), run_id))

    def purge_archived(self, run_id, archive_fingerprint):
        """Compact a previously finalized archive, preserving its recovery anchor.

        This stricter spelling cannot finalize an active run by accident. The
        caller must first fsync/revalidate that archive and establish a later
        durable checkpoint before relinquishing its redundant working chunks.
        """
        state = self.load(run_id)
        if state["status"] != "archived":
            raise JournalError("Only previously archived working chunks can be purged")
        return self.finalize(run_id, archive_fingerprint, purge_chunks=True)
