"""Opt-in, exact DFN run cursor and append-only observation journal.

Only accepted intervals are committed. The complete numerical plant, BMS/RNG,
phase cursor and every retained output prefix share one SQLite transaction.
This is a private study journal, not a migration of the ordinary history DB.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib


STREAM_KEYS = ("observations", "private_truth", "cell_samples", "thermal_events",
               "power_control_events", "regen_limit_events", "drive_events", "soh_records")


class DurableRunError(ValueError):
    pass


class DurablePause(Exception):
    pass


def _json(value):
    def convert(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        if hasattr(item, "item"):
            return item.item()
        raise TypeError(type(item).__name__)
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False, default=convert).encode("utf-8")


def _encode(value):
    encoded = zlib.compress(_json(value), level=1)
    return encoded, hashlib.sha256(encoded).hexdigest()


def _decode(encoded, checksum):
    if hashlib.sha256(encoded).hexdigest() != checksum:
        raise DurableRunError("Durable journal checksum mismatch; preserved data must be inspected")
    return json.loads(zlib.decompress(encoded))


def durable_status(path):
    """Read progress without constructing/opening a writable journal."""
    path = Path(path)
    if not path.is_file():
        return None
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        row = dict(db.execute("SELECT revision,status,summary,updated_utc FROM runtime WHERE singleton=1").fetchone())
        summary = json.loads(row["summary"])
        row.update(summary)
        row["summary"] = summary
        row["stream_counts"] = {r["stream"]:r["n"] for r in db.execute("SELECT stream,SUM(row_count) AS n FROM chunks GROUP BY stream")}
        return row
    finally:
        db.close()


class DurableRunJournal:
    def __init__(self, path, config, *, source_manifest, initial_state=None,
                 origin_pack_id=None, pause_path=None, save_interval_s=10,
                 retain_diagnostics=False, stop_check=None, on_checkpoint=None):
        if config.get("battery", {}).get("model") != "DFN" or not config.get("lifetime", {}).get("enabled"):
            raise DurableRunError("Durable studies require an explicit persistent DFN configuration")
        if not isinstance(source_manifest, dict) or not source_manifest:
            raise DurableRunError("A nonempty frozen source manifest is required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pause_path = Path(pause_path) if pause_path is not None else None
        self.save_interval_s = float(save_interval_s)
        if not 0 < self.save_interval_s <= 60:
            raise DurableRunError("Journal save interval must be within (0, 60] wall seconds")
        self.retain_diagnostics = bool(retain_diagnostics)
        self.stop_check = stop_check
        self.on_checkpoint = on_checkpoint
        self._counts = {key: 0 for key in STREAM_KEYS}
        identity = _json(dict(schema=1, config=config, source_manifest=source_manifest,
                              retain_diagnostics=self.retain_diagnostics))
        initial_blob, initial_sha = _encode(initial_state or {})
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS identity (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    identity BLOB NOT NULL, initial_state BLOB NOT NULL,
                    initial_sha TEXT NOT NULL, origin_pack_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runtime (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    revision INTEGER NOT NULL, status TEXT NOT NULL,
                    state BLOB, state_sha TEXT, summary TEXT NOT NULL,
                    result BLOB, result_sha TEXT, updated_utc TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    stream TEXT NOT NULL, start_index INTEGER NOT NULL,
                    row_count INTEGER NOT NULL, payload BLOB NOT NULL,
                    payload_sha TEXT NOT NULL, PRIMARY KEY(stream,start_index));
            """)
            existing = db.execute("SELECT * FROM identity WHERE singleton=1").fetchone()
            if existing is None:
                if not origin_pack_id:
                    raise DurableRunError("A stable study origin_pack_id is required for a new journal")
                db.execute("INSERT INTO identity VALUES (1,?,?,?,?)",
                           (identity, initial_blob, initial_sha, str(origin_pack_id)))
                db.execute("INSERT INTO runtime VALUES (1,0,'new',NULL,NULL,'{}',NULL,NULL,?)", (self._now(),))
            elif bytes(existing["identity"]) != identity:
                raise DurableRunError("Durable journal configuration/source manifest differs; refusing forced resume")
            elif ((initial_state is not None and _json(_decode(existing["initial_state"],existing["initial_sha"])) != _json(initial_state))
                  or (origin_pack_id is not None and str(origin_pack_id) != existing["origin_pack_id"])):
                raise DurableRunError("Durable journal initial lineage differs; refusing forced resume")
            row = db.execute("SELECT * FROM identity WHERE singleton=1").fetchone()
            self.initial_state = _decode(row["initial_state"], row["initial_sha"])
            self.origin_pack_id = row["origin_pack_id"]
            record = db.execute("SELECT * FROM runtime WHERE singleton=1").fetchone()
            self.revision = record["revision"]
            for row in db.execute("SELECT stream,SUM(row_count) AS n FROM chunks GROUP BY stream"):
                if row["stream"] not in self._counts:
                    raise DurableRunError("Unknown journal stream")
                self._counts[row["stream"]] = row["n"]

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA busy_timeout=30000")
        try:
            with db:
                yield db
        finally:
            db.close()

    def interruption(self, observation):
        if self.pause_path is not None and self.pause_path.exists():
            return "paused", "Pause requested; exact accepted interval and output prefix saved"
        if self.stop_check is not None:
            reason = self.stop_check(observation)
            if reason:
                if isinstance(reason, dict):
                    status = reason.get("status", "stopped_at_limit")
                    if status not in ("paused", "stopped_at_limit"):
                        raise DurableRunError("Unknown stop-check status")
                    return status, str(reason["reason"])
                return "stopped_at_limit", str(reason)
        return None

    def info(self):
        return durable_status(self.path)

    def load(self):
        with self._connect() as db:
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise DurableRunError("SQLite integrity check failed; journal preserved")
            record = db.execute("SELECT * FROM runtime WHERE singleton=1").fetchone()
            if record["revision"] != self.revision:
                raise DurableRunError("A different writer advanced this journal")
            streams = {key: [] for key in STREAM_KEYS}
            for row in db.execute("SELECT * FROM chunks ORDER BY stream,start_index"):
                target = streams[row["stream"]]
                if row["start_index"] != len(target):
                    raise DurableRunError("Noncontiguous observation prefix in durable journal")
                values = _decode(row["payload"], row["payload_sha"])
                if len(values) != row["row_count"]:
                    raise DurableRunError("Journal chunk length differs from manifest")
                target.extend(values)
            self._counts = {key: len(value) for key, value in streams.items()}
            state = _decode(record["state"], record["state_sha"]) if record["state"] is not None else None
            result = _decode(record["result"], record["result_sha"]) if record["result"] is not None else None
        return dict(state=state, streams=streams, result=result, status=record["status"])

    def load_result(self):
        value = self.load()
        if value["status"] not in ("completed", "stopped_at_limit") or value["result"] is None:
            return None
        return {**value["result"], **value["streams"]}

    def save(self, state, streams, status, summary, result=None):
        if set(streams) != set(STREAM_KEYS):
            raise DurableRunError("Durable stream set changed")
        payload, checksum = _encode(state)
        if result is not None:
            result = {key: value for key, value in result.items() if key not in STREAM_KEYS}
            result_blob, result_sha = _encode(result)
        else:
            result_blob = result_sha = None
        additions = []
        for key, values in streams.items():
            old = self._counts[key]
            if len(values) < old:
                raise DurableRunError("A committed output prefix cannot be shortened")
            if len(values) > old:
                blob, sha = _encode(values[old:])
                additions.append((key, old, len(values)-old, blob, sha))
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT revision FROM runtime WHERE singleton=1").fetchone()[0]
            if current != self.revision:
                raise DurableRunError("A different writer advanced this journal")
            db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?)", additions)
            db.execute("UPDATE runtime SET revision=?,status=?,state=?,state_sha=?,summary=?,result=?,result_sha=?,updated_utc=? WHERE singleton=1",
                       (current+1, str(status), payload, checksum, _json(summary).decode(), result_blob, result_sha, self._now()))
        self.revision += 1
        self._counts = {key: len(value) for key, value in streams.items()}
        if self.on_checkpoint is not None:
            self.on_checkpoint(self.info())

