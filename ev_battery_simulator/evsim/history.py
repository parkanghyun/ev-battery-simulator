"""Atomic private battery checkpoints and a leakage-safe session ledger.

No transaction is held while a simulation runs. A commit must present its opened
revision, so a stale concurrent run cannot overwrite or double-count history.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import uuid

from .config import ROOT


class HistoryError(ValueError):
    """Invalid history request or incompatible battery identity."""


class HistoryConflict(HistoryError):
    """A different writer has advanced this battery."""


_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z", re.ASCII)
_STATUS = {"running", "completed", "stopped_at_limit", "interrupted", "failed"}
PUBLIC_SUMMARY_FIELDS = (
    "cycle_id","cycle_stage","completed_cycles","last_cycle_id",
    "scenario_id", "duration_s", "lifetime_elapsed_s", "odometer_km",
    "cumulative_charge_ah", "cumulative_discharge_ah", "cumulative_charge_kwh",
    "cumulative_discharge_kwh", "efc_discharge", "soc_bms_pct", "soh_bms_pct",
    "soh_estimation_status", "charge_type", "driving_distance_km",
    "drive_duration_s", "charge_duration_s", "rest_duration_s", "output_path",
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _identifier(value, name="battery_id"):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise HistoryError(f"{name} requires 1..64 ASCII letters, digits, '_' or '-'")
    return value


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise HistoryError("State and summary must be finite JSON values") from exc


class HistoryStore:
    """Stable IDs, transactional state, and per-session history.

    Compatibility should contain chemistry, topology, model version and seed, not
    operating conditions. Cloned candidates must pass parent_battery_id. New IDs
    with identical source compatibility also share a conservative origin group.
    """
    def __init__(self, db_path=None):
        self.path = Path(db_path) if db_path is not None else ROOT / "history" / "batteries.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS batteries (
                    battery_id TEXT PRIMARY KEY,
                    origin_pack_id TEXT NOT NULL,
                    parent_battery_id TEXT,
                    compatibility_json TEXT NOT NULL,
                    compatibility_sha256 TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK(revision >= 0),
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(parent_battery_id) REFERENCES batteries(battery_id)
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    battery_id TEXT NOT NULL,
                    revision_from INTEGER NOT NULL,
                    revision_to INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    snapshot_sha256 TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(battery_id) REFERENCES batteries(battery_id)
                );
                CREATE INDEX IF NOT EXISTS sessions_battery_revision
                    ON sessions(battery_id, revision_to);
            """)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(str(self.path), timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 15000")
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _battery(row, include_snapshot=True):
        if row is None:
            return None
        result = dict(row)
        result["compatibility"] = json.loads(result.pop("compatibility_json"))
        snapshot = result.pop("snapshot_json", None)
        if include_snapshot and snapshot is not None:
            result["snapshot"] = json.loads(snapshot)
        return result

    def get_battery(self, battery_id):
        _identifier(battery_id)
        with self._connect() as db:
            row = db.execute("SELECT * FROM batteries WHERE battery_id = ?", (battery_id,)).fetchone()
        if row is None:
            raise HistoryError(f"Unknown battery: {battery_id}")
        return self._battery(row)

    def list_batteries(self):
        """Inventory only: private snapshots are excluded."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT battery_id, origin_pack_id, parent_battery_id,
                       compatibility_json, compatibility_sha256,
                       revision, created_at, updated_at
                FROM batteries ORDER BY updated_at DESC, battery_id
            """).fetchall()
        return [self._battery(row, include_snapshot=False) for row in rows]

    def open_session(self, battery_id, compatibility, initial_state=None, *, parent_battery_id=None):
        """Read state or create revision zero without a long-lived reservation.

        New records require initial_state. Clones may omit it to copy the parent.
        The returned session_id can be reused for running checkpoints, followed by
        one terminal commit. Incompatible resumes never reset a stored battery.
        """
        _identifier(battery_id)
        if not isinstance(compatibility, dict) or not compatibility:
            raise HistoryError("A nonempty compatibility object is required")
        encoded = _json(compatibility)
        fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        initial = _json(initial_state) if initial_state is not None else None
        if parent_battery_id is not None:
            _identifier(parent_battery_id, "parent_battery_id")
            if parent_battery_id == battery_id:
                raise HistoryError("A battery cannot be its own parent")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM batteries WHERE battery_id = ?", (battery_id,)).fetchone()
            if row is None:
                parent = None
                if parent_battery_id is not None:
                    parent = db.execute("SELECT * FROM batteries WHERE battery_id = ?",
                                        (parent_battery_id,)).fetchone()
                    if parent is None:
                        raise HistoryError(f"Unknown parent battery: {parent_battery_id}")
                    if parent["compatibility_json"] != encoded:
                        raise HistoryError("Parent chemistry/topology/model/seed is incompatible")
                    if initial is None:
                        initial = parent["snapshot_json"]
                if initial is None:
                    raise HistoryError("New batteries require an initial_state")
                origin = parent["origin_pack_id"] if parent is not None else "evpack_" + fingerprint[:24]
                now = _now()
                db.execute("INSERT INTO batteries VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?)",
                           (battery_id, origin, parent_battery_id, encoded,
                            fingerprint, initial, now, now))
                row = db.execute("SELECT * FROM batteries WHERE battery_id = ?", (battery_id,)).fetchone()
            elif row["compatibility_json"] != encoded:
                raise HistoryError("Stored chemistry/topology/model/seed is incompatible; use a new battery ID")
            elif parent_battery_id is not None and row["parent_battery_id"] != parent_battery_id:
                raise HistoryError("A stored battery's parent cannot be changed")
            result = self._battery(row)
        result["session_id"] = uuid.uuid4().hex
        return result

    def commit_session(self, battery_id, expected_revision, snapshot, summary, status, *, session_id=None):
        """Save checkpoint and ledger atomically; return the committed revision.

        An exact retry is idempotent. A running session can be checkpointed again;
        terminal sessions cannot be rewritten. Invalid state never advances history.
        """
        _identifier(battery_id)
        if type(expected_revision) is not int or expected_revision < 0:
            raise HistoryError("expected_revision must be a nonnegative integer")
        if status not in _STATUS:
            raise HistoryError(f"Unsupported session status: {status}")
        if not isinstance(summary, dict):
            raise HistoryError("summary must be a JSON object")
        snapshot_json, summary_json = _json(snapshot), _json(summary)
        digest = hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest()
        session_id = _identifier(session_id or uuid.uuid4().hex, "session_id")
        now = _now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            battery = db.execute("SELECT * FROM batteries WHERE battery_id = ?", (battery_id,)).fetchone()
            if battery is None:
                raise HistoryError(f"Unknown battery: {battery_id}")
            existing = db.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if existing is not None:
                if existing["battery_id"] != battery_id:
                    raise HistoryConflict("session_id belongs to another battery")
                if (existing["snapshot_sha256"] == digest and existing["summary_json"] == summary_json
                        and existing["status"] == status):
                    return existing["revision_to"]
                if existing["status"] != "running":
                    raise HistoryConflict("A terminal session cannot be overwritten")
                if existing["revision_to"] != expected_revision:
                    raise HistoryConflict("Session checkpoint revision is stale")
            if battery["revision"] != expected_revision:
                raise HistoryConflict("Battery advanced in another session; reopen before continuing")
            revision = expected_revision + 1
            db.execute("""
                UPDATE batteries SET snapshot_json = ?, revision = ?, updated_at = ?
                WHERE battery_id = ? AND revision = ?
            """, (snapshot_json, revision, now, battery_id, expected_revision))
            if existing is None:
                db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (session_id, battery_id, expected_revision, revision, status,
                            summary_json, digest, now, now))
            else:
                db.execute("""
                    UPDATE sessions SET revision_to = ?, status = ?, summary_json = ?,
                        snapshot_sha256 = ?, updated_at = ? WHERE session_id = ?
                """, (revision, status, summary_json, digest, now, session_id))
        return revision

    def sessions(self, battery_id):
        """Ledger without private checkpoints. Summary is unfiltered for callers."""
        _identifier(battery_id)
        with self._connect() as db:
            rows = db.execute("SELECT * FROM sessions WHERE battery_id = ? ORDER BY revision_to",
                              (battery_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["summary"] = json.loads(item.pop("summary_json"))
            item.pop("snapshot_sha256", None)
            result.append(item)
        return result

    def export_history_csv(self, battery_id, path):
        """Export an observation/counter allowlist; unknown keys stay private."""
        battery = self.get_battery(battery_id)
        fields = ("battery_id", "origin_pack_id", "session_id", "revision_from", "revision_to",
                  "status", "recorded_at", "updated_at", *PUBLIC_SUMMARY_FIELDS)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for entry in self.sessions(battery_id):
                summary = entry.pop("summary")
                row = dict(entry, origin_pack_id=battery["origin_pack_id"])
                row.update({key: summary[key] for key in PUBLIC_SUMMARY_FIELDS
                            if key in summary and isinstance(summary[key], (str, int, float, bool, type(None)))})
                writer.writerow(row)
        return path

