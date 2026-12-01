"""Atomic checkpoint plus observation journal, confined to the new project."""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from .checkpoint import canonical_json, content_hash, finite_json

ROOT = Path(__file__).resolve().parents[1]


def confined(path: str | Path) -> Path:
    result = Path(path).resolve()
    if not result.is_relative_to(ROOT) or result == ROOT:
        raise ValueError("Output must be inside the new electrochemical project.")
    return result


class RunStore:
    def __init__(self, path: Path):
        path = confined(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), "
                        "signature TEXT NOT NULL, metadata TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS samples (seq INTEGER PRIMARY KEY, "
                        "checkpoint TEXT NOT NULL, observation TEXT NOT NULL)")

    def open(self, metadata: dict, initial_checkpoint: dict, observation: dict) -> dict:
        finite_json(metadata)
        signature = content_hash(metadata)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old = self.db.execute("SELECT signature FROM run WHERE id=1").fetchone()
            if old is None:
                self.db.execute("INSERT INTO run VALUES (1,?,?)", (signature, canonical_json(metadata)))
                self.db.execute("INSERT INTO samples VALUES (0,?,?)",
                                (canonical_json(initial_checkpoint), canonical_json(observation)))
            elif old[0] != signature:
                raise ValueError("Saved run belongs to a different model or protocol.")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return self.latest()

    def latest(self) -> dict:
        row = self.db.execute("SELECT seq, checkpoint, observation FROM samples "
                              "ORDER BY seq DESC LIMIT 1").fetchone()
        if row is None:
            raise ValueError("Run has no initial state.")
        return {"seq": row[0], "checkpoint": json.loads(row[1]), "observation": json.loads(row[2])}

    def commit(self, expected_seq: int, checkpoint: dict, observation: dict) -> int:
        checkpoint_json, observation_json = canonical_json(checkpoint), canonical_json(observation)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            latest = self.latest()
            if latest["seq"] != expected_seq:
                raise ValueError("Stale writer: saved sequence changed.")
            previous_t = latest["observation"]["time_s"]
            if observation["time_s"] <= previous_t:
                raise ValueError("Observation time must advance exactly once.")
            sequence = expected_seq + 1
            self.db.execute("INSERT INTO samples VALUES (?,?,?)",
                            (sequence, checkpoint_json, observation_json))
            self.db.execute("COMMIT")
            return sequence
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def export_csv(self, path: Path) -> int:
        path = confined(path)
        rows = self.db.execute("SELECT observation FROM samples ORDER BY seq")
        temporary = path.with_suffix(path.suffix + ".tmp")
        count = 0
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = None
            for (serialized,) in rows:
                row = json.loads(serialized)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                count += 1
        temporary.replace(path)
        return count

    def close(self) -> None:
        self.db.close()
