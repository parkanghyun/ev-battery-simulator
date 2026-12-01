"""Durable HTTP handoff for six-field live battery observations."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zlib

from .public_output import RAW_FIELDS


TOKEN_ENV = "EVSIM_TELEMETRY_TOKEN"
MAX_BODY = 4096
MAX_SQLITE_INT = (1 << 63) - 1
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")
ROW_KEYS = frozenset(RAW_FIELDS)


class TelemetryConflict(ValueError):
    """A committed delivery key was reused for a different row."""


class DeliveryError(RuntimeError):
    """A row remains pending because its HTTP delivery was not acknowledged."""


def validate_row(row):
    if not isinstance(row, dict) or row.keys() != ROW_KEYS:
        raise ValueError("Telemetry must contain exactly the six pack observation fields")
    vehicle_id, cycle_id = row["vehicle_id"], row["cycle_id"]
    if not isinstance(vehicle_id, str) or not ID_PATTERN.fullmatch(vehicle_id):
        raise ValueError("Invalid vehicle_id")
    if type(cycle_id) is not int or not 0 <= cycle_id <= MAX_SQLITE_INT:
        raise ValueError("cycle_id must be a non-negative integer")
    result = dict(vehicle_id=vehicle_id, cycle_id=cycle_id)
    for name in RAW_FIELDS[2:]:
        value = row[name]
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{name} must be a finite number")
        result[name] = float(value) if value else 0.0
    if result["timestamp_s"] < 0 or result["voltage_v"] <= 0 or result["temperature_c"] <= -273.15:
        raise ValueError("Invalid telemetry timestamp, pack voltage or temperature")
    return result


def _validate_identity(run_id, seq):
    if not isinstance(run_id, str) or not ID_PATTERN.fullmatch(run_id):
        raise ValueError("Invalid run ID")
    if type(seq) is not int or not 0 <= seq <= MAX_SQLITE_INT:
        raise ValueError("Sequence must be a non-negative integer")


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_object(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate field in telemetry JSON")
    return result


def _insert_row(db, table, run_id, seq, payload):
    inserted = db.execute(f"INSERT INTO {table}(run_id, seq, payload) VALUES (?, ?, ?) "
                          "ON CONFLICT(run_id, seq) DO NOTHING",
                          (run_id, seq, payload))
    if inserted.rowcount:
        return True
    existing, = db.execute(f"SELECT payload FROM {table} WHERE run_id = ? AND seq = ?",
                           (run_id, seq)).fetchone()
    if existing != payload:
        raise TelemetryConflict("The run ID and sequence already identify a different observation")
    return False


@dataclass(frozen=True)
class PendingTelemetry:
    run_id: str
    seq: int
    row: dict


class LiveOutbox:
    """Keep accepted rows and the optional latest checkpoint in one transaction."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS telemetry_outbox (
                    run_id TEXT NOT NULL, seq INTEGER NOT NULL, payload TEXT NOT NULL,
                    sent INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_id, seq)
                );
                CREATE TABLE IF NOT EXISTS telemetry_checkpoint (
                    run_id TEXT PRIMARY KEY, seq INTEGER NOT NULL, state BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS telemetry_pending ON telemetry_outbox(sent);
            """)

    def enqueue(self, run_id, seq, row, *, checkpoint=None):
        _validate_identity(run_id, seq)
        payload = _encode(validate_row(row))
        if checkpoint is not None and not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must be an object")
        state = zlib.compress(_encode(checkpoint).encode("utf-8"), level=1) if checkpoint is not None else None
        with closing(sqlite3.connect(self.path)) as db, db:
            added = _insert_row(db, "telemetry_outbox", run_id, seq, payload)
            if added and state is not None:
                db.execute("""
                    INSERT INTO telemetry_checkpoint VALUES (?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET seq = excluded.seq, state = excluded.state
                    WHERE excluded.seq > telemetry_checkpoint.seq
                """, (run_id, seq, state))
        return added

    def latest_checkpoint(self, run_id):
        _validate_identity(run_id, 0)
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT seq, state FROM telemetry_checkpoint WHERE run_id = ?", (run_id,)).fetchone()
        return (row[0], json.loads(zlib.decompress(row[1]))) if row else None

    def pending(self, limit=100):
        if type(limit) is not int or not 1 <= limit <= MAX_SQLITE_INT:
            raise ValueError("Delivery limit must be a positive integer")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT run_id, seq, payload FROM telemetry_outbox WHERE sent = 0 ORDER BY rowid LIMIT ?",
                              (limit,)).fetchall()
        return [PendingTelemetry(run_id, seq, json.loads(payload)) for run_id, seq, payload in rows]

    def mark_sent(self, run_id, seq):
        _validate_identity(run_id, seq)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE telemetry_outbox SET sent = 1 WHERE run_id = ? AND seq = ?", (run_id, seq))


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class TelemetrySender:
    def __init__(self, outbox, url, *, token=None, timeout=5):
        parts = urlsplit(url)
        if (not parts.hostname or parts.username is not None or parts.password is not None or parts.fragment
                or (parts.scheme != "https" and not (parts.scheme == "http" and _loopback(parts.hostname)))):
            raise ValueError("Use HTTPS for external telemetry endpoints or HTTP for loopback")
        self.outbox, self.url, self.timeout = outbox, url, timeout
        self.token = os.getenv(TOKEN_ENV) if token is None else token
        self.opener = build_opener(_NoRedirect)

    def flush(self, limit=100):
        sent = 0
        for sample in self.outbox.pending(limit):
            headers = {"Content-Type": "application/json", "X-Run-ID": sample.run_id,
                       "X-Sequence": str(sample.seq), "Idempotency-Key": f"{sample.run_id}:{sample.seq}"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            request = Request(self.url, data=_encode(sample.row).encode("utf-8"), headers=headers, method="POST")
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    if not 200 <= response.status < 300:
                        raise DeliveryError(f"Telemetry delivery received HTTP {response.status}")
            except HTTPError as exc:
                exc.close()
                raise DeliveryError(f"Telemetry delivery received HTTP {exc.code}") from exc
            except (OSError, URLError) as exc:
                raise DeliveryError(f"Telemetry endpoint unavailable ({type(exc).__name__})") from exc
            self.outbox.mark_sent(sample.run_id, sample.seq)
            sent += 1
        return sent


def make_receiver(database, *, host="127.0.0.1", port=8770, token=None):
    """Return a local demonstration receiver for POST /telemetry and GET /health."""
    if not _loopback(host):
        raise ValueError("The temporary telemetry receiver must bind to loopback")
    database = Path(database).resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    token = os.getenv(TOKEN_ENV) if token is None else token
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS telemetry_inbox (run_id TEXT NOT NULL, seq INTEGER NOT NULL, "
                   "payload TEXT NOT NULL, received_at_utc TEXT NOT NULL DEFAULT "
                   "(strftime('%Y-%m-%dT%H:%M:%fZ', 'now')), PRIMARY KEY (run_id, seq))")

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(5)
            super().setup()

        def reply(self, status, body):
            data = _encode(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            supplied = self.headers.get("Authorization", "").encode("utf-8")
            if token and not hmac.compare_digest(supplied, f"Bearer {token}".encode("utf-8")):
                self.reply(401, {"error": "Invalid telemetry token"})
                return False
            return True

        def do_GET(self):
            if self.path != "/health":
                self.reply(404, {"error": "Unknown endpoint"})
            elif self.authorized():
                with closing(sqlite3.connect(database)) as db:
                    count, = db.execute("SELECT count(*) FROM telemetry_inbox").fetchone()
                self.reply(200, {"status": "ok", "received_rows": count})

        def do_POST(self):
            if self.path != "/telemetry":
                self.reply(404, {"error": "Unknown endpoint"})
                return
            if not self.authorized():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a small JSON telemetry row")
                run_id = self.headers.get("X-Run-ID")
                sequence = self.headers.get("X-Sequence", "")
                if not re.fullmatch(r"[0-9]{1,19}", sequence):
                    raise ValueError("Expected X-Sequence header with a non-negative integer")
                seq = int(sequence)
                _validate_identity(run_id, seq)
                if self.headers.get("Idempotency-Key") != f"{run_id}:{seq}":
                    raise ValueError("Idempotency-Key must match run ID and sequence")
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Incomplete telemetry request body")
                row = json.loads(body.decode("utf-8"), object_pairs_hook=_decode_object)
                payload = _encode(validate_row(row))
                with closing(sqlite3.connect(database)) as db, db:
                    added = _insert_row(db, "telemetry_inbox", run_id, seq, payload)
            except TelemetryConflict as exc:
                self.reply(409, {"error": str(exc)})
            except (ValueError, TimeoutError) as exc:
                self.reply(400, {"error": str(exc)})
            except sqlite3.Error:
                self.reply(503, {"error": "Telemetry storage unavailable"})
            else:
                self.reply(201 if added else 200, {"accepted": True, "duplicate": not added})

    if ":" in host:
        import socket

        class IPv6Receiver(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        return IPv6Receiver((host, port), Handler)
    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    receive = mode.add_parser("receive")
    receive.add_argument("--database", required=True)
    receive.add_argument("--port", type=int, default=8770)
    send = mode.add_parser("send")
    send.add_argument("--database", required=True)
    send.add_argument("--url", required=True)
    args = parser.parse_args(argv)
    if args.mode == "receive":
        with make_receiver(args.database, port=args.port) as receiver:
            print(f"Listening at http://127.0.0.1:{receiver.server_port}/telemetry", flush=True)
            try:
                receiver.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        sender = TelemetrySender(LiveOutbox(args.database), args.url)
        total = 0
        try:
            while count := sender.flush():
                total += count
        except DeliveryError as exc:
            parser.exit(1, f"{exc}. Unacknowledged rows remain queued.\n")
        print(f"Delivered {total} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
