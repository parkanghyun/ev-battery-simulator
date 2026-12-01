"""Finite, versioned JSON checkpoints; no pickle or opaque solver archives."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


def _finite_json_slow(value: Any, path: str) -> None:
    """Original path-aware validator, retained for identical error reporting."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite checkpoint number at {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json_slow(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string checkpoint key at {path}")
            _finite_json_slow(item, f"{path}.{key}")
        return
    raise ValueError(f"Non-JSON checkpoint value at {path}: {type(value).__name__}")


def _finite_json_fast(value: Any) -> bool:
    """Check the same types without recursive calls/path strings per scalar.

    Numeric state vectors dominate checkpoints. Walk their scalar leaves inline
    while still testing each float for finiteness; recurse only into containers.
    isinstance order intentionally matches the original validator, including
    Python scalar subclasses and NumPy float64 where it subclasses float.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        for item in value:
            if item is None or isinstance(item, (str, bool, int)):
                continue
            if isinstance(item, float):
                if not math.isfinite(item):
                    return False
            elif not _finite_json_fast(item):
                return False
        return True
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return False
            if item is None or isinstance(item, (str, bool, int)):
                continue
            if isinstance(item, float):
                if not math.isfinite(item):
                    return False
            elif not _finite_json_fast(item):
                return False
        return True
    return False


def finite_json(value: Any, path: str = "root") -> None:
    """Reject non-JSON values and NaN/Infinity with original precise paths."""
    if not _finite_json_fast(value):
        _finite_json_slow(value, path)


def canonical_json(value: Any) -> str:
    finite_json(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def seal_checkpoint(payload: dict) -> dict:
    """Add a corruption-detection digest to an otherwise complete checkpoint."""
    result = dict(payload)
    result.pop("payload_sha256", None)
    result["payload_sha256"] = content_hash(result)
    return result


def validate_checkpoint(payload: dict) -> dict:
    finite_json(payload)
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported DFN checkpoint schema")
    body = dict(payload)
    claimed = body.pop("payload_sha256", None)
    if not claimed or content_hash(body) != claimed:
        raise ValueError("Checkpoint digest does not match its contents")
    return payload


def write_checkpoint(path: str | Path, payload: dict) -> Path:
    """Atomically replace a checkpoint only after strict serialization succeeds."""
    validate_checkpoint(payload)
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(canonical_json(payload))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def load_checkpoint(path: str | Path) -> dict:
    def reject_constant(value: str):
        raise ValueError(f"Non-finite JSON literal: {value}")

    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream, parse_constant=reject_constant)
    return validate_checkpoint(payload)
