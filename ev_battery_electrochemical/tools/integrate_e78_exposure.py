"""Stream original E78 load files into current-integrated exposure receipts.

Downloads are streamed into the integrator without storing gigabytes of raw
load files locally. Complete source bytes are hashed against publisher SHA512;
a receipt is accepted only after EOF and matching length/hash. Checkpoints and
legacy experiment files are never read or changed by this tool.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/raw_e78_aging"
URL = "https://dataserv.ub.tum.de/public.php/dav/files/m1755598/"


class HashReader(io.RawIOBase):
    def __init__(self, raw):
        self.raw = raw
        self.sha256 = hashlib.sha256()
        self.sha512 = hashlib.sha512()
        self.size = 0
    def readable(self):
        return True
    def readinto(self, buffer):
        block = self.raw.read(len(buffer))
        self.sha256.update(block); self.sha512.update(block); self.size += len(block)
        buffer[:len(block)] = block
        return len(block)


def positive_integrals(time_s, current):
    dt = np.diff(time_s)
    if np.any(dt < -1e-7) or not np.all(np.isfinite(time_s)) or not np.all(np.isfinite(current)):
        bad = np.where(dt < -1e-7)[0][:5]
        raise ValueError(f"Nonfinite or backwards-time source: minimum_dt={np.min(dt)}, bad_samples={[(float(time_s[i]),float(time_s[i+1]),float(current[i]),float(current[i+1])) for i in bad]}, finite_time={bool(np.all(np.isfinite(time_s)))},finite_current={bool(np.all(np.isfinite(current)))}")
    a, b = current[:-1], current[1:]
    aa, bb = np.maximum(a, 0), np.maximum(b, 0)
    areas = dt * (aa + bb) / 2
    crossing = a * b < 0
    # Exact integral of the positive part of the linear current interpolation.
    areas[crossing] = dt[crossing] * (aa[crossing]**2 + bb[crossing]**2) / (2 * np.abs(b[crossing] - a[crossing]))
    return float(np.sum(areas) / 3600)


def integrate_source(source: dict, expected_sha512: str) -> dict:
    url = URL + quote(source["path"], safe="/")
    with requests.get(url, headers={"X-Requested-With": "XMLHttpRequest"}, timeout=(30, 120), stream=True) as response:
        response.raise_for_status()
        # HTTP transport may gzip the text; publisher hashes describe decoded
        # file bytes, not the transient HTTP compression stream.
        response.raw.decode_content = True
        reader = HashReader(response.raw)
        buffered = io.BufferedReader(reader, buffer_size=1024 * 1024)
        metadata = {}
        while True:
            line = buffered.readline()
            if not line:
                raise ValueError("No BaSyTec header")
            text = line.decode("cp1252").rstrip("\r\n")
            if text.startswith("~Time[s]") or text.startswith("~Time[h]"):
                columns = text.lstrip("~").split("\t")
                break
            if text.startswith("~") and ": " in text:
                key, value = text[1:].split(": ", 1); metadata[key] = value
        source_time_column = "Time[s]" if "Time[s]" in columns else "Time[h]"
        source_time_scale = 1.0 if source_time_column == "Time[s]" else 3600.0
        thermal_columns = [name for name in ("T1[°C]", "T2[°C]") if name in columns]
        required = [source_time_column, "I[A]", *thermal_columns]
        if not thermal_columns:
            raise ValueError("Missing measured source temperature")
        if not set(required).issubset(columns):
            raise ValueError("Missing time/current/temperature columns")
        discharge, charge, elapsed, count = 0.0, 0.0, 0.0, 0
        first_time = last_time = None
        temperature_min, temperature_max = float("inf"), float("-inf")
        previous = None
        for chunk in pd.read_csv(buffered, sep="\t", header=None, names=columns, usecols=required, dtype=np.float64, chunksize=150000, encoding="cp1252"):
            values = chunk[required].to_numpy()
            values[:, 0] *= source_time_scale
            count += len(values)
            if not np.all(np.isfinite(values)):
                raise ValueError("Nonfinite measurement")
            if first_time is None:
                first_time = float(values[0, 0])
            if previous is not None:
                values = np.vstack([previous, values])
            discharge += positive_integrals(values[:, 0], -values[:, 1])
            charge += positive_integrals(values[:, 0], values[:, 1])
            temperature_min = min(temperature_min, float(np.min(values[:, 2:])))
            temperature_max = max(temperature_max, float(np.max(values[:, 2:])))
            previous = values[-1].copy()
            last_time = float(values[-1, 0])
        if reader.size != source["bytes"] or reader.sha512.hexdigest() != expected_sha512:
            raise ValueError("Source length/publisher SHA512 mismatch after streaming")
        start = datetime.strptime(metadata["Start of Test"], "%d.%m.%Y %H:%M:%S")
        return {
            "source_path": source["path"], "source_url": url, "source_bytes": reader.size,
            "sha256": reader.sha256.hexdigest(), "publisher_sha512": expected_sha512, "publisher_sha512_verified": True,
            "parsed_rows": count, "raw_current_sign": "positive charge", "integration": "all source rows; trapezoidal linear current with exact positive-part integration across current zero crossings",
            "source_time_column": source_time_column, "source_time_to_seconds": source_time_scale,
            "discharge_ah": discharge, "charge_ah": charge,
            "first_source_time_s": first_time, "last_source_time_s": last_time,
            "timestamp_start_local_unspecified": start.isoformat(),
            "timestamp_end_local_unspecified": (start + timedelta(seconds=last_time)).isoformat(),
            "source_metadata_end_test": metadata.get("End of Test"),
            "surface_temperature_range_c": [temperature_min, temperature_max],
            "license": "CC BY 4.0", "storage": "streamed original bytes hash and integrated receipt; original raw remains publicly available at source URL",
        }


def main() -> int:
    profile = sys.argv[1] if len(sys.argv) > 1 else "highway_scenario"
    inventory = json.loads((BASE / "inventory.json").read_text())
    publisher = {}
    for line in (BASE / "checksums.sha512").read_text().splitlines():
        value, name = line.split(maxsplit=1); publisher[name.lstrip("*").replace("\\", "/")] = value
    selected = [row for row in inventory["files"] if row["path"].startswith(profile + "/") and "_CU_" not in row["path"]]
    report = ROOT / f"datasets/e78_aging_exposure_{profile}.json"
    prior = json.loads(report.read_text()) if report.exists() else {"profile": profile, "files": []}
    receipts = {row["source_path"]: row for row in prior["files"]}
    print(json.dumps({"selected_files": len(selected), "stream_bytes": sum(x["bytes"] for x in selected), "already_integrated": len(receipts)}), flush=True)
    failures = []
    def acquire(source):
        error = None
        for attempt in range(3):
            try:
                return integrate_source(source, publisher[source["path"]])
            except Exception as exc:
                error = exc; time.sleep(1)
        raise RuntimeError(str(error))
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if not 1 <= workers <= 3:
        raise ValueError("Use one to three workers to limit publisher load")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(acquire, row): row["path"] for row in selected if row["path"] not in receipts}
        for future in as_completed(pending):
            name = pending[future]
            try:
                receipt = future.result(); receipts[name] = receipt
                print(json.dumps({"completed": len(receipts), "path": name, "discharge_ah": receipt["discharge_ah"]}), flush=True)
            except Exception as exc:
                failures.append({"path": name, "error": str(exc)}); print(json.dumps(failures[-1]), flush=True)
            data = {**prior, "files": sorted(receipts.values(), key=lambda r: r["timestamp_start_local_unspecified"]), "failures": failures}
            temporary = report.with_suffix(".json.tmp"); temporary.write_text(json.dumps(data, indent=2) + "\n"); temporary.replace(report)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
