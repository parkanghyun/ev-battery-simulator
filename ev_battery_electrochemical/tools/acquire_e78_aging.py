"""Acquire explicitly selected, publisher-checksummed E78 aging checkups.

Never writes to the adjacent legacy project. The complete public inventory is
kept, but the 31 GB study is not blindly mirrored. Public-domain access is not
inferred: the publisher's CC BY 4.0 notice is recorded with every source.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/raw_e78_aging"
SHARE = "m1755598"
URL = f"https://dataserv.ub.tum.de/public.php/dav/files/{SHARE}/"
SELECTED = {
    "highway_scenario": ("Aging_highway_CU_{}.txt", [0, 1, 2, 4, 8, 12, 16, 17, 18, 20, 21, 22]),
    "commuter_scenario": ("Aging_commuter_CU_{}.txt", [0, 1, 4, 6, 8, 10, 12, 16, 24, 32, 40, 48, 54]),
    "1C1C_cycling": ("Aging_1C-1C_Vehicle_DOD_CU_{}.txt", [0, 1, 4, 8, 16, 20, 21, 24, 32, 33, 40, 47]),
}


def digest(path: Path) -> tuple[str, str]:
    h256, h512 = hashlib.sha256(), hashlib.sha512()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h256.update(block)
            h512.update(block)
    return h256.hexdigest(), h512.hexdigest()


def main() -> int:
    inventory = json.loads((BASE / "inventory.json").read_text(encoding="utf-8"))
    by_path = {row["path"]: row for row in inventory["files"]}
    publisher = {}
    for line in (BASE / "checksums.sha512").read_text(encoding="utf-8").splitlines():
        value, name = line.split(maxsplit=1)
        publisher[name.lstrip("*").replace("\\", "/")] = value
    selected = [f"{folder}/{pattern.format(number)}" for folder, (pattern, numbers) in SELECTED.items() for number in numbers]
    total = sum(by_path[name]["bytes"] for name in selected)
    if shutil.disk_usage(ROOT).free < total + 4 * 1024**3:
        raise RuntimeError("Insufficient disk space to preserve a 4 GiB free reserve")
    print(json.dumps({"selected_files": len(selected), "expected_download_bytes": total}), flush=True)
    manifest_path = BASE / "downloads.json"
    prior = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"source": SHARE, "files": []}
    acquired = {row["source_path"]: row for row in prior["files"]}

    def fetch(name: str) -> dict:
        row = by_path[name]
        target = BASE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # The two original diagnostics already reside in the protected project.
        # Reuse them read-only, without duplicating or moving their bytes.
        legacy = ROOT.parent / "ev_battery_simulator/datasets/id3_aging/e78_checkups/m1748915" / name
        origin = legacy if legacy.is_file() else target
        expected = publisher[name]
        sha256 = None
        if origin.is_file():
            sha256, sha512 = digest(origin)
            if origin.stat().st_size != row["bytes"] or sha512 != expected:
                raise ValueError(f"Existing source checksum mismatch: {name}")
        else:
            temporary = target.with_suffix(target.suffix + ".part")
            failure = None
            for attempt in range(3):
                try:
                    h256, h512, size = hashlib.sha256(), hashlib.sha512(), 0
                    with requests.get(URL + quote(name, safe="/"), headers={"X-Requested-With": "XMLHttpRequest"}, stream=True, timeout=(20, 80)) as response:
                        response.raise_for_status()
                        announced = response.headers.get("Content-Length")
                        if announced is not None and int(announced) != row["bytes"]:
                            raise ValueError("Publisher inventory and HTTP length differ")
                        with temporary.open("wb") as output:
                            for block in response.iter_content(1024 * 1024):
                                size += len(block)
                                if size > row["bytes"]:
                                    raise ValueError("Download exceeds publisher length")
                                h256.update(block); h512.update(block); output.write(block)
                    if size != row["bytes"] or h512.hexdigest() != expected:
                        raise ValueError("Downloaded source failed publisher SHA512")
                    temporary.replace(target)
                    sha256 = h256.hexdigest()
                    break
                except Exception as exc:
                    failure = exc
                    temporary.unlink(missing_ok=True)
                    time.sleep(min(attempt + 1, 3))
            if sha256 is None:
                raise RuntimeError(f"Unable to acquire {name}: {failure}")
        return {"source_path": name, "local_path": str(origin.resolve()), "source_url": URL + quote(name, safe="/"), "source_bytes": row["bytes"], "sha256": sha256, "publisher_sha512": expected, "publisher_sha512_verified": True, "license": "CC BY 4.0", "source_doi": "https://doi.org/10.14459/2024mp1755598", "acquired_utc": datetime.now(timezone.utc).isoformat()}

    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(fetch, name): name for name in selected}
        for future in as_completed(pending):
            name = pending[future]
            try:
                acquired[name] = future.result()
                print(json.dumps({"completed": len(acquired), "name": name}), flush=True)
            except Exception as exc:
                failures.append({"name": name, "error": str(exc)})
                print(json.dumps(failures[-1]), flush=True)
            payload = {**prior, "files": sorted(acquired.values(), key=lambda r: r["source_path"]), "failures": failures}
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(manifest_path)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
