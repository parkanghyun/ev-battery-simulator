"""Download the published ID1 Git LFS object and verify its SHA-256."""
import hashlib
import json
from pathlib import Path
import sys
import uuid
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "76788d07fe5bb0b0af81ef9041fd7854e05de00b9ef34f616584ce623385e6c8"
EXPECTED_BYTES = 338832277
BASE = "https://raw.githubusercontent.com/TUMFTM/electric-vehicle-uds-dataset/main/"
DATA_URL = "https://media.githubusercontent.com/media/TUMFTM/electric-vehicle-uds-dataset/main/data/uds_data/ID1.parquet"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    directory = ROOT / "datasets/tum_uds"
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / "ID1.parquet"
    if target.exists():
        if target.stat().st_size != EXPECTED_BYTES or sha256(target) != EXPECTED_SHA256:
            raise RuntimeError("Existing ID1 does not match published object; preserve and inspect it")
        print("ID1 already downloaded and checksum verified", flush=True)
    else:
        partial = raw / f"ID1.parquet.part-{uuid.uuid4().hex}"
        digest = hashlib.sha256()
        size = 0
        milestone = 0
        request = Request(DATA_URL, headers={"User-Agent": "EV-Plant-Research/0.2"})
        with urlopen(request, timeout=90) as response, partial.open("xb") as handle:
            while chunk := response.read(1024*1024):
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                if size // (32*1024*1024) > milestone:
                    milestone = size // (32*1024*1024)
                    print(f"Downloaded {size/1024**2:.0f}/{EXPECTED_BYTES/1024**2:.0f} MiB", flush=True)
        if size != EXPECTED_BYTES or digest.hexdigest() != EXPECTED_SHA256:
            raise RuntimeError(f"Download checksum mismatch; incomplete file preserved: {partial}")
        with partial.open("rb") as handle:
            if handle.read(4) != b"PAR1":
                raise RuntimeError("Not an actual Parquet file (possibly an LFS pointer)")
        partial.rename(target)
        print("ID1 SHA-256 verified", flush=True)
    for remote, filename in [("README.MD", "SOURCE_README.md"), ("LICENSE", "LICENSE"),
                             ("data/value_overview.csv", "value_overview.csv")]:
        destination = directory / filename
        if not destination.exists():
            with urlopen(Request(BASE+remote, headers={"User-Agent": "EV-Plant-Research/0.2"}),
                         timeout=60) as response:
                destination.write_bytes(response.read())
    provenance = {
        "source_repository": "https://github.com/TUMFTM/electric-vehicle-uds-dataset",
        "url": DATA_URL, "sha256": EXPECTED_SHA256, "bytes": EXPECTED_BYTES,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC BY-NC 4.0",
        "paper_doi": "10.1016/j.etran.2025.100518",
        "note": "Raw measurements; do not treat histogram JSON as chronological driving data.",
    }
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(target, flush=True)


if __name__ == "__main__":
    main()
