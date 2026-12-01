"""Package simulator sources without local histories or raw measurements.

Default driving uses calibration/drive_catalog.json and profiles/*.csv. Raw
Parquet/MAT/measurement downloads are needed only for separate recalibration
and dataset-dependent tests.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "EV_BATTERY_SIMULATOR"
EXCLUDED_DIRS = frozenset({
    ".venv", ".git", ".tmp", ".test_tmp", "__pycache__", ".pytest_cache",
    "history", "runs", "outputs", "sample_output", "private", "sessions",
    "raw", "node_modules",
})
SECTION_SUFFIXES = {
    "evsim": {".py"}, "tests": {".py"}, "tools": {".py", ".ps1"},
    "configs": {".json"}, "calibration": {".json", ".html", ".png"},
    "profiles": {".csv", ".json"},
    "ui": {".html", ".css", ".js", ".woff2", ".json", ".txt"},
    "docs": {".md", ".txt", ".json", ".png", ".svg"},
}
DATASET_METADATA_DIRS = frozenset({
    "charge_map_research", "id3_reference", "id3_variation",
})
DATASET_REFERENCE_FILES = frozenset({
    "datasets/id3_aging/SOURCE.json", "datasets/id3_aging/BLAST_LICENSE.txt",
    "datasets/id3_aging/kokam_model.py", "datasets/id3_aging/e78_checkup_comparison.json",
    "datasets/tum_uds/LICENSE", "datasets/tum_uds/SOURCE_README.md",
    "datasets/tum_uds/provenance.json",
})


def package_files(root=ROOT):
    """Return reviewed relative paths; unknown sections are excluded."""
    root = Path(root).resolve()
    selected = []
    for folder, directories, files in os.walk(root, followlinks=False):
        directories[:] = sorted(name for name in directories
            if name.casefold() not in EXCLUDED_DIRS
            and not (Path(folder)/name).is_symlink())
        for name in sorted(files):
            source = Path(folder)/name
            relative = source.relative_to(root)
            if source.is_symlink() or not source.resolve().is_relative_to(root):
                continue
            if len(relative.parts) == 1:
                include = (relative.suffix in {".py", ".cmd"}
                    or name in {"README.md", "00_START_HERE.txt", ".gitignore"}
                    or (name.startswith("requirements") and relative.suffix == ".txt"))
            elif relative.parts[0] == "datasets":
                include = relative.as_posix() in DATASET_REFERENCE_FILES
                if (len(relative.parts) == 3
                        and relative.parts[1] in DATASET_METADATA_DIRS
                        and name.endswith(".source.json")
                        and source.stat().st_size <= 256*1024):
                    include = True
            else:
                include = relative.suffix in SECTION_SUFFIXES.get(relative.parts[0], set())
            if include:
                selected.append(relative)
    return sorted(selected, key=lambda path:path.as_posix())


def build_package(target, root=ROOT):
    """Create a new ZIP; never rewrite dependency locks or existing files."""
    root, target = Path(root).resolve(), Path(target).resolve()
    files = package_files(root)
    manifest = {
        "kind": "portable_simulator_source_package", "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "contents": [{"path": path.as_posix(), "bytes": (root/path).stat().st_size,
                      "sha256": hashlib.sha256((root/path).read_bytes()).hexdigest()}
                     for path in files],
        "excluded": "Local histories, saved fleet profiles, runs, outputs, private states, caches and raw measurements.",
        "runtime": "Install with 00_SETUP.cmd. Default UI/fleet/cycles use bundled calibration maps and speed profiles.",
        "research_data": "Raw-data recalibration and dataset-dependent tests need separately downloaded originals.",
        "dependency_lock": "Existing requirements files copied unchanged; no pip freeze or environment mutation.",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with target.open("xb") as handle:
            created = True
            with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for relative in files:
                    archive.write(root/relative, ARCHIVE_ROOT+"/"+relative.as_posix())
                archive.writestr(ARCHIVE_ROOT+"/PACKAGE_CONTENTS.json",
                    json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
        with zipfile.ZipFile(target) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Archive integrity check failed")
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        help="New ZIP path; existing archives are never overwritten")
    args = parser.parse_args(argv)
    target = args.output or ROOT.parent/(
        "EV_BATTERY_SIMULATOR_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".zip")
    try:
        manifest = build_package(target)
        print(target.resolve(), flush=True)
        print(f"{len(manifest['contents'])} source/reference files, {target.stat().st_size:,} bytes", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Cannot package simulator: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

