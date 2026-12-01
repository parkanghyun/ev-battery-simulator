"""Expose finalized cloud CSVs through external, idempotent symbolic links.

This utility never moves or writes simulation results. It reads only small JSON
documents and the CSV header, and it never interprets a partial run as completed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys


RAW_FIELDS = ("vehicle_id", "cycle_id", "timestamp_s", "voltage_v", "current_a", "temperature_c")
TERMINAL_STATUSES = frozenset({"completed", "stopped_at_limit", "interrupted", "failed", "partial"})
PUBLIC_JSON = ("metadata.json", "model_contract.json", "observation_analysis.json", "vehicle_identity.json", "fleet_manifest.json")
SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,128}\Z", re.ASCII)
MAX_JSON_BYTES = 8 * 1024 * 1024


class IndexConflict(ValueError):
    """A user-owned path prevents publishing a non-destructive shortcut."""


def _source(path: Path, root: Path) -> Path:
    """Reject external or linked source components without following them."""
    if not path.is_relative_to(root):
        raise ValueError("Source is outside the simulator workspace")
    for item in (path, *path.parents):
        if item == root:
            break
        if item.is_symlink():
            raise ValueError(f"Linked source is not eligible: {path.name}")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Source resolves outside the simulator workspace")
    return path


def _json(path: Path, root: Path) -> dict:
    _source(path, root)
    if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"Missing or oversized JSON: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def _published(result: Path, root: Path) -> tuple[dict, dict[str, Path]]:
    manifest = _json(result / "manifest.json", root)
    if not isinstance(manifest.get("status"), str) or manifest["status"] not in TERMINAL_STATUSES:
        raise ValueError("Run has no final status")
    if manifest.get("columns") != len(RAW_FIELDS):
        raise ValueError("Manifest has not published the six-column contract")
    contract = manifest.get("public_export", {})
    if not isinstance(contract, dict):
        raise ValueError("Manifest has an invalid public CSV contract")
    declared = contract.get("columns")
    if declared is not None and declared != list(RAW_FIELDS):
        raise ValueError("Manifest declares a different public CSV schema")
    raw = _source(result / "team_data" / "raw_input.csv", root)
    with raw.open(encoding="utf-8-sig", newline="") as handle:
        # Bound the header read; never scan or copy the observation data.
        header = handle.readline(4097)
    if len(header) > 4096 or next(csv.reader([header]), []) != list(RAW_FIELDS):
        raise ValueError("CSV does not have the exact six-column header")
    links = {"raw_input.csv": raw, "manifest.json": result / "manifest.json", "details": result}
    for name in PUBLIC_JSON:
        candidate = result / "team_data" / name
        if candidate.exists() or candidate.is_symlink():
            _json(candidate, root)
            links[name] = candidate
    # Fleet output deliberately has fleet_manifest.json rather than metadata.json.
    if "metadata.json" not in links and "fleet_manifest.json" in links:
        links["metadata.json"] = links["fleet_manifest.json"]
    return manifest, links


def _directory(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise IndexConflict(f"Refusing to replace existing result path: {path}")


def _same_link(path: Path, source: Path) -> bool:
    try:
        return path.is_symlink() and path.resolve() == source.resolve()
    except (OSError, RuntimeError):
        # A broken loop or inaccessible existing link is a conflict, not ours.
        return False


def _check_link(path: Path, source: Path) -> None:
    if path.exists() or path.is_symlink():
        if not _same_link(path, source):
            raise IndexConflict(f"Refusing to overwrite existing file or different link: {path}")


def index_results(simulator_root, destination) -> dict:
    """Index finalized ``runs/*/result`` directories without altering originals.

    Existing matching links are reused. Any destination collision raises
    IndexConflict before new links are created. Non-final or malformed sources
    are reported as skipped, allowing a later timer invocation to retry them.
    """
    root = Path(simulator_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Simulator root must be a directory")
    requested_destination = Path(destination).absolute()
    if requested_destination.is_symlink():
        raise IndexConflict("The results root must not be an existing symbolic link")
    target = requested_destination.resolve()
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("Results must be in a separate external directory, outside the simulator")
    _directory(target)
    report = {"indexed": [], "skipped": [], "created_links": 0}
    runs = _source(root / "runs", root)
    if not runs.exists():
        return report
    if not runs.is_dir():
        raise ValueError("Simulator runs path is not a directory")
    plans = []
    directories = {target}
    for folder in sorted(runs.iterdir()):
        if not SAFE_NAME.fullmatch(folder.name):
            report["skipped"].append({"run_id": folder.name, "reason": "Unsafe run directory name"})
            continue
        try:
            _source(folder, root)
            if not folder.is_dir():
                continue
            result = folder / "result"
            manifest, links = _published(result, root)
            run_target = target / folder.name
            run_directories = {run_target}
            run_plans = [(run_target / name, source) for name, source in links.items()]
            entry = {"run_id": folder.name, "status": manifest["status"], "path": str(run_target), "vehicles": []}
            vehicles = result / "vehicles"
            if vehicles.exists() or vehicles.is_symlink():
                _source(vehicles, root)
                if not vehicles.is_dir():
                    raise ValueError("Vehicles path is not a directory")
                for vehicle in sorted(vehicles.iterdir()):
                    if not SAFE_NAME.fullmatch(vehicle.name) or len(vehicle.name) > 64:
                        raise ValueError("Unsafe vehicle directory name")
                    _source(vehicle, root)
                    if not vehicle.is_dir():
                        continue
                    try:
                        vehicle_manifest, vehicle_links = _published(vehicle, root)
                    except (OSError, ValueError) as exc:
                        entry["vehicles"].append({"vehicle_id": vehicle.name, "indexed": False, "reason": str(exc)})
                        continue
                    vehicle_target = run_target / "vehicles" / vehicle.name
                    run_directories.update((run_target / "vehicles", vehicle_target))
                    run_plans.extend((vehicle_target / name, source) for name, source in vehicle_links.items())
                    entry["vehicles"].append({"vehicle_id": vehicle.name, "indexed": True, "status": vehicle_manifest["status"]})
            directories.update(run_directories)
            plans.extend(run_plans)
            report["indexed"].append(entry)
        except (OSError, ValueError) as exc:
            report["skipped"].append({"run_id": folder.name, "reason": str(exc)})
    # Preflight the complete destination tree, including existing directory links.
    for directory in sorted(directories, key=lambda p: (len(p.parts), str(p))):
        _directory(directory)
    for path, source in plans:
        _check_link(path, source)
    if not plans:
        return report
    for directory in sorted(directories, key=lambda p: (len(p.parts), str(p))):
        directory.mkdir(parents=True, exist_ok=True)
    for path, source in plans:
        if _same_link(path, source):
            continue
        try:
            path.symlink_to(source, target_is_directory=source.is_dir())
            report["created_links"] += 1
        except FileExistsError:
            # Two timer calls may race; only a matching link is harmless.
            _check_link(path, source)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create external shortcuts to finalized six-column simulation results")
    parser.add_argument("--simulator", required=True, help="Original ev_battery_simulator directory")
    parser.add_argument("--results", required=True, help="Separate external results directory")
    args = parser.parse_args(argv)
    try:
        report = index_results(args.simulator, args.results)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
