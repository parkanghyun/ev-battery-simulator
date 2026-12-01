"""One-pack, full-physics 100-cycle validation with lossless compressed CSVs.

This is an experiment harness, not an alternative plant/observer. It calls the
unchanged simulator at its normal one-second drive cadence. Each accepted
segment is archived once; a full 216-cell CSV is not duplicated in a merged
uncompressed file. An isolated history DB makes user vehicle history untouched.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import numpy as np
import pybamm

from evsim.config import validate_config
from evsim.export import BASE_SIGNALS, CYCLE_SIGNALS, physical_cell_vit
from evsim.history import HistoryStore
from evsim.operating import parking_power_w
from evsim.simulator import run_simulation
from evsim.web_config import from_cycle_web
from run_cycles import _complete, _cycle_config, _summary

SCHEMA_VERSION = 1
BATTERY_ID = "validation_100_deep_20261102"
FREE_RESERVE = 4 * 1024**3


def now():
    return datetime.now(timezone.utc).isoformat()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def csv_write(path, rows, fields=None, compressed=False):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    opener = gzip.open if compressed else open
    options = {"compresslevel": 1} if compressed else {}
    with opener(temporary, "wt" if compressed else "w", encoding="utf-8-sig",
                newline="", **options) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(first))
        writer.writeheader()
        count = 0
        for row in itertools.chain([first], rows):
            writer.writerow(row)
            count += 1
    temporary.replace(path)
    return count


def experiment_config():
    payload = dict(interface_version=4, driving_mode="general", distance_km=20,
                   speed_kph=80, park_time=180, park_unit="minutes",
                   temperature_c=25, hard_acceleration_count=2,
                   hard_braking_count=2, seed=42, initial_soc_pct=80,
                   lifetime_enabled=True, battery_id=BATTERY_ID, cycle_count=100,
                   discharge_stop_mode="soc", upper_soc_pct=80, lower_soc_pct=20,
                   post_charge_rest_minutes=180, charge_kw=11, charger_type="AC")
    config = from_cycle_web(payload)
    config["scenario_id"] = "validation_100_deep_cycles_25C"
    config["sensors"]["enabled"] = False
    for phase in config["phases"]:
        if phase["mode"] == "rest":
            phase["sample_period_s"] = 300
    return validate_config(config), payload


def calibration_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "calibration").glob("*.json"))}


def public_metrics(result):
    """Diagnostics from observation/cell VIT only, no hidden aging states."""
    rows = result["observations"]
    intervals = np.asarray([row["interval_s"] for row in rows], float)
    current = np.asarray([row["pack_current_a"] for row in rows], float)
    times = np.asarray([row["timestamp_s"] for row in rows], float)
    numeric_invalid = sum(not math.isfinite(float(value))
                          for row in rows for value in row.values()
                          if isinstance(value, (float, int)))
    cells = np.asarray(result["cell_samples"], dtype=float)
    ncells = cells.shape[1]
    series = result["config"]["battery"]["series_groups"]
    parallel = result["config"]["battery"]["parallel_cells"]
    # Physical cells are ordered series-major, parallel-branch-minor.
    branches = cells[:, :, 1].reshape(len(rows), series, parallel)
    cell_v = cells[:, :, 0].reshape(len(rows), series, parallel)
    group_v = cell_v.mean(axis=2)
    pack_v = np.asarray([row["pack_voltage_v"] for row in rows], float)
    bus = result["config"]["battery"]["bus_resistance_ohm"]
    charge_ah = float(np.maximum(-current, 0).dot(intervals) / 3600)
    discharge_ah = float(np.maximum(current, 0).dot(intervals) / 3600)
    public_fields = np.asarray([[row[f"cell_{i:03d}_voltage_v"]
                                for i in range(1, series + 1)] for row in rows])
    return dict(observation_rows=len(rows), observation_columns=len(rows[0]),
                physical_cells=ncells, cell_vit_rows=len(rows) * ncells,
                numeric_nonfinite_count=int(numeric_invalid),
                cell_nonfinite_count=int(np.size(cells) - np.isfinite(cells).sum()),
                timestamp_backwards_count=int(np.sum(np.diff(times) < -1e-8)),
                interval_mismatch_max_s=float(np.max(np.abs(np.diff(times)-intervals[1:]))),
                kcl_max_abs_a=float(np.max(np.abs(branches.sum(axis=2)-current[:, None]))),
                pack_voltage_sum_max_abs_v=float(np.max(np.abs(group_v.sum(axis=1)-current*bus-pack_v))),
                reported_group_voltage_max_abs_v=float(np.max(np.abs(public_fields-group_v))),
                voltage_min_v=float(np.min(cells[:, :, 0])),
                voltage_max_v=float(np.max(cells[:, :, 0])),
                temperature_min_c=float(np.min(cells[:, :, 2])),
                temperature_max_c=float(np.max(cells[:, :, 2])),
                pack_current_min_a=float(np.min(current)), pack_current_max_a=float(np.max(current)),
                charge_ah_integrated=charge_ah, discharge_ah_integrated=discharge_ah,
                charge_ah_counter_error=charge_ah-(rows[-1]["cumulative_charge_ah"]-rows[0]["cumulative_charge_ah"]),
                discharge_ah_counter_error=discharge_ah-(rows[-1]["cumulative_discharge_ah"]-rows[0]["cumulative_discharge_ah"]),
                final_soh_estimation=result.get("soh_estimation"),
                driving_event_summary=result.get("driving_event_summary"),
                power_limited_rows=sum(bool(row["power_limited"]) for row in rows),
                origins=sorted({row["origin_pack_id"] for row in rows}))


def archive_segment(result, destination, cycle_id, *, complete, wall_s):
    destination.mkdir(parents=True, exist_ok=False)
    public = destination / "team_data"
    private = destination / "private"
    counts = {}
    counts["obd_timeseries.csv.gz"] = csv_write(public / "obd_timeseries.csv.gz",
        result["observations"], compressed=True)
    counts["cell_vit.csv.gz"] = csv_write(public / "cell_vit.csv.gz",
        physical_cell_vit(result), compressed=True)
    counts["soh_estimation.csv.gz"] = csv_write(public / "soh_estimation.csv.gz",
        result["soh_records"], compressed=True)
    # This convenience view is a public observed physical cell, not a pack-current
    # proxy or hidden plant SOC. Full 216-cell VIT remains available above.
    cell1 = (dict(timestamp_s=row["timestamp_s"], cycle_id=row["cycle_id"],
                  cycle_stage=row["cycle_stage"], interval_s=row["interval_s"],
                  origin_pack_id=row["origin_pack_id"], cell_id=1,
                  voltage_v=float(values[0, 0]), current_a=float(values[0, 1]),
                  temperature_c=float(values[0, 2]))
             for row, values in zip(result["observations"], result["cell_samples"]))
    counts["selected_cell_001.csv.gz"] = csv_write(public / "selected_cell_001.csv.gz",
        cell1, compressed=True)
    cell1_plain = (dict(timestamp_s=row["timestamp_s"], cycle_id=row["cycle_id"],
                  cycle_stage=row["cycle_stage"], interval_s=row["interval_s"],
                  origin_pack_id=row["origin_pack_id"], cell_id=1,
                  voltage_v=float(values[0, 0]), current_a=float(values[0, 1]),
                  temperature_c=float(values[0, 2]))
             for row, values in zip(result["observations"], result["cell_samples"]))
    counts["selected_cell_001.csv"] = csv_write(public / "selected_cell_001.csv", cell1_plain)
    if cycle_id in (0, 1, 100):
        counts["obd_timeseries.csv"] = csv_write(public / "obd_timeseries.csv", result["observations"])
    for key in ("thermal_events", "power_control_events", "regen_limit_events", "drive_events"):
        if result.get(key):
            counts[key + ".csv.gz"] = csv_write(public / (key + ".csv.gz"),
                result[key], compressed=True)
    config = result["config"]
    summary = _summary(result, cycle_id=cycle_id, ordinal=cycle_id,
                       config=config, complete=complete)
    metrics = public_metrics(result)
    summary.update(wall_compute_s=wall_s,
                   public_quality=metrics,
                   phase_terminations=result["phase_terminations"],
                   aging_extrapolation_flags=result.get("aging_extrapolation_flags", []))
    json_write(private / "aging_truth.json", result.get("aging_truth"))
    json_write(private / "checkpoint.json", result["final_checkpoint"])
    json_write(private / "cell_parameters.json", result["cell_parameters"])
    json_write(destination / "config.json", config)
    json_write(public / "model_contract.json", dict(
        schema_version=1, role="synthetic_EV_observation_generator_and_independent_test_plant",
        chemistry="ID3_E78_NMC_graphite", cell_capacity_new_ah=result["nominal_cell_capacity_ah"],
        pack_configuration=dict(series=config["battery"]["series_groups"], parallel=config["battery"]["parallel_cells"]),
        time_basis="absolute_seconds_since_this_saved_battery_started",
        current_sign="positive_discharge_negative_charge_or_regeneration",
        public_efc=dict(definition="cumulative_observed_discharge_Ah / fixed_new_pack_Ah", fixed_new_pack_ah=result["nominal_pack_capacity_ah"]),
        bms_soh="measurement_only_capacity_estimate; quality flags in soh_estimation.csv.gz",
        rul_label=dict(available=False, right_censored=True, reason="No independently verified EOL at observation cutoff"),
        evaluation_group="origin_pack_id; all continuations and clones stay in one split",
        selected_cell_001="Convenience view of the observed physical cell 1; full 216-cell CSV retained separately"))
    dictionary = []
    for column in result["observations"][0]:
        if column in CYCLE_SIGNALS:
            unit, description = CYCLE_SIGNALS[column]
        elif column == "soh_bms_pct":
            unit, description = "%", "Measurement-only capacity SOH estimate; see validity/update fields"
        elif column in BASE_SIGNALS:
            unit, description = BASE_SIGNALS[column]
        elif column.startswith("module_"):
            unit, description = "degC", "Module-mean physical cell temperature"
        elif column.startswith("cell_"):
            unit, description = "V", "Parallel-connected series-group terminal voltage"
        else:
            raise RuntimeError(f"Missing observation field description: {column}")
        dictionary.append(dict(column=column, unit=unit, description=description))
    csv_write(public / "signal_dictionary.csv", dictionary)
    # Written last: only this marker means that all compressed exports completed.
    summary["archive_bytes"] = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
    summary["rows_by_file"] = counts
    json_write(destination / "segment.json", summary)
    return summary


def load_segments(output):
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((output / "segments").glob("cycle_*/segment.json"))]


def update_manifest(output, config, signature, segments, target, status, reason=""):
    completed = sum(s["cycle_id"] > 0 and s["status"] == "completed" for s in segments)
    latest = segments[-1] if segments else None
    manifest = dict(schema_version=SCHEMA_VERSION, experiment="one_pack_100_deep_cycles",
        battery_id=BATTERY_ID, target_cycles=target, completed_cycles=completed,
        status=status, reason=reason, updated_at=now(), config_sha256=signature,
        python_version=sys.version, pybamm_version=pybamm.__version__,
        calculation_method="unchanged_216_cell_2RC_full_step_simulation",
        drive_interval_s=1, sensor_noise_enabled=False,
        calibration_sha256=calibration_hashes(),
        total_efc=latest["total_efc"] if latest else 0,
        total_simulation_days=latest["end_timestamp_s"]/86400 if latest else 0,
        observation_rows=sum(s["public_quality"]["observation_rows"] for s in segments),
        full_cell_vit_rows=sum(s["public_quality"]["cell_vit_rows"] for s in segments),
        archive_bytes=sum(s["archive_bytes"] for s in segments),
        free_disk_bytes=shutil.disk_usage(output).free,
        artifacts=dict(config="experiment_config.json", cycle_summary="team_data/cycle_summary.csv",
            segments="segments/cycle_NNNNNN/team_data/*.csv.gz",
            selected_cell="segments/cycle_NNNNNN/team_data/selected_cell_001.csv.gz",
            private_truth="segments/cycle_NNNNNN/private/aging_truth.json",
            history_db="private/validation_history.sqlite3"),
        output_note="Every compressed segment includes its own CSV header. Segment boundaries retain zero-interval rows. Do not blindly concatenate headers.",
        scope=dict(synthetic=True, real_vehicle_lifetime_validated=False,
                   rul_label_available=False, feature_model_connected=False,
                   one_origin_group_only=True, no_parameters_tuned_for_this_run=True))
    json_write(output / "progress.json", manifest)
    json_write(output / "manifest.json", manifest)
    flat = [{k: v for k, v in s.items() if not isinstance(v, (dict, list))} for s in segments]
    if flat:
        csv_write(output / "team_data/cycle_summary.csv", flat)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-cycles", "--cycles", dest="target_cycles", type=int, default=100,
                        help="Total accepted positive cycles to reach, not additional cycles")
    args = parser.parse_args(argv)
    if not 1 <= args.target_cycles <= 100:
        parser.error("target cycles must be 1..100")
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        parser.error("validation output must stay inside this project's outputs directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "segments").mkdir(exist_ok=True)
    (output / "private").mkdir(exist_ok=True)
    config, payload = experiment_config()
    # Include code/calibration identities: a resume must not silently change the
    # experimental plant, observer, protocol, or archive implementation.
    source_files = [ROOT / "tools/validate_100_cycles.py", ROOT / "run_cycles.py"]
    source_files += sorted((ROOT / "evsim").glob("*.py"))
    provenance = dict(config=config, calibration_sha256=calibration_hashes(),
                      source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in source_files})
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True,
        ensure_ascii=False).encode()).hexdigest()
    experiment_path = output / "experiment_config.json"
    if experiment_path.exists():
        previous = json.loads(experiment_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise RuntimeError("Resume refused: experiment config/code/calibration changed")
    else:
        json_write(experiment_path, dict(signature=signature, created_at=now(),
                                       request=payload, **provenance))
    db = output / "private/validation_history.sqlite3"
    segments = load_segments(output)
    known = {s["cycle_id"] for s in segments}
    for folder in sorted((output / "segments").glob("cycle_*")):
        if not (folder / "segment.json").exists():
            raise RuntimeError(f"Incomplete archive requires inspection; refusing automatic rerun: {folder}")
    if any(s["status"] not in ("completed", "conditioning_completed") for s in segments):
        raise RuntimeError("A prior segment did not complete; inspect its saved state before further execution")
    store = HistoryStore(db)
    inventory = store.list_batteries()
    if any(b["battery_id"] != BATTERY_ID for b in inventory):
        raise RuntimeError("Validation DB unexpectedly contains another battery")
    if inventory:
        snap = store.get_battery(BATTERY_ID)["snapshot"]
        accepted = sum(s["cycle_id"] > 0 for s in segments)
        if snap.get("completed_cycles", 0) != accepted:
            raise RuntimeError("History/archive accepted-cycle count mismatch; refusing automatic replay")
        latest = segments[-1] if segments else None
        if latest is None or abs(float(snap.get("elapsed_s", 0))-latest["end_timestamp_s"]) > 1e-6:
            raise RuntimeError("History has unarchived physical progress; inspection needed, no automatic replay")
    elif segments:
        raise RuntimeError("Archive exists but private history is missing")
    completed = len([s for s in segments if s["cycle_id"] > 0])
    if completed > args.target_cycles:
        raise RuntimeError("Target is below already completed cycles")
    update_manifest(output, config, signature, segments, args.target_cycles, "running")
    sequence = ([0] if 0 not in known else []) + list(range(completed + 1, args.target_cycles + 1))
    try:
        for cycle_id in sequence:
            free = shutil.disk_usage(output).free
            if free < FREE_RESERVE:
                raise RuntimeError("Stopped before next segment: less than 4 GiB disk reserve")
            if cycle_id == 0:
                current_config = deepcopy(config)
                current_config["phases"] = [dict(name="initial_relaxation", mode="rest",
                    duration_s=10800, ambient_temperature_c=25, park_power_w=parking_power_w(config),
                    sample_period_s=300, cycle_stage="conditioning")]
                current_config["cycle_context"] = dict(cycle_id=0, cycle_stage="conditioning",
                                                      complete_cycle_on_success=False)
            else:
                current_config = _cycle_config(config, cycle_id)
            begin = time.perf_counter()
            print(f"BEGIN CYCLE {cycle_id}/{args.target_cycles} free_GiB={free/1024**3:.3f}", flush=True)
            def report(message):
                print(f"CYCLE {cycle_id} | {message}", flush=True)
            result = run_simulation(current_config, progress=report, history_db=db)
            wall = time.perf_counter() - begin
            good = _complete(result, current_config)
            if cycle_id > 0:
                good = bool(good and result["cycle_completed"] and
                    result["observations"][-1]["odometer_km"] > result["observations"][0]["odometer_km"])
            segment = archive_segment(result, output / "segments" / f"cycle_{cycle_id:06d}",
                                      cycle_id, complete=good, wall_s=wall)
            segments.append(segment)
            status = "running" if good else "stopped_at_limit"
            manifest = update_manifest(output, config, signature, segments, args.target_cycles,
                                       status, segment["stop_reason"])
            total_wall = time.perf_counter() - begin
            print(f"END CYCLE {cycle_id} status={segment['status']} compute_s={wall:.3f} "
                  f"total_s={total_wall:.3f} rows={segment['public_quality']['observation_rows']} "
                  f"archive_MiB={segment['archive_bytes']/1024**2:.3f} "
                  f"EFC={segment['total_efc']:.6f} free_GiB={manifest['free_disk_bytes']/1024**3:.3f}", flush=True)
            del result
            gc.collect()
            if not good:
                return 3
        update_manifest(output, config, signature, segments, args.target_cycles, "completed")
        print(f"RESULT {output} | accepted positive cycles={args.target_cycles}", flush=True)
        return 0
    except BaseException as exc:
        update_manifest(output, config, signature, segments, args.target_cycles,
                        "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
