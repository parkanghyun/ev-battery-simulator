"""Test declared transition windows against the already archived 1s reference.

The initial cruise candidate passed shared-endpoint checks but failed faithful
1Hz voltage resampling (max6.256V). This follow-up retains that negative result
and adds a predeclared full-grid resampling limit before inspecting candidates.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from evsim.data_drive import DataDriveProfile
from tools.benchmark_cycle_speed import compare, save_branch, make_plot
from tools.experimental_cruise_simulator import run_simulation
from tools.validate_100_cycles import json_write

STR_FIELDS = {"scenario_id", "origin_pack_id", "phase", "mode", "charge_type", "charge_category", "cycle_stage"}


def load_observations(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [{k: v if k in STR_FIELDS else float(v) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def resampling(reference, candidate):
    a, b = reference["observations"], candidate["observations"]
    ta = np.asarray([r["timestamp_s"] for r in a])
    tb = np.asarray([r["timestamp_s"] for r in b])
    summary = {}
    for key in ("pack_voltage_v", "soc_bms_pct", "battery_temp_max_c", "battery_temp_min_c"):
        ya = np.asarray([r[key] for r in a])
        yb = np.asarray([r[key] for r in b])
        errors = np.abs(ya-np.interp(ta, tb, yb))
        index = int(np.argmax(errors))
        summary[key] = dict(max_abs=float(errors[index]), rmse=float(np.mean(errors**2)**.5),
                            worst_elapsed_s=float(ta[index]-ta[0]))
    return dict(method="Linear interpolation of candidate exported points onto every original reference timestamp",
                reference_points=len(ta), candidate_points=len(tb), errors=summary,
                voltage_pass=summary["pack_voltage_v"]["max_abs"] <= .1,
                note="This tests exported-curve sampling adequacy; it is separate from physical state comparison at shared endpoints.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="outputs/speed_benchmark_20261102")
    parser.add_argument("--output", default="outputs/speed_benchmark_20261102_transition")
    args = parser.parse_args()
    reference_path = Path(args.reference).resolve()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("Output must stay inside project outputs")
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads((reference_path / "benchmark.json").read_text(encoding="utf-8"))
    previous_config = json.loads((reference_path / "benchmark_config.json").read_text(encoding="utf-8"))
    config = previous_config["config"]
    expected_original = previous["source_sha256"]["evsim\\simulator.py"]
    actual_original = hashlib.sha256((ROOT / "evsim/simulator.py").read_bytes()).hexdigest()
    if expected_original != actual_original:
        raise RuntimeError("Original simulator changed since reference computation")
    reference = dict(observations=load_observations(reference_path / "reference_1s/obd_timeseries.csv"),
                     status=previous["branch_summaries"]["reference_1s"]["status"],
                     driving_event_summary=previous["branch_summaries"]["reference_1s"]["public_quality"]["driving_event_summary"])
    naive = dict(observations=load_observations(reference_path / "candidate_steady10s/obd_timeseries.csv"))
    naive_sampling = resampling(reference, naive)
    policy = dict(declared_transition_windows_s=[1,10,30], cruise_step_s=10,
                  original_shared_endpoint_criteria=previous_config["criteria"],
                  additional_criteria=dict(all_reference_timepoints_resampled_voltage_max_abs_v=.1,
                                           minimum_wall_speedup=1.3),
                  naive_v1_failure=naive_sampling,
                  original_reference_path=str(reference_path),
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (ROOT/"evsim/simulator.py", ROOT/"tools/experimental_cruise_simulator.py", Path(__file__))},
                  timing_caveat="Reference reused from prior computation; wall speedups may be affected by different concurrent load.")
    json_write(output / "predeclared_policy.json", policy)
    profile = DataDriveProfile(config["phases"][0]["data_drive"], config["vehicle"], config["seed"])
    attempts = []
    accepted_window = None
    for window in policy["declared_transition_windows_s"]:
        name = f"candidate_transition{window}s"
        db = output / "private" / (name+".sqlite3")
        db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference_path / "private/template.sqlite3", db)
        print(f"BEGIN {name}", flush=True)
        start = time.perf_counter()
        candidate = run_simulation(config, progress=lambda m: print(name,"|",m,flush=True),
                                   history_db=db, steady_drive_step_s=10,
                                   steady_transition_window_s=window)
        wall = time.perf_counter()-start
        metrics = save_branch(output, name, candidate, wall)
        numerical = compare(reference, candidate, profile)
        sampling = resampling(reference, candidate)
        speedup = previous["branch_summaries"]["reference_1s"]["wall_s"]/wall
        accepted = numerical["all_criteria_passed"] and sampling["voltage_pass"] and speedup >= 1.3
        item = dict(transition_window_s=window, wall_s=wall, speedup=speedup,
                    branch_summary=metrics, numerical_comparison=numerical,
                    full_reference_grid_resampling=sampling, accepted=bool(accepted))
        attempts.append(item)
        json_write(output / "attempts.json", attempts)
        print(json.dumps(dict(window=window,wall_s=wall,speedup=speedup,
            shared_endpoint_pass=numerical["all_criteria_passed"],
            full_grid_voltage_error_v=sampling["errors"]["pack_voltage_v"]["max_abs"],accepted=bool(accepted))),flush=True)
        if accepted:
            accepted_window = window
            # Plot helper needs the same observed dictionaries only.
            make_plot(output, reference, candidate)
            break
    report = dict(status="completed", accepted_transition_window_s=accepted_window,
                  production_files_changed=False, declared_policy=policy, attempts=attempts,
                  conclusion="candidate_accepted_for_declared_short_numerical_test" if accepted_window is not None else "retain_original_1s")
    json_write(output / "benchmark.json", report)
    print("RESULT", output, "accepted_transition_window_s", accepted_window, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
