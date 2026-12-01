"""Compare original 1s stepping with an isolated 10s steady-cruise policy.

Both branches start from byte-identical copies of one relaxed private checkpoint.
These are numerical comparison branches, not independent training vehicles.
Production simulator, UI, calibrations and the frozen 100-cycle harness are not
modified. Variable-interval output must never be labelled one-Hz observations.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import numpy as np

from evsim.data_drive import DataDriveProfile
from evsim.history import HistoryStore
from evsim.operating import parking_power_w
from evsim.simulator import run_simulation as reference_simulation
from tools.experimental_cruise_simulator import run_simulation as candidate_simulation
from tools.validate_100_cycles import csv_write, experiment_config, json_write, public_metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def held_current_comparison(reference, candidate, flat_ranges):
    """Compare held interval currents over exact overlap, not interpolated jumps."""
    left = reference["observations"]
    right = candidate["observations"]
    i = j = 1
    absolute = normalized = weighted_square = duration = 0.0
    overlaps = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        lo = max(left[i-1]["timestamp_s"], right[j-1]["timestamp_s"])
        hi = min(a["timestamp_s"], b["timestamp_s"])
        if hi > lo + 1e-10:
            difference = abs(a["pack_current_a"]-b["pack_current_a"])
            for flat_lo, flat_hi in flat_ranges:
                weight = max(0.0, min(hi, flat_hi)-max(lo, flat_lo))
                if weight > 1e-10:
                    absolute = max(absolute, difference)
                    tolerance = max(0.2, 0.002*abs(a["pack_current_a"]))
                    normalized = max(normalized, difference/tolerance)
                    weighted_square += difference*difference*weight
                    duration += weight
                    overlaps += 1
        if a["timestamp_s"] <= b["timestamp_s"] + 1e-9:
            i += 1
        else:
            j += 1
    return dict(max_abs_a=absolute, max_tolerance_ratio=normalized,
                duration_weighted_rmse_a=(weighted_square/duration)**0.5 if duration else None,
                compared_duration_s=duration, overlap_intervals=overlaps,
                rule="Exact held-current interval overlaps on flat spans; first 10s after each speed transition excluded",
                tolerance="abs(error) <= max(0.2A, 0.2% of absolute reference current)")


def compare(reference, candidate, profile):
    a, b = reference["observations"], candidate["observations"]
    ta = np.asarray([r["timestamp_s"] for r in a])
    tb = np.asarray([r["timestamp_s"] for r in b])
    indices = np.searchsorted(ta, tb)
    indices = np.clip(indices, 0, len(ta)-1)
    previous = np.maximum(0, indices-1)
    indices = np.where(abs(ta[previous]-tb) < abs(ta[indices]-tb), previous, indices)
    exact = np.abs(ta[indices]-tb) <= 1e-7
    curve = {}
    for key in ("pack_voltage_v", "soc_bms_pct", "battery_temp_max_c", "battery_temp_min_c"):
        ya = np.asarray([r[key] for r in a])
        yb = np.asarray([r[key] for r in b])
        # Candidate points should coincide with original anchor/1s grid. Report
        # interpolation coverage explicitly if floating-point schedules diverge.
        reference_at_b = np.interp(tb, ta, ya)
        diff = yb-reference_at_b
        curve[key] = dict(max_abs=float(np.max(np.abs(diff))),
                          endpoint_difference=float(yb[-1]-ya[-1]),
                          rmse=float(np.mean(diff*diff)**0.5))
    offset = a[0]["timestamp_s"]
    flat_ranges = [(offset+x[0]+10, offset+y[0])
                   for x, y in zip(profile.rows, profile.rows[1:])
                   if abs(x[1]-y[1]) < 1e-9 and abs(x[2]-y[2]) < 1e-9
                   and y[0]-x[0] > 10]
    current = held_current_comparison(reference, candidate, flat_ranges)
    counters = {}
    for key in ("cumulative_charge_ah", "cumulative_discharge_ah",
                "cumulative_charge_kwh", "cumulative_discharge_kwh"):
        initial_a, final_a = a[0][key], a[-1][key]
        initial_b, final_b = b[0][key], b[-1][key]
        actual_a, actual_b = final_a-initial_a, final_b-initial_b
        counters[key] = dict(reference=actual_a, candidate=actual_b,
            absolute_difference=actual_b-actual_a,
            relative_error=abs(actual_b-actual_a)/max(abs(actual_a), 1e-12))
    da = a[-1]["odometer_km"]-a[0]["odometer_km"]
    db = b[-1]["odometer_km"]-b[0]["odometer_km"]
    event_a = reference["driving_event_summary"]["actual"]
    event_b = candidate["driving_event_summary"]["actual"]
    criteria = dict(
        both_completed=reference["status"] == candidate["status"] == "completed",
        same_initial_observations=a[0] == b[0],
        shared_timepoint_coverage=bool(np.all(exact)),
        pack_voltage_max_error_under_0p1V=curve["pack_voltage_v"]["max_abs"] <= 0.1,
        current_steady_span_tolerance=current["compared_duration_s"] > 0 and current["max_tolerance_ratio"] <= 1,
        endpoint_soc_error_under_0p02pp=abs(curve["soc_bms_pct"]["endpoint_difference"]) <= 0.02,
        temperature_max_error_under_0p05C=max(curve[k]["max_abs"] for k in ("battery_temp_min_c", "battery_temp_max_c")) <= 0.05,
        ah_and_energy_relative_errors_under_0p1pct=all(v["relative_error"] <= .001 for v in counters.values()),
        distance_error_under_1e_8km=abs(db-da) <= 1e-8,
        hard_event_counts_identical=event_a == event_b)
    return dict(criteria=criteria, all_criteria_passed=all(criteria.values()),
        curves=curve, current_away_transitions=current, counters=counters,
        distance=dict(reference_km=da, candidate_km=db, difference_km=db-da),
        events=dict(reference=event_a, candidate=event_b),
        time_alignment=dict(candidate_points=len(tb), exact_shared_points=int(exact.sum()),
                            interpolated_points=int((~exact).sum())),
        note="Acceptance limits were declared before inspecting results. This is a short numerical comparison, not long-term lifetime accuracy validation.")


def save_branch(output, name, result, wall):
    path = output / name
    csv_write(path / "obd_timeseries.csv", result["observations"])
    csv_write(path / "drive_events.csv", result["drive_events"])
    json_write(path / "private/final_checkpoint.json", result["final_checkpoint"])
    json_write(path / "config.json", result["config"])
    metrics = public_metrics(result)
    json_write(path / "public_metrics.json", metrics)
    return dict(wall_s=wall, observation_rows=len(result["observations"]),
                status=result["status"], duration_s=result["duration_s"],
                interval_min_s=min(r["interval_s"] for r in result["observations"][1:]),
                interval_max_s=max(r["interval_s"] for r in result["observations"][1:]),
                public_quality=metrics)


def make_plot(output, reference, candidate):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    ra, rb = reference["observations"], candidate["observations"]
    ta = np.asarray([r["timestamp_s"]-ra[0]["timestamp_s"] for r in ra])/60
    tb = np.asarray([r["timestamp_s"]-rb[0]["timestamp_s"] for r in rb])/60
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, key, label in zip(axes, ("pack_voltage_v", "soc_bms_pct", "battery_temp_max_c"),
                              ("Pack voltage (V)", "BMS SOC (%)", "Max module temperature (C)")):
        ax.plot(ta, [r[key] for r in ra], label="Original 1s", linewidth=1.2)
        ax.plot(tb, [r[key] for r in rb], label="Experimental steady 10s / ramps 1s",
                linewidth=.8, alpha=.8, linestyle="--")
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Driving elapsed time (min)")
    fig.suptitle("One identical checkpoint: numerical speed comparison (20 km)")
    fig.tight_layout()
    path = output / "comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/speed_benchmark_20261102")
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        parser.error("benchmark output must stay under project outputs")
    output.mkdir(parents=True, exist_ok=False)
    source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in
        (ROOT / "evsim/simulator.py", ROOT / "tools/experimental_cruise_simulator.py",
         ROOT / "tools/validate_100_cycles.py", Path(__file__))}
    c, payload = experiment_config()
    template = deepcopy(c)
    template["phases"] = [dict(name="template_relaxation", mode="rest", duration_s=10800,
                              ambient_temperature_c=25, park_power_w=parking_power_w(c),
                              sample_period_s=300, cycle_stage="conditioning")]
    template["cycle_context"] = dict(cycle_id=0, cycle_stage="conditioning", complete_cycle_on_success=False)
    template_db = output / "private/template.sqlite3"
    print("PREPARING ONE IDENTICAL RELAXED CHECKPOINT", flush=True)
    reference_simulation(template, progress=lambda x: print("TEMPLATE |", x, flush=True), history_db=template_db)
    template_snapshot = HistoryStore(template_db).get_battery(c["lifetime"]["battery_id"])["snapshot"]
    json_write(output / "private/initial_checkpoint.json", template_snapshot)
    snapshot_sha256 = hashlib.sha256(json.dumps(template_snapshot, sort_keys=True).encode()).hexdigest()
    profile = DataDriveProfile(c["phases"][0]["data_drive"], c["vehicle"], c["seed"])
    drive = deepcopy(c["phases"][0])
    for key in ("stop_soc_pct", "stop_when", "repeat_profile"):
        drive.pop(key, None)
    drive["duration_s"] = profile.duration_s
    c["phases"] = [drive]
    c["cycle_context"] = dict(cycle_id=1, cycle_stage="discharge", complete_cycle_on_success=False)
    json_write(output / "benchmark_config.json", dict(config=c, original_request=payload,
        original_checkpoint_sha256=snapshot_sha256, source_sha256=source_hashes,
        numerical_policies=dict(reference="Original 1s drive cadence",
            candidate="Max10s only inside constant-speed/grade anchor spans;1s ramps; original guards;variable interval output"),
        criteria=dict(pack_voltage_max_abs_v=.1, current_abs_or_relative="max(.2A,.2%) away transitions",
                      endpoint_soc_pp=.02, temperature_max_abs_c=.05, ah_energy_relative=.001,
                      distance_absolute_km=1e-8, hard_event_counts="identical"),
        concurrency_note="A separate original deep-cycle worker may be running concurrently; measured wall ratios are under that co-load."))
    results = {}
    branch_summaries = {}
    for name, runner, kwargs in (("reference_1s", reference_simulation, {}),
                                  ("candidate_steady10s", candidate_simulation, {"steady_drive_step_s":10})):
        db = output / "private" / f"{name}.sqlite3"
        shutil.copy2(template_db, db)
        copied = HistoryStore(db).get_battery(c["lifetime"]["battery_id"])["snapshot"]
        assert hashlib.sha256(json.dumps(copied, sort_keys=True).encode()).hexdigest() == snapshot_sha256
        print(f"BEGIN {name}", flush=True)
        begin = time.perf_counter()
        result = runner(c, progress=lambda x: print(name, "|", x, flush=True), history_db=db, **kwargs)
        wall = time.perf_counter()-begin
        print(f"END {name} wall_s={wall:.3f} rows={len(result['observations'])}", flush=True)
        results[name] = result
        branch_summaries[name] = save_branch(output, name, result, wall)
    for relative, expected in source_hashes.items():
        assert digest(ROOT / relative) == expected, f"Source changed during benchmark: {relative}"
    comparison = compare(results["reference_1s"], results["candidate_steady10s"], profile)
    plot = make_plot(output, results["reference_1s"], results["candidate_steady10s"])
    report = dict(status="completed", source_sha256=source_hashes,
                  branch_summaries=branch_summaries,
                  speedup=branch_summaries["reference_1s"]["wall_s"]/branch_summaries["candidate_steady10s"]["wall_s"],
                  comparison=comparison, plot=plot,
                  scope="One matched20km numerical comparison; not100cycles and not independent training vehicles",
                  production_files_changed=False, original_harness_changed=False)
    json_write(output / "benchmark.json", report)
    print(json.dumps({"speedup":report["speedup"], "criteria":comparison["criteria"],
                      "all_criteria_passed":comparison["all_criteria_passed"], "output":str(output)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
