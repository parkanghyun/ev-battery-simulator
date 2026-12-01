"""Compare guarded acceleration on three short isolated vehicle windows."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "ev_battery_electrochemical")]
from evsim.config import validate_config
from evsim.durable_run import DurableRunJournal
from evsim.m50t_long_rom import M50TLongROMVehiclePack
from evsim.operating import parking_power_w
from evsim.simulator import run_simulation


def drive(path, name):
    return dict(name=name, mode="drive", duration_s=44, ambient_temperature_c=20,
                profile_csv=str(path), profile_time_mode="original", sample_period_s=1)


def charge():
    # Near-target window uses the effective 80% taxi threshold (0.05 pp
    # below the controller target), while retaining the real 80% BMS taper.
    return dict(name="dc_target", mode="charge", duration_s=240, ambient_temperature_c=20,
                charger_type="DC", charger_power_kw=50, charger_efficiency=.96,
                sample_period_s=30, stop_soc_pct=79.95, stop_when="above")


def scenario(case, directory):
    config = json.loads((ROOT / "configs/m50t_dfn.json").read_text(encoding="utf-8"))
    config["sensors"]["enabled"] = False
    config["lifetime"] = dict(enabled=True, repeat_days=1, battery_id="M50T-SHORT-COMPARISON")
    config["battery"].update(initial_soc_pct=76 if case == "drive" else 79.925,
                             initial_temperature_c=20, charge_target_soc_pct=80, minimum_soc_pct=20)
    if case != "drive":
        config["cycling"] = dict(cycle_count=1, discharge_stop_mode="distance",
            upper_soc_pct=80, lower_soc_pct=20, post_charge_rest_s=0, max_stage_duration_s=1800)
    path = directory / "pulse.csv"
    path.write_text("time_s,speed_kph,grade_pct\n0,0,0\n4,43,0\n28,43,0\n32,0,0\n44,0,0\n",
                    encoding="utf-8")
    parking = dict(name="depot_off_park", mode="rest", duration_s=900, ambient_temperature_c=20,
                   park_power_w=parking_power_w(config), sample_period_s=300)
    config["phases"] = {
        "drive": [drive(path, "hard_events")],
        "charge": [charge()],
        "park": [charge(), parking, drive(path, "restart")],
    }[case]
    return validate_config(config)


def run_window(pack, checkpoint, config, case, directory, policy):
    fast_search, active, long_park = policy
    pack._restore(checkpoint)
    pack._fast_current_search = fast_search
    pack._power_search_hint = None
    pack.adaptive_active = active
    pack.park_step_cap_s = 120. if long_park else 60.
    for stats in getattr(pack, "adaptive_step_stats", {}).values():
        stats.update(attempted=0, accepted=0, fallback=0)
    counts = Counter()
    current_intervals = Counter()
    largest = {}
    messages = Counter()
    first_lithium = pack.inner.batch.state["fixed_geometry_lithium_mol"].copy()
    held, power, park = pack._held_interval, pack.step_power, pack.inner.step_park_current

    def measured_held(dt, current, ambient, cooling):
        counts["held_trials"] += 1
        return held(dt, current, ambient, cooling)

    def measured_power(dt, requested, ambient, *args, **kwargs):
        counts["power_calls"] += 1
        result = power(dt, requested, ambient, *args, **kwargs)
        current_intervals[round(dt, 6)] += 1
        return result

    def measured_park(dt, *args, **kwargs):
        counts["park_physics_trials"] += 1
        result = park(dt, *args, **kwargs)
        if dt > 60.:
            counts["park_trials_accepted_over_60s"] += 1
        return result

    def progress(message):
        if message.startswith("ROM_"):
            messages[message.split()[0]] += 1

    pack._held_interval, pack.step_power = measured_held, measured_power
    pack.inner.step_park_current = measured_park
    try:
        journal = DurableRunJournal(directory / "runtime.sqlite3", config,
            source_manifest={"benchmark": policy}, origin_pack_id="short_window_origin",
            retain_diagnostics=False)
        start = time.perf_counter()
        result = run_simulation(config, progress, durable=journal,
                                pack_factory=lambda *args, **kwargs: pack)
        seconds = time.perf_counter() - start
    finally:
        pack._held_interval, pack.step_power = held, power
        pack.inner.step_park_current = park
    end = pack.inner.batch.state
    diagnostics = pack.inner.last_step_diagnostics
    for key in ("max_kcl_residual_a", "max_common_voltage_residual_v"):
        if key in diagnostics:
            largest[key] = diagnostics[key]
    rows = result["observations"]
    trace = np.array([[r[key] for key in ("timestamp_s", "pack_voltage_v", "pack_current_a",
        "battery_temp_min_c", "battery_temp_max_c", "soc_bms_pct", "odometer_km")] for r in rows])
    ending = {key: rows[-1][key] for key in ("cumulative_charge_ah", "cumulative_discharge_ah",
        "cumulative_charge_kwh", "cumulative_discharge_kwh", "soc_bms_pct", "odometer_km")}
    phases = result["phase_terminations"]
    timing = {p["phase"]: p["wall_seconds"] for p in result["stage_wall_time"]["phases"]}
    return dict(wall_seconds=seconds, phase_wall_seconds=timing, status=result["status"],
        stop_reason=result["stop_reason"], durations_s={p["phase"]: p["duration_s"] for p in phases},
        reached={p["phase"]: p["target_reached"] for p in phases}, counters=dict(counts),
        accepted_power_intervals=dict(sorted(current_intervals.items())), retry_messages=dict(messages),
        policy_diagnostics=deepcopy(getattr(pack, "adaptive_step_stats", {})),
        final_pack_diagnostics=largest, rows=len(rows), ending=ending,
        terminal_temperature_spread_c=trace[-1, 4]-trace[-1, 3],
        lithium_max_change_mol=float(np.max(np.abs(end["fixed_geometry_lithium_mol"]-first_lithium))),
        peak_discharge_a=float(np.max(trace[1:, 2])), peak_charge_a=float(np.min(trace[1:, 2])),
        trace=trace)


def compare(baseline, candidate):
    ref, test = baseline["trace"], candidate["trace"]
    # Compare at actual common observation times. A held current is compared
    # at its right endpoint and would be shifted by ordinary interpolation.
    idx = np.searchsorted(test[:, 0], ref[:, 0])
    clipped = np.minimum(idx, len(test)-1)
    same = (idx < len(test)) & (np.abs(test[clipped, 0] - ref[:, 0]) < 1e-7)
    rows = np.abs(ref[same, 1:] - test[clipped[same], 1:])
    return dict(wall_speedup=baseline["wall_seconds"]/candidate["wall_seconds"],
        phase_speedup={key: seconds/candidate["phase_wall_seconds"][key]
                       for key, seconds in baseline["phase_wall_seconds"].items()
                       if candidate["phase_wall_seconds"].get(key, 0)>0},
        matched_time_samples=int(np.count_nonzero(same)),
        max_common_time_difference=dict(zip(("voltage_v","current_a","temp_min_c","temp_max_c","soc_pp","km"),
                                            np.max(rows, axis=0).tolist())),
        ending_delta={k: candidate["ending"][k]-v for k,v in baseline["ending"].items()},
        duration_delta_s={key: candidate["durations_s"][key]-duration
                          for key,duration in baseline["durations_s"].items()
                          if key in candidate["durations_s"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("drive", "charge", "park"), action="append")
    parser.add_argument("--backend", choices=("jax_cpu","casadi"), default="jax_cpu")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--current-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(host=platform.node(), os=platform.platform(), logical_cpus=os.cpu_count(),
                  backend=args.backend, cases={})
    with tempfile.TemporaryDirectory(prefix="m50t-short-windows-") as work:
        directory = Path(work)
        for case in args.case or ("drive", "charge", "park"):
            config = scenario(case, directory)
            print(f"Initializing {case}", flush=True)
            options = ({} if args.baseline_only or args.current_only
                       else {"adaptive_parking": True})
            pack = M50TLongROMVehiclePack(config, lambda _: None, backend=args.backend, **options)
            checkpoint = pack._snapshot()
            # Precompile the frequently used electrical path outside timing.
            pack.step_power(1., 2000., 20.)
            policies = {"baseline": (False, False, False)}
            if not args.baseline_only:
                policies["current"] = (True, False, False)
            if not (args.baseline_only or args.current_only):
                if case != "park":
                    policies["active"] = (True, True, False)
                else:
                    policies["parking"] = (True, False, True)
            results = {}
            for name, policy in policies.items():
                print(f"Running {case}/{name}", flush=True)
                value = run_window(pack, checkpoint, config, case, directory / f"{case}_{name}", policy)
                results[name] = value
                if name != "baseline":
                    value["vs_baseline"] = compare(results["baseline"], value)
                    if name != "current":
                        value["vs_current"] = compare(results["current"], value)
                print(f"{case}/{name} {value['status']} {value['wall_seconds']:.2f}s "
                      f"{value['counters']} {value['stop_reason']}", flush=True)
                report["cases"][case] = {
                    name: {key: item for key,item in value.items() if key != "trace"}
                    for name,value in results.items()
                }
                args.output.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.output.with_suffix(".tmp")
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                temporary.replace(args.output)
            pack.close()


if __name__ == "__main__":
    main()
