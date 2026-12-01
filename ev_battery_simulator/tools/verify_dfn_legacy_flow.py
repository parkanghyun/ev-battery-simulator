"""Small-pack acceptance of the original cycle, history and CSV/report flow.

This low-power 2S2P fixture checks software integration, not EV performance or
aging accuracy. All output and its history DB stay in a dedicated acceptance
directory; existing vehicle records and the original 100-cycle experiment are
never opened. Run from the project root with the existing environment.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evsim.config import read_config, validate_config
from evsim.history import HistoryStore
from run_cycles import run_cycles


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT/"outputs/dfn_in_place_acceptance")
    parser.add_argument("--assess-only", action="store_true", help="Read an already computed acceptance without rerunning physics")
    args = parser.parse_args(argv)
    base = args.base.resolve()
    output = base/"legacy_flow"
    inputs = base/"private/legacy_flow_inputs"
    db = base/"private/legacy_flow_history.sqlite3"
    if args.assess_only:
        manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8-sig"))
        result = assess(base, output, db, manifest, wall_s=None)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0
    if output.exists() or db.exists():
        raise RuntimeError("Acceptance output/history already exists; keep it and choose a new --base")
    inputs.mkdir(parents=True, exist_ok=True)
    profile = inputs/"low_power.csv"
    profile.write_text("time_s,speed_kph,grade_pct\n0,0,0\n1,0.5,0\n2,0.5,0\n3,0,0\n", encoding="utf-8")
    c = read_config(ROOT/"configs/cycles_dfn.json")
    c["scenario_id"] = "DFN_existing_flow_2S2P_acceptance"
    c["sensors"]["enabled"] = False
    c["battery"].update(series_groups=2, parallel_cells=2, modules=1,
                        initial_soc_pct=60, initial_temperature_c=20,
                        charge_target_soc_pct=60, dfn_resolution="full")
    c["vehicle"].update(auxiliary_power_w=0, mass_kg=500)
    c["lifetime"]["battery_id"] = "acceptance_2S2P"
    c["cycling"].update(cycle_count=2, discharge_stop_mode="distance", upper_soc_pct=60,
                        lower_soc_pct=20, post_charge_rest_s=0, max_stage_duration_s=600)
    c["phases"] = [dict(name="drive", mode="drive", duration_s=3,
                        ambient_temperature_c=20, profile_csv=str(profile),
                        profile_time_mode="original", cycle_stage="discharge"),
                    dict(name="charge", mode="charge", duration_s=600,
                        ambient_temperature_c=20, charger_type="AC", charger_power_kw=.1,
                        charger_efficiency=.93, sample_period_s=30,
                        stop_soc_pct=60, stop_when="above", cycle_stage="charge")]
    c = validate_config(c)
    (inputs/"config.json").write_text(json.dumps(c, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    started = time.perf_counter()
    manifest = run_cycles(c, output, progress=lambda value: print(value, flush=True), history_db=db)
    wall_s = time.perf_counter()-started
    result = assess(base, output, db, manifest, wall_s)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


def assess(base, output, db, manifest, wall_s):
    obd = load_rows(output/"team_data/obd_timeseries.csv")
    vit = load_rows(output/"team_data/cell_vit.csv")
    cycles = load_rows(output/"team_data/cycle_summary.csv")
    saved = HistoryStore(db).get_battery("acceptance_2S2P")
    assert manifest["status"] == "completed"
    assert manifest["cycle_protocol"]["completed_cycles"] == 2
    assert saved["snapshot"]["completed_cycles"] == 2
    assert len(cycles) == 2 and all(r["status"] == "completed" for r in cycles)
    timestamps = [float(row["timestamp_s"]) for row in obd]
    assert all(b >= a for a, b in zip(timestamps, timestamps[1:]))
    observation_keys = [(float(row["timestamp_s"]), row["cycle_id"]) for row in obd]
    assert len(set(observation_keys)) == len(observation_keys)
    for previous, current in zip(obd, obd[1:]):
        if float(current["timestamp_s"]) == float(previous["timestamp_s"]):
            assert current["cycle_id"] != previous["cycle_id"]
            assert float(current["interval_s"]) == 0
    assert len(vit) == 4*len(obd)
    assert len({row["origin_pack_id"] for row in obd}) == 1
    assert {int(row["independent_engine_id"]) for row in vit} == {1, 2, 3, 4}
    by_time = defaultdict(list)
    for row in vit:
        by_time[(float(row["timestamp_s"]), row["cycle_id"])].append(row)
    current_error, voltage_error = 0., 0.
    for row in obd:
        cells = by_time[(float(row["timestamp_s"]), row["cycle_id"])]
        assert len(cells) == 4
        groups = [[cell for cell in cells if int(cell["series_group_id"]) == group] for group in (1, 2)]
        for group in groups:
            current_error = max(current_error, abs(sum(float(cell["current_a"]) for cell in group)
                                                   - float(row["pack_current_a"])))
        voltage_error = max(voltage_error, abs(sum(sum(float(cell["voltage_v"]) for cell in group)/2
                                                   for group in groups)-float(row["pack_voltage_v"])))
    assert current_error < 1e-8 and voltage_error < 1e-8
    forbidden = {"capacity_soh_model_pct", "capacity_parameter_retention_pct", "rul_true", "rul_cycles"}
    assert not forbidden.intersection(obd[0])
    assert (output/"report.html").is_file()
    result = dict(status="passed", fixture="low-power 2S2P integration; not EV validation",
        completed_cycles=2, independent_dfn_states=4, obd_rows=len(obd), cell_vit_rows=len(vit),
        public_columns=len(obd[0]), cycle_summary_rows=len(cycles), wall_s=wall_s,
        elapsed_s=timestamps[-1], origin_pack_id=saved["origin_pack_id"],
        maximum_group_current_sum_error_a=current_error,
        maximum_pack_voltage_sum_error_v=voltage_error,
        unique_time_cycle_observations=True,
        shared_time_cycle_boundary_rows_preserved_with_zero_interval=True,
        private_capacity_labels_absent_from_public_csv=True,
        report=str(output/"report.html"), history=str(db))
    (base/"legacy_flow_acceptance.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
