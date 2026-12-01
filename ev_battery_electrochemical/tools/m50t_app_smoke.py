"""Short actual M50T application flow in an isolated ledger, never100cycles."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sys
import time

LIBRARY=Path(__file__).resolve().parents[1]
APP=LIBRARY.parent/"ev_battery_simulator"
sys.path.insert(0,str(APP))
sys.path.insert(0,str(LIBRARY))


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True)
    p.add_argument("--quick",action="store_true",help="One actual drive second plus restart; no cycles")
    p.add_argument("--compute-mode",choices=("reference","fast","guarded_fast"),default="reference")
    args=p.parse_args()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    from evsim.config import read_config,validate_config
    from evsim.simulator import run_simulation
    from evsim.battery import create_pack
    from evsim.export import export_run
    from evsim.public_output import finalize_public_output,RAW_FIELDS
    profile=out/"drive.csv"
    profile.write_text("time_s,speed_kph,grade_pct\n0,0,0\n1,5,0\n2,0,0\n",encoding="utf-8")
    c=read_config(APP/"configs/m50t_dfn.json")
    c["battery"].update(dfn_series_grouping="independent",dfn_mesh_profile="reference",
                         dfn_power_tolerance_relative=1e-6)
    if args.compute_mode!="reference":
        c["battery"].update(dfn_mesh_profile="fast",dfn_power_tolerance_relative=.001)
    if args.compute_mode=="guarded_fast":
        c["battery"]["dfn_series_grouping"]="guarded_module3"
    c.update(scenario_id="M50T_short_actual_application_check")
    c["lifetime"]=dict(enabled=True,battery_id="M50T-ISOLATED-SMOKE",repeat_days=1)
    c["phases"]=[dict(name="drive_and_regen",mode="drive",duration_s=2.,ambient_temperature_c=25.,
        profile_csv=str(profile),profile_time_mode="original"),
        dict(name="parking",mode="rest",duration_s=1.,ambient_temperature_c=25.,park_power_w=24.1666666667),
        dict(name="charge",mode="charge",duration_s=1.,ambient_temperature_c=25.,
             charger_type="AC",charger_power_kw=7.,charger_efficiency=.93)]
    if args.quick:
        c["phases"]=c["phases"][:1]
        c["phases"][0]["duration_s"]=1.
    validate_config(c)
    started=time.perf_counter();result=run_simulation(c,history_db=out/"isolated_history.sqlite3",progress=lambda m:print(m,flush=True))
    wall=time.perf_counter()-started
    export_run(result,out/"result");finalize_public_output(out/"result",vehicle_id="M50T-ISOLATED-SMOKE")
    raw=out/"result/team_data/raw_input.csv"
    with raw.open(encoding="utf-8-sig",newline="") as handle:
        reader=csv.DictReader(handle);fields=reader.fieldnames;rows=list(reader)
    assert tuple(fields)==RAW_FIELDS
    assert result["status"]=="completed",result.get("stop_reason",result["status"])
    expected_times=[0,1] if args.quick else [0,1,2,3,4]
    assert len(rows)==len(expected_times) and [float(r["timestamp_s"]) for r in rows]==expected_times
    assert all(math.isfinite(float(r[k])) for r in rows for k in RAW_FIELDS[2:])
    assert float(rows[1]["current_a"])>0
    if not args.quick:
        assert float(rows[2]["current_a"])<0 and float(rows[-1]["current_a"])<0
    checkpoint=result["final_checkpoint"]
    # The history wrapper stores full plant state, not an initial-SOC restart.
    plant_checkpoint=checkpoint["pack"]
    t=time.perf_counter();pack=create_pack(c,checkpoint=plant_checkpoint,progress=lambda _:None)
    saved_voltage=pack.state["pack_voltage_v"]
    snapshot=pack._snapshot();pack.step(1.,2.,25.,mode="drive");v1=pack.state["pack_voltage_v"]
    pack._restore(snapshot);pack.step(1.,2.,25.,mode="drive");v2=pack.state["pack_voltage_v"]
    assert v1==v2
    assert abs(saved_voltage-float(rows[-1]["voltage_v"]))<1e-9
    guarded=args.compute_mode=="guarded_fast"
    expected_engines=216 if guarded else 864
    assert len(pack.inner.engines)==expected_engines and len(pack.dfn_cell_mapping)==3456
    assert pack.inner.serial_multiplicity==(None if guarded else 1)
    assert len({(m["series_group"],m["parallel_branch"]) for m in pack.dfn_cell_mapping})==3456
    if guarded:
        assert pack.inner.zone_serial_multiplicities==[1,1,10]*9
    assert abs(pack.last_thermal_balance["energy_residual_j"])<1e-7
    summary=dict(status="passed",simulation_seconds=expected_times[-1],application_wall_seconds=wall,
        restore_and_two_repeated_steps_wall_seconds=time.perf_counter()-t,
        raw_fields=fields,raw_rows=rows,physical_cells=3456,independent_DFNs=expected_engines,
        compute_mode=args.compute_mode,serial_groups=108,serial_multiplicity=pack.inner.serial_multiplicity,
        parallel_representatives=8,
        execution_policy=pack.inner.execution_policy,
        restored_final_voltage_v=saved_voltage,repeated_next_step_voltage_difference_v=abs(v1-v2),
        max_kcl_residual_a=pack.inner.last_step_diagnostics["max_kcl_residual_a"],
        max_common_voltage_residual_v=pack.inner.last_step_diagnostics["max_common_voltage_residual_v"],
        thermal_balance=pack.last_thermal_balance,ageing=pack.aging_diagnostics,
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        scope="Actual short integration/interface/restart check, not cycle/lifetime/real-vehicle accuracy validation")
    pack.close()
    (out/"assessment.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k not in ('ageing','raw_rows')},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
