"""Isolated5s full216-state controller/export smoke, never a vehicle-accuracy test."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evsim.config import read_config,validate_config
from evsim.export import export_run,write_json
from evsim import history,simulator


def main():
    output=ROOT/"outputs/dfn_voltage_soc_regen_20261104/full_pack_smoke"
    output.mkdir(parents=True,exist_ok=False)
    config=read_config(ROOT/"configs/id3_dfn.json")
    config.update(scenario_id="DFN_full216_chargefirst_predictive_voltage_5s",sample_period_s=1)
    config["battery"].update(initial_soc_pct=90,initial_temperature_c=20,dfn_resolution="full")
    config["sensors"]["enabled"]=False
    config.pop("lifetime",None)
    profile=output/"input_profile.csv"
    profile.write_text("time_s,speed_kph,grade_pct\n0,60,0\n2,50,0\n4,60,0\n",encoding="utf-8")
    config["phases"]=[
        dict(name="charge_schema_first",mode="charge",duration_s=1,sample_period_s=1,
             ambient_temperature_c=20,charger_type="DC",charger_power_kw=50,charger_efficiency=.95),
        dict(name="brake_then_accelerate",mode="drive",duration_s=4,sample_period_s=1,
             ambient_temperature_c=20,profile_csv=str(profile),profile_time_mode="original")]
    config=validate_config(config)
    write_json(output/"input_config.json",config)
    start=time.perf_counter();captured={"pack":None,"history_calls":0,"rows":0}
    original_observe=simulator.ObservationLayer.observe
    original_factory=simulator.create_pack
    original_history=history.HistoryStore
    prefix=(output/"accepted_observation_prefix.csv").open("w",encoding="utf-8-sig",newline="")
    writer=None
    def progress(message):
        print(message,flush=True)
        write_json(output/"progress.json",dict(state="running",message=message,
            accepted_rows=captured["rows"],wall_s=time.perf_counter()-start))
    def observe(observer,pack,*args,**kwargs):
        nonlocal writer
        row=original_observe(observer,pack,*args,**kwargs)
        if writer is None:
            writer=csv.DictWriter(prefix,fieldnames=list(row));writer.writeheader()
        writer.writerow(row);prefix.flush();os.fsync(prefix.fileno());captured["rows"]+=1
        write_json(output/"progress.json",dict(state="running",accepted_rows=captured["rows"],
            accepted_time_s=row["timestamp_s"],wall_s=time.perf_counter()-start))
        return row
    def factory(*args,**kwargs):
        captured["pack"]=original_factory(*args,**kwargs)
        return captured["pack"]
    def forbid_history(*args,**kwargs):
        captured["history_calls"]+=1
        raise AssertionError("Isolated full-pack smoke must not open a user ledger")
    simulator.ObservationLayer.observe=observe
    simulator.create_pack=factory
    history.HistoryStore=forbid_history
    try:
        result=simulator.run_simulation(config,progress=progress)
    except BaseException as error:
        write_json(output/"assessment.json",dict(status="failed",error=str(error),
            traceback=traceback.format_exc(),prefix_preserved=True,accepted_rows=captured["rows"]))
        raise
    finally:
        prefix.close();simulator.ObservationLayer.observe=original_observe
        simulator.create_pack=original_factory;history.HistoryStore=original_history
    write_json(output/"physical_completion_before_export.json",dict(status=result["status"],
        duration_s=result["duration_s"],accepted_rows=len(result["observations"]),wall_s=time.perf_counter()-start))
    export_run(result,output/"run")
    metadata=json.loads((output/"run/manifest.json").read_text(encoding="utf-8"))
    rows=result["observations"];commands=result["power_control_events"];pack=captured["pack"]
    kcl=parallel=voltage_sum=0.
    for row,cells in zip(rows,result["cell_samples"]):
        cells=np.asarray(cells)
        kcl=max(kcl,float(np.max(abs(cells[::2,1]+cells[1::2,1]-row["pack_current_a"]))))
        parallel=max(parallel,float(np.max(abs(cells[::2,0]-cells[1::2,0]))))
        summed=float(np.sum((cells[::2,0]+cells[1::2,0])/2))-row["pack_current_a"]*config["battery"]["bus_resistance_ohm"]
        voltage_sum=max(voltage_sum,abs(summed-row["pack_voltage_v"]))
    accepted=[e._counters["accepted_steps"] for e in pack.inner.engines]
    cell_net=[e._counters["net_discharge_ah"] for e in pack.inner.engines]
    public_net=rows[-1]["cumulative_discharge_ah"]-rows[-1]["cumulative_charge_ah"]
    integrated_net=sum(c["current_a"]*c["interval_s"] for c in commands)/3600
    drive_regen=[v for v in commands if v["mode"]=="drive" and v["requested_power_w"]<0]
    limits=result["regen_limit_events"]
    all_limit_headers_equal=all(set(x)==set(limits[0]) for x in limits)
    all_command_headers_equal=all(set(x)==set(commands[0]) for x in commands)
    assert result["status"]=="completed" and result["duration_s"]==5
    assert len(pack.inner.engines)==216 and len({id(e._accepted_solution) for e in pack.inner.engines})==216
    assert len(rows)==6 and all(len(r)==149 for r in rows)
    assert kcl<1e-5 and parallel<2e-6 and voltage_sum<1e-6
    assert accepted==[5]*216 and abs(pack.state["time_s"]-5)<1e-8
    assert abs(public_net-integrated_net)<1e-10
    # Group pairs account for the full pack current, independent of imbalance.
    assert abs(sum(cell_net)/108-public_net)<1e-9
    assert drive_regen and all(v["voltage_ceiling_v"]==4.2 for v in drive_regen)
    assert all(v["maximum_sampled_endpoint_cell_voltage_v"]<=4.2+1e-8 for v in drive_regen)
    assert min(r["pack_current_a"] for r in rows)<0<max(r["pack_current_a"] for r in rows)
    assert all_limit_headers_equal and all_command_headers_equal and commands[0]["mode"]=="charge"
    assert commands[0]["voltage_ceiling_v"] is None
    assert (output/"run/private/state_initialization.json").is_file()
    assert captured["history_calls"]==0
    assert (output/"accepted_observation_prefix.csv").read_bytes()==(output/"run/team_data/obd_timeseries.csv").read_bytes()
    assert metadata["dfn_regen_control"]["drive_charging_records_missing_trial_voltage_constraint"]==0
    policy_path=ROOT/"calibration/dfn_regen_charge_policy.json"
    snapshot_policy=json.loads((output/"run/reproducibility/dfn_regen_charge_policy.json").read_text(encoding="utf-8"))
    assert snapshot_policy==json.loads(policy_path.read_text(encoding="utf-8"))
    with (output/"run/team_data/cell_vit.csv").open(encoding="utf-8-sig",newline="") as handle:
        exported_cells=list(csv.DictReader(handle))
    assert len(exported_cells)==1296 and len({r["independent_engine_id"] for r in exported_cells})==216
    summary=dict(status="passed",scope="5s wiring/conservation/CSV smoke; not new accuracy validation",
        duration_s=result["duration_s"],wall_s=time.perf_counter()-start,
        actual_independent_states=len(pack.inner.engines),represented_physical_cells=len(pack.state["cells"]),
        accepted_steps_per_cell_min=min(accepted),accepted_steps_per_cell_max=max(accepted),
        final_solver_clock_s=pack.state["time_s"],maximum_KCL_error_a=kcl,
        maximum_parallel_voltage_mismatch_v=parallel,maximum_pack_voltage_sum_error_v=voltage_sum,
        public_net_discharge_ah=public_net,integrated_command_net_discharge_ah=integrated_net,
        cell_group_mean_net_discharge_ah=sum(cell_net)/108,obd_rows=len(rows),obd_columns=len(rows[0]),
        cell_vit_rows=len(rows)*216,min_pack_current_a=min(r["pack_current_a"] for r in rows),
        max_pack_current_a=max(r["pack_current_a"] for r in rows),
        drive_regen_intervals=len(drive_regen),
        max_regen_trial_endpoint_cell_voltage_v=max(v["maximum_sampled_endpoint_cell_voltage_v"] for v in drive_regen),
        voltage_limited_intervals=sum(bool(v.get("voltage_limited")) for v in drive_regen),
        charge_first_then_drive_CSV_headers_equal=all_limit_headers_equal and all_command_headers_equal,
        maximum_accepted_power_error_w=metadata["power_control"]["maximum_accepted_power_error_w"],
        maximum_request_power_gap_w=metadata["power_control"]["maximum_request_power_gap_w"],
        initialization_method=metadata["initialization_method"],private_initialization_diagnostics=True,
        user_history_open_calls=captured["history_calls"],
        policy_sha256=hashlib.sha256((output/"run/reproducibility/dfn_regen_charge_policy.json").read_bytes()).hexdigest(),
        policy_source_file_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        policy_snapshot_semantically_equals_source=True,
        policy_snapshot_formatting_note="Snapshot JSON is serialized from the policy actually loaded in memory; raw-file byte hash may differ because formatting differs",
        actual_exported_cell_vit_rows=len(exported_cells),actual_exported_independent_engine_ids=216,
        clock_metadata_whitelist_missing=["physical_clock_offset_s","public_window_clock_start_s","clock_contract","counter_contract"],
        report=str(output/"run/report.html"))
    write_json(output/"assessment.json",summary)
    write_json(output/"progress.json",dict(state="completed",accepted_rows=len(rows),wall_s=summary["wall_s"]))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
