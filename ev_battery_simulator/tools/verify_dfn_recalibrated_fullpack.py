"""One short real216-state DFN run through the existing controller/export path.

This isolated smoke run checks wiring and conservation, not vehicle accuracy.
No user ledger is opened. Accepted observation prefixes survive an interrupted
worker; the wrapper observes outputs without changing the plant or controller.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evsim.config import read_config,validate_config
from evsim.export import export_run,write_json
from evsim.operating import regen_charge_limit,regen_charge_policy
from evsim import history,simulator


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/dfn_vehicle_recalibration_20261103/full216_runtime")
    output=parser.parse_args().output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    artifact=ROOT/"calibration/dfn_vehicle_load.json"
    artifact_sha=hashlib.sha256(artifact.read_bytes()).hexdigest()
    config=read_config(ROOT/"configs/id3_dfn.json")
    assert config["vehicle"]["power_model"]["calibration_sha256"]==artifact_sha
    config.update(scenario_id="dfn_recalibrated_full216_SOC90_6s",sample_period_s=1)
    config["battery"].update(initial_soc_pct=90,initial_temperature_c=20,dfn_resolution="full")
    config["sensors"]["enabled"]=False
    config.pop("lifetime",None)
    assert (config["battery"]["series_groups"],config["battery"]["parallel_cells"],config["battery"]["modules"])==(108,2,9)
    profile=output/"input_profile.csv"
    profile.write_text("time_s,speed_kph,grade_pct\n0,60,0\n3,45,0\n6,60,0\n",encoding="utf-8")
    config["phases"]=[dict(name="brake_then_accelerate",mode="drive",duration_s=6,
        sample_period_s=1,ambient_temperature_c=20,profile_csv=str(profile),profile_time_mode="original")]
    config=validate_config(config)
    write_json(output/"input_config.json",config)
    started=time.perf_counter();captured={"rows":0,"pack":None,"history_calls":0}
    original_observe=simulator.ObservationLayer.observe
    original_factory=simulator.create_pack
    original_history=history.HistoryStore
    prefix=(output/"accepted_observation_prefix.csv").open("w",encoding="utf-8-sig",newline="")
    writer=None
    def progress(message):
        print(message,flush=True)
        write_json(output/"progress.json",dict(state="running",message=message,
            accepted_rows=captured["rows"],wall_s=time.perf_counter()-started))
    def observe(observer,pack,*args,**kwargs):
        nonlocal writer
        row=original_observe(observer,pack,*args,**kwargs)
        if writer is None:
            writer=csv.DictWriter(prefix,fieldnames=list(row));writer.writeheader()
        writer.writerow(row);prefix.flush();os.fsync(prefix.fileno());captured["rows"]+=1
        write_json(output/"progress.json",dict(state="running",accepted_rows=captured["rows"],
            last_accepted_time_s=row["timestamp_s"],last_current_a=row["pack_current_a"],
            wall_s=time.perf_counter()-started))
        return row
    def create_pack(*args,**kwargs):
        pack=original_factory(*args,**kwargs);captured["pack"]=pack;return pack
    def forbid_history(*args,**kwargs):
        captured["history_calls"]+=1
        raise AssertionError("Isolated full216 smoke must never open a history ledger")
    simulator.ObservationLayer.observe=observe
    simulator.create_pack=create_pack
    history.HistoryStore=forbid_history
    try:
        result=simulator.run_simulation(config,progress=progress)
    except BaseException as error:
        write_json(output/"assessment.json",dict(status="failed",error=str(error),
            traceback=traceback.format_exc(),accepted_rows=captured["rows"],
            prefix_preserved=True,wall_s=time.perf_counter()-started))
        raise
    finally:
        prefix.close()
        simulator.ObservationLayer.observe=original_observe
        simulator.create_pack=original_factory
        history.HistoryStore=original_history
    export_run(result,output/"run")
    manifest=json.loads((output/"run/manifest.json").read_text(encoding="utf-8"))
    rows=result["observations"];currents=[r["pack_current_a"] for r in rows]
    maximum_kcl=maximum_parallel=maximum_voltage_sum=0.
    for row,cells in zip(rows,result["cell_samples"]):
        maximum_kcl=max(maximum_kcl,max(abs(float(cells[i][1])+float(cells[i+1][1])-row["pack_current_a"]) for i in range(0,216,2)))
        maximum_parallel=max(maximum_parallel,max(abs(float(cells[i][0])-float(cells[i+1][0])) for i in range(0,216,2)))
        total=sum((float(cells[i][0])+float(cells[i+1][0]))/2 for i in range(0,216,2))-row["pack_current_a"]*config["battery"]["bus_resistance_ohm"]
        maximum_voltage_sum=max(maximum_voltage_sum,abs(total-row["pack_voltage_v"]))
    pack=captured["pack"]
    independent=len({id(e._accepted_solution) for e in pack.inner.engines})
    snapshot=output/"run/reproducibility/dfn_vehicle_load.json"
    policy_snapshot=output/"run/reproducibility/dfn_regen_charge_policy.json"
    policy=regen_charge_policy(config)
    voltage=rows[0]["cell_voltage_max_v"]
    allowed=regen_charge_limit(config,20,90,voltage,"drive",policy)
    backup=ROOT/"backups/dfn_before_vehicle_calibration_20261103/ev_battery_simulator/evsim/operating.py"
    spec=importlib.util.spec_from_file_location("evsim._pre_recalibration_regen",backup)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    old_limit=legacy.regen_charge_limit(config,20,90,voltage,"drive",legacy.regen_charge_policy())["current_limit_a"]
    assessment=dict(status="passed",scope="6s existing-controller smoke, not measured vehicle or lifetime validation",
        independent_DFN_states=independent,represented_physical_cells=216,
        completed_status=result["status"],duration_s=result["duration_s"],obd_rows=len(rows),columns=len(rows[0]),
        maximum_group_kcl_error_a=maximum_kcl,maximum_parallel_voltage_mismatch_v=maximum_parallel,
        maximum_pack_voltage_sum_error_v=maximum_voltage_sum,
        minimum_pack_current_a=min(currents),maximum_pack_current_a=max(currents),
        initial_BMS_SOC_pct=rows[0]["soc_bms_pct"],external_charge_target_pct=config["battery"]["charge_target_soc_pct"],
        legacy_shared_target_regen_limit_a=old_limit,current_separate_regen_limit_a=allowed["current_limit_a"],
        model_id=manifest["dfn_vehicle_demand"]["model_id"],vehicle_calibration_sha256=artifact_sha,
        exported_vehicle_snapshot_matches_source=snapshot.read_bytes()==artifact.read_bytes(),
        exported_regen_snapshot_matches_runtime=json.loads(policy_snapshot.read_text(encoding="utf-8"))==policy,
        history_store_calls=captured["history_calls"],accepted_prefix_rows=captured["rows"],
        wall_s=time.perf_counter()-started,report=str(output/"run/report.html"))
    assessment.update(cell_vit_rows=len(rows)*216,
        accepted_prefix_matches_export_bytes=(output/"accepted_observation_prefix.csv").read_bytes()==(output/"run/team_data/obd_timeseries.csv").read_bytes(),
        maximum_instantaneous_absolute_pack_power_kw=max(abs(r["pack_power_kw"]) for r in rows),
        maximum_accepted_power_error_w=manifest["power_control"]["maximum_accepted_power_error_w"],
        maximum_request_power_gap_w=manifest["power_control"]["maximum_request_power_gap_w"],
        request_gap_interpretation="Retained voltage/current permission can reject requested regenerative power; separate from accepted-target solver error",
        source_snapshot_files={"vehicle":"run/reproducibility/dfn_vehicle_load.json",
                               "regen":"run/reproducibility/dfn_regen_charge_policy.json"},
        source_sha256={"vehicle":hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                       "regen":hashlib.sha256(policy_snapshot.read_bytes()).hexdigest()})
    assert result["status"]=="completed" and result["duration_s"]==6
    assert independent==216 and len({x["independent_engine_id"] for x in result["dfn_cell_mapping"]})==216
    assert len(rows[0])==149 and len(rows)==7
    assert min(currents)<0<max(currents) and old_limit==0<allowed["current_limit_a"]
    assert maximum_kcl<1e-5 and maximum_parallel<2e-6 and maximum_voltage_sum<1e-6
    assert assessment["exported_vehicle_snapshot_matches_source"] and assessment["exported_regen_snapshot_matches_runtime"]
    assert assessment["history_store_calls"]==0
    assert assessment["accepted_prefix_matches_export_bytes"]
    assert assessment["maximum_instantaneous_absolute_pack_power_kw"]<180
    write_json(output/"assessment.json",assessment)
    write_json(output/"progress.json",dict(state="completed",accepted_rows=captured["rows"],wall_s=assessment["wall_s"]))
    print(json.dumps(assessment,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
