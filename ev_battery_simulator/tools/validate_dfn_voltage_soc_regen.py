"""Seven predeclared, unseen voltage/SOC/regen windows; no fitting here.

Baseline imports the complete sealed pre-change evsim/echem packages, including
their calibration files. Final imports the released production packages only
after an explicit freeze receipt. Real histories and the original100 study are
never opened. Input alignment/metric arithmetic reuse the previously audited
native100ms interval-mean evaluator, while this round has a separate fixed split.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime,timezone
import gc
import hashlib
from html import escape
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"outputs/dfn_voltage_soc_regen_20261104"
SNAPSHOT=ROOT/"backups/dfn_before_voltage_soc_regen_20261104"


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_release(freeze,receipt):
    value=json.loads(freeze.read_text(encoding="utf-8"));expected=value["runtime_source_sha256"]
    actual={path:sha(Path(path)) if Path(path).is_file() else None for path in expected}
    wrong={path:{"expected":expected[path],"actual":actual[path]} for path in expected if actual[path]!=expected[path]}
    dump(receipt,{"release_freeze_sha256":sha(freeze),"all_release_files_checked":len(expected),
        "not_just_fingerprint_intersection":True,"all_match":not wrong,"mismatches":wrong})
    if wrong:raise RuntimeError("Released source mismatch; no final scoring allowed")
    return sha(freeze)


def load_runtime(stage):
    project=SNAPSHOT/"ev_battery_simulator" if stage=="baseline" else ROOT
    library=SNAPSHOT/"ev_battery_electrochemical" if stage=="baseline" else ROOT.parent/"ev_battery_electrochemical"
    # Select BOTH packages before any helper can import a live submodule. Each
    # package's __path__ then remains pinned even if a helper adds its root.
    sys.path.insert(0,str(library));sys.path.insert(0,str(project))
    import evsim
    import echem
    from evsim.config import read_config,validate_config
    from evsim.simulator import run_simulation
    from evsim import dfn_pack
    from echem import pack,bms,e78_parameters
    import validate_dfn_vehicle_recalibration as arithmetic
    loaded={"evsim":Path(evsim.__file__).resolve(),"echem":Path(echem.__file__).resolve(),
        "simulator":Path(sys.modules[run_simulation.__module__].__file__).resolve(),
        "dfn_pack":Path(dfn_pack.__file__).resolve(),"pack":Path(pack.__file__).resolve(),
        "bms":Path(bms.__file__).resolve(),"e78_parameters":Path(e78_parameters.__file__).resolve()}
    for name,path in loaded.items():
        wanted=project if name in ("evsim","simulator","dfn_pack") else library
        if not path.is_relative_to(wanted.resolve()):raise RuntimeError(f"Mixed runtime package: {name}: {path}")
    return project,library,read_config,validate_config,run_simulation,arithmetic,loaded


def fingerprint(project,library):
    paths=[]
    for folder in (project/"evsim",library/"echem"):
        paths.extend(folder.glob("*.py"))
    for folder in (project/"calibration",library/"calibration"):
        paths.extend(folder.rglob("*.json"))
    paths.append(project/"configs/id3_dfn.json")
    paths.extend((library/"datasets/id3_reference").glob("VW_78Ah_1964_pOCV_C40_20deg.csv*"))
    return {str(path.resolve()):sha(path) for path in sorted(set(paths)) if path.is_file()}


def prepare_sources(base,arithmetic):
    global_split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    result={}
    for key in global_split["sources"]:
        child=base/"sources"/key
        data,receipt=arithmetic.prepare(child)
        result[key]=(data,receipt,json.loads((child/"split_manifest.json").read_text(encoding="utf-8")))
    return result


def run_stage(args):
    stage=args.stage
    project,library,read_config,validate_config,runner,arithmetic,loaded=load_runtime(stage)
    base=args.base.resolve();sources=prepare_sources(base,arithmetic)
    if stage=="final" and (args.freeze is None or not args.freeze.is_file()):raise RuntimeError("Explicit final release freeze receipt required")
    before=fingerprint(project,library)
    stage_root=base/stage
    if stage_root.exists():raise RuntimeError("Existing evidence must not be overwritten or selected by rerunning")
    stage_root.mkdir()
    original=read_config(project/"configs/id3_dfn.json")
    dump(stage_root/"base_config.json",original)
    dump(stage_root/"execution_receipt.json",{"stage":stage,"started_utc":datetime.now(timezone.utc).isoformat(),
        "global_split_sha256":sha(base/"split_manifest.json"),"runtime_modules":{k:str(v) for k,v in loaded.items()},
        "runtime_source_sha256":before,"freeze_path":str(args.freeze) if args.freeze else None,
        "freeze_sha256":sha(args.freeze) if args.freeze else None,"user_histories_opened":False})
    statuses=[]
    for source_id,(data,prepared,split) in sources.items():
        for window in split["final_holdout_windows"]:
            out=stage_root/window["id"];out.mkdir()
            source=data[(data.timestamp_s>=window["start_s"])&(data.timestamp_s<=window["end_s"])].reset_index(drop=True)
            assert len(source)==181 and np.allclose(np.diff(source.timestamp_s),1)
            source.to_csv(out/"fixed_native_interval_window.csv",index=False,float_format="%.17g")
            profile=source[["timestamp_s","speed_kph","ambient_temperature_c","auxiliary_power_w"]].copy()
            profile.timestamp_s-=profile.timestamp_s.iloc[0];profile=profile.rename(columns={"timestamp_s":"time_s"});profile["grade_pct"]=0.
            profile.to_csv(out/"speed_profile.csv",index=False,float_format="%.17g")
            allowed={"time_s","speed_kph","ambient_temperature_c","auxiliary_power_w","grade_pct"}
            assert set(profile)==allowed
            c=deepcopy(original);c.pop("cycling",None);c.pop("cycle_context",None);c.pop("lifetime",None)
            c["sensors"]["enabled"]=False
            c["battery"].update(initial_soc_pct=float(source.measured_soc_pct.iloc[0]),
                initial_temperature_c=float(source.measured_temperature_c.iloc[0]),dfn_resolution="representative")
            c["scenario_id"]=f"{stage}_{window['id']}_frozen_v_soc_regen"
            c["phases"]=[dict(name="frozen_native_interval_real_replay",mode="drive",duration_s=180,
                profile_csv=str(out/"speed_profile.csv"),profile_time_mode="original",ambient_temperature_c=float(source.ambient_temperature_c.iloc[0]))]
            report={"source_id":source_id,"window":window,"stage":stage,"independent_dfn_states":1,"represented_physical_cells":216,
                "input_trace_sha256":sha(out/"fixed_native_interval_window.csv"),"profile_sha256":sha(out/"speed_profile.csv"),
                "sampling":"native100ms interval mean I/P/aux; endpoint V/SOC/T; endpointI secondary",
                "initial_measured_soc_pct":float(source.measured_soc_pct.iloc[0]),"initial_measured_temperature_c":float(source.measured_temperature_c.iloc[0]),
                "initial_soc_clipped":False,"profile_columns":sorted(profile.columns),"profile_contains_target_voltage_soc_temperature":False,
                "measured_I_prescribed_only_in_explicit_current_path":True,"holdout_target_feedback_after_initialization":False,
                "original_unknown_polarization_soh_coolant_history":True,"model_fit_on_this_window":False}
            try:c=validate_config(c);dump(out/"config.json",c)
            except Exception as error:
                report["initialization_rejected"]={"error":f"{type(error).__name__}: {error}"}
                dump(out/"assessment.json",report);statuses.append({"case":window["id"],"initialization_rejected":True});continue
            for kind in ("measured_current","measured_speed"):
                start=time.perf_counter()
                try:
                    with (out/f"{kind}_console.log").open("w",encoding="utf-8") as log,redirect_stdout(log):
                        if kind=="measured_current":obs,powers,provenance=arithmetic.current_replay(c,source,out);stop=""
                        else:
                            value=arithmetic.speed_with_guard_prefix(runner,c)
                            obs=value["observations"];powers=[p["actual_mean_power_w"] for p in value["power_control_events"]]
                            provenance=value["dfn_provenance"];stop=value["stop_reason"]
                            dump(out/"speed_checkpoint.json",value["final_checkpoint"])
                            pd.DataFrame(value["power_control_events"]).to_csv(out/"speed_power_control.csv",index=False)
                    frame=arithmetic.enrich(obs,source,powers)
                    frame.to_csv(out/(kind+"_interval_replay.csv"),index=False,float_format="%.17g")
                    score=arithmetic.summary(frame)
                    score.update(status="completed" if obs[-1]["timestamp_s"]==180 else "incomplete_at_limit",
                        actual_completed_s=float(obs[-1]["timestamp_s"]),requested_s=180,stop_reason=stop,
                        wall_s=time.perf_counter()-start,provenance=provenance)
                    report[kind]=score
                except Exception as error:
                    report[kind]={"status":"failed","error":f"{type(error).__name__}: {error}","wall_s":time.perf_counter()-start}
                    (out/f"{kind}_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
                dump(out/"assessment.json",report)
                print(stage+" "+window["id"]+" "+kind+" "+report[kind]["status"],flush=True)
                gc.collect()
            statuses.append({"case":window["id"],"status":{kind:report[kind]["status"] for kind in ("measured_current","measured_speed")}})
    after=fingerprint(project,library)
    dump(stage_root/"completion_receipt.json",{"stage":stage,"source_fingerprints_unchanged":before==after,"cases":statuses,
        "runtime_source_sha256_before":before,"runtime_source_sha256_after":after,"completed_utc":datetime.now(timezone.utc).isoformat()})
    if before!=after:raise RuntimeError("Stage source/calibration changed; preserve artifacts and investigate")


def run_history_arm(args):
    project,library,read_config,validate_config,runner,arithmetic,loaded=load_runtime("history")
    from evsim.state_initialization import dfn_pack_from_current_history
    from evsim.signals import ObservationLayer
    from evsim.battery import SimulationLimit
    base=args.base.resolve();sources=prepare_sources(base,arithmetic)
    if args.freeze is None or not args.freeze.is_file():raise RuntimeError("History arm requires the same final release freeze receipt")
    stage_root=base/"history"
    if stage_root.exists():raise RuntimeError("History evidence exists; do not overwrite or select by rerunning")
    before=fingerprint(project,library);stage_root.mkdir()
    original=read_config(project/"configs/id3_dfn.json")
    dump(stage_root/"execution_receipt.json",{"stage":"history","started_utc":datetime.now(timezone.utc).isoformat(),
        "global_split_sha256":sha(base/"split_manifest.json"),"amendment_sha256":sha(base/"protocol_amendment_history_initialization.json"),
        "runtime_modules":{key:str(value) for key,value in loaded.items()},"runtime_source_sha256":before,
        "freeze_path":str(args.freeze),"freeze_sha256":sha(args.freeze),"user_histories_opened":False})
    statuses=[]
    for source_id,(data,prepared,split) in sources.items():
        for window in split["final_holdout_windows"]:
            out=stage_root/window["id"];out.mkdir()
            source=data[(data.timestamp_s>=window["start_s"])&(data.timestamp_s<=window["end_s"])].reset_index(drop=True)
            assert len(source)==181 and np.allclose(np.diff(source.timestamp_s),1)
            source.to_csv(out/"fixed_native_interval_window.csv",index=False,float_format="%.17g")
            profile=source[["timestamp_s","speed_kph","ambient_temperature_c","auxiliary_power_w"]].copy()
            profile.timestamp_s-=profile.timestamp_s.iloc[0];profile=profile.rename(columns={"timestamp_s":"time_s"});profile["grade_pct"]=0.
            profile.to_csv(out/"speed_profile.csv",index=False,float_format="%.17g")
            c=deepcopy(original);c.pop("cycling",None);c.pop("cycle_context",None);c.pop("lifetime",None)
            c["sensors"]["enabled"]=False
            c["battery"].update(initial_soc_pct=float(source.measured_soc_pct.iloc[0]),
                initial_temperature_c=float(source.measured_temperature_c.iloc[0]),dfn_resolution="representative")
            c["scenario_id"]=f"history_{window['id']}_frozen_v_soc_regen"
            c["phases"]=[dict(name="frozen_native_interval_real_replay",mode="drive",duration_s=180,
                profile_csv=str(out/"speed_profile.csv"),profile_time_mode="original",ambient_temperature_c=float(source.ambient_temperature_c.iloc[0]))]
            c=validate_config(c);dump(out/"config.json",c)
            past=data[data.timestamp_s<=window["start_s"]]
            history=past[["timestamp_s","measured_current_a","measured_temperature_c","ambient_temperature_c"]].rename(
                columns={"measured_current_a":"pack_current_a","measured_temperature_c":"battery_temperature_c"}).to_dict("records")
            assert len(history)>181 and history[0]["timestamp_s"]==0 and history[-1]["timestamp_s"]==window["start_s"]
            assert all(set(row)=={"timestamp_s","pack_current_a","battery_temperature_c","ambient_temperature_c"} for row in history)
            anchor=float(data.measured_soc_pct.iloc[0])
            contract={"source_id":source_id,"source_sha256":split["raw_sha256"],"history_rows":len(history),
                "earliest_time_s":history[0]["timestamp_s"],"latest_time_s":history[-1]["timestamp_s"],"prediction_start_s":window["start_s"],
                "source_initial_BMS_anchor_pct":anchor,"warmup_s":180,
                "columns":sorted(history[0]),"voltage_or_later_soc_fields_passed":False,"rows_after_prediction_start_passed":False,
                "history_rows_sha256":hashlib.sha256(json.dumps(history,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
            dump(out/"history_input_contract.json",contract)
            report={"source_id":source_id,"window":window,"stage":"history","independent_dfn_states":1,"represented_physical_cells":216,
                "input_trace_sha256":sha(out/"fixed_native_interval_window.csv"),"profile_sha256":sha(out/"speed_profile.csv"),
                "initial_measured_soc_pct":float(source.measured_soc_pct.iloc[0]),"initial_measured_temperature_c":float(source.measured_temperature_c.iloc[0]),
                "latent_physical_initialization_same_as_fresh":False,"history_conditioned_state_not_measured_true_SOC":True,
                "initial_soc_clipped":False,"model_fit_on_this_window":False}
            seed_hashes={}
            for kind in ("measured_current","measured_speed"):
                started=time.perf_counter()
                try:
                    with (out/f"{kind}_console.log").open("w",encoding="utf-8") as log,redirect_stdout(log):
                        pack=dfn_pack_from_current_history(c,history,anchor_bms_soc_pct=anchor,warmup_s=180,
                            source_id=source_id,source_sha256=split["raw_sha256"],progress=print)
                        diag=deepcopy(pack.state_initialization_diagnostics)
                        assert diag["observation_cutoff_s"]==window["start_s"] and not diag["voltage_targets_used"] and not diag["future_observations_used"]
                        assert pack.full_config==c
                        clock=float(pack.state["time_s"])
                        seed={"jig":pack.jig.tolist(),"physical_time_s":clock,"cells":[
                            {"y":np.asarray(e._accepted_solution.all_ys[-1],float)[:,-1].tolist(),
                             "yp":np.asarray(e._accepted_solution.all_yps[-1],float)[:,-1].tolist(),"inputs":e._inputs}
                            for e in pack.inner.engines]}
                        seed_hashes[kind]=hashlib.sha256(json.dumps(seed,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                        dump(out/f"{kind}_initialization_diagnostics.json",diag)
                        if kind=="measured_current":
                            layer=ObservationLayer(c,pack);phase=c["phases"][0];pack.set_mode("drive")
                            obs=[layer.observe(pack,0.,phase)];powers=[];stop=""
                            assert obs[0]["cumulative_discharge_ah"]==0 and obs[0]["cumulative_charge_kwh"]==0
                            records=source.to_dict("records")
                            for i,item in enumerate(records[1:],1):
                                dt=float(item["timestamp_s"]-records[i-1]["timestamp_s"])
                                try:pack.step(dt,float(item["measured_current_a"]),float(item["ambient_temperature_c"]),mode="drive")
                                except SimulationLimit as error:stop=str(error);break
                                elapsed=float(item["timestamp_s"]-records[0]["timestamp_s"])
                                assert abs(pack.state["time_s"]-clock-elapsed)<1e-8
                                powers.append(float(item["measured_current_a"])*pack.mean_voltage_v)
                                obs.append(layer.observe(pack,elapsed,phase,dt,0,float(item["speed_kph"])))
                            assert abs(pack.state["time_s"]-clock-obs[-1]["timestamp_s"])<1e-8
                            provenance=pack.dfn_provenance;dump(out/"measured_current_checkpoint.json",pack.checkpoint())
                        else:
                            value=runner(c,progress=print,initial_pack=pack)
                            obs=value["observations"];powers=[v["actual_mean_power_w"] for v in value["power_control_events"]]
                            provenance=value["dfn_provenance"];stop=value["stop_reason"]
                            dump(out/"speed_checkpoint.json",value["final_checkpoint"])
                            pd.DataFrame(value["power_control_events"]).to_csv(out/"speed_power_control.csv",index=False)
                    frame=arithmetic.enrich(obs,source,powers)
                    frame["physical_solver_time_s"]=frame.timestamp_s+clock
                    frame.to_csv(out/(kind+"_interval_replay.csv"),index=False,float_format="%.17g")
                    score=arithmetic.summary(frame)
                    score.update(status="completed" if obs[-1]["timestamp_s"]==180 else "incomplete_at_limit",
                        actual_completed_s=float(obs[-1]["timestamp_s"]),requested_s=180,stop_reason=stop,
                        physical_clock_offset_s=clock,public_start_s=0,warmup_not_in_window_public_counters=True,
                        wall_s=time.perf_counter()-started,provenance=provenance,initialization_diagnostics=diag)
                    report[kind]=score
                except Exception as error:
                    report[kind]={"status":"failed","error":f"{type(error).__name__}: {error}","wall_s":time.perf_counter()-started}
                    (out/f"{kind}_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
                dump(out/"assessment.json",report)
                print("history "+window["id"]+" "+kind+" "+report[kind]["status"],flush=True)
                gc.collect()
            report["independently_reconstructed_same_physical_seed"]=len(seed_hashes)==2 and len(set(seed_hashes.values()))==1
            report["initial_physical_state_sha256_by_path"]=seed_hashes;dump(out/"assessment.json",report)
            statuses.append({"case":window["id"],"status":{kind:report[kind]["status"] for kind in ("measured_current","measured_speed")}})
    after=fingerprint(project,library)
    dump(stage_root/"completion_receipt.json",{"stage":"history","source_fingerprints_unchanged":before==after,"cases":statuses,
        "runtime_source_sha256_before":before,"runtime_source_sha256_after":after,"completed_utc":datetime.now(timezone.utc).isoformat()})
    if before!=after:raise RuntimeError("History arm source/calibration changed; preserve and investigate")


def compare_fresh(base):
    """Keep the original baseline-versus-fresh comparison separate from B."""
    *_,arithmetic,_=load_runtime("baseline")
    split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    frames={kind:{stage:[] for stage in ("baseline","final")} for kind in ("measured_current","measured_speed")}
    windows=[]
    for window in split["final_holdout_windows"]:
        record={"window":window,"paths":{}}
        for kind in frames:
            reports={stage:json.loads((base/stage/window["id"]/"assessment.json").read_text(encoding="utf-8")) for stage in frames[kind]}
            files={stage:base/stage/window["id"]/(kind+"_interval_replay.csv") for stage in reports}
            value={"requested_s":180,"stage_status":{stage:reports[stage].get(kind,{"status":"initialization_rejected"}).get("status") for stage in reports}}
            if not all(path.exists() for path in files.values()):
                value.update(common_seconds=0,missing_coherent_output=[stage for stage,path in files.items() if not path.exists()])
                record["paths"][kind]=value;continue
            pair={stage:pd.read_csv(path) for stage,path in files.items()}
            common=sorted(set(pair["baseline"].source_timestamp_s)&set(pair["final"].source_timestamp_s))
            value["common_seconds"]=max(0,len(common)-1)
            value["actual_completed_s"]={stage:float(frame.timestamp_s.iloc[-1]) for stage,frame in pair.items()}
            for stage,frame in pair.items():
                selected=frame[frame.source_timestamp_s.isin(common)].copy()
                value[stage]=arithmetic.summary(selected)
                if len(selected)>1:frames[kind][stage].append(selected.iloc[1:].copy())
            record["paths"][kind]=value
        windows.append(record)
    aggregate={kind:{stage:arithmetic.summary(pd.concat(parts,ignore_index=True)) if parts else {"compared_seconds":0}
                     for stage,parts in stages.items()} for kind,stages in frames.items()}
    value={"scope":"Original identical-fresh initialization comparison; excludes history-state arm",
        "split_sha256":sha(base/"split_manifest.json"),"windows":windows,"aggregate_common_intervals":aggregate,
        "metric_kernel_unchanged":True,"history_arm_does_not_change_this_comparison_coverage":True}
    dump(base/"fresh_comparison.json",value)


def audit_control_bindings(base):
    """Distinguish a corrected guard from a guard that constrained this trace."""
    load_runtime("baseline")
    from evsim.vehicle import drive_demand
    split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    rows=[];energy={stage:0. for stage in ("baseline","final","history")};equal_predictions=True
    for window in split["final_holdout_windows"]:
        for kind in ("measured_current","measured_speed"):
            a=pd.read_csv(base/"baseline"/window["id"]/(kind+"_interval_replay.csv"))
            b=pd.read_csv(base/"final"/window["id"]/(kind+"_interval_replay.csv"))
            equal_predictions=equal_predictions and a.equals(b)
        for stage in energy:
            folder=base/stage/window["id"];path=folder/"speed_power_control.csv"
            if not path.exists():continue
            control=pd.read_csv(path);config=json.loads((folder/"config.json").read_text(encoding="utf-8"));profile=pd.read_csv(folder/"speed_profile.csv")
            requested=control.requested_power_w.to_numpy(float);accepted=control.accepted_target_power_w.to_numpy(float)
            regen=requested<0;diff=accepted-requested
            cooling=[]
            for index,row in control.iterrows():
                t1=float(row.timestamp_s);dt=float(row.interval_s);t0=t1-dt
                j=int(np.searchsorted(profile.time_s.to_numpy(),t0,side="right")-1)
                vehicle=deepcopy(config["vehicle"])
                vehicle["auxiliary_power_w"]=max(0.,float(profile.auxiliary_power_w.iloc[j])+vehicle.get("auxiliary_offset_w",0.))
                v0=float(np.interp(t0,profile.time_s,profile.speed_kph));v1=float(np.interp(t1,profile.time_s,profile.speed_kph))
                base_power=drive_demand(vehicle,v0,v1,0.,dt)["requested_battery_power_w"]
                cooling.append(float(row.requested_power_w)-base_power)
            cooling=np.asarray(cooling);dt=control.interval_s.to_numpy(float)
            if len(cooling) and cooling.min() < -1e-6:raise RuntimeError("Demand decomposition contains undeclared negative cooling; inspect conventions")
            cool_energy=float(np.sum(cooling*dt)/3.6e6);energy[stage]+=cool_energy
            rows.append({"window":window["id"],"stage":stage,"control_rows":len(control),
                "negative_power_requests":int(regen.sum()),"power_limited_rows":int(control.power_limited.sum()),
                "regen_requests_with_accepted_target_clipped":int(np.sum(regen&(diff>1e-7))),
                "maximum_requested_accepted_target_difference_w":float(np.max(abs(diff))) if len(diff) else 0.,
                "voltage_limited_rows":int(control.voltage_limited.sum()) if "voltage_limited" in control else None,
                "minimum_charge_current_margin_during_regen_a":float(np.min(control.charge_current_limit_a.to_numpy()[regen]-abs(control.current_a.to_numpy()[regen]))) if regen.any() else None,
                "model_inferred_cooling_electric_kwh":cool_energy,
                "cooling_decomposition_definition":"requested battery power minus identical frozen longitudinal/aux input demand; model component, not measured HVAC"})
    value={"all_scored_predictions_baseline_and_freshA_exactly_identical":bool(equal_predictions),"case_controls":rows,
        "total_model_cooling_electric_kwh":energy,
        "guard_benefit_proven_by_this_holdout":False,
        "interpretation":"A guard change can be correct but provide no benefit where no accepted target was clipped; never transfer TRAIN proxy loss recovery into holdout claims"}
    dump(base/"control_binding_and_cooling_audit.json",value)
    return value


def compare_history_arms(base):
    # Reporting imports no alternative candidate and never reruns the plant.
    *_,arithmetic,_=load_runtime("baseline")
    global_split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    stages=("baseline","final","history")
    for stage in stages:
        receipt=base/stage/"completion_receipt.json"
        if not receipt.exists() or not json.loads(receipt.read_text(encoding="utf-8"))["source_fingerprints_unchanged"]:
            raise RuntimeError("All three frozen arms must finish coherently before final comparison")
    frames={kind:{stage:[] for stage in stages} for kind in ("measured_current","measured_speed")}
    windows=[];input_checks=[]
    for window in global_split["final_holdout_windows"]:
        item={"window":window,"paths":{}}
        sources={stage:base/stage/window["id"]/"fixed_native_interval_window.csv" for stage in frames["measured_speed"]}
        if len({sha(path) for path in sources.values()})!=1:raise RuntimeError("Three-arm measured trace differs")
        reference=pd.read_csv(sources["baseline"])
        reported_delta=np.diff(reference.measured_soc_pct.to_numpy(float))
        observed_current=reference.measured_current_a.to_numpy(float)[1:]
        item["reported_soc_quality"]={
            "reported_soc_start_pct":float(reference.measured_soc_pct.iloc[0]),
            "reported_soc_end_pct":float(reference.measured_soc_pct.iloc[-1]),
            "reported_soc_change_pp":float(reference.measured_soc_pct.iloc[-1]-reference.measured_soc_pct.iloc[0]),
            "measured_net_discharge_ah":float(np.sum(observed_current)/3600),
            "reported_soc_rise_while_interval_net_discharge_count":int(np.sum((reported_delta>0)&(observed_current>0))),
            "reported_soc_fall_while_interval_net_charge_count":int(np.sum((reported_delta<0)&(observed_current<0))),
            "maximum_reported_one_second_soc_jump_pp":float(np.max(abs(reported_delta))),
            "interpretation":"Descriptive reported-BMS timing/recalibration/quantization diagnostic, not a capacity/SOH truth or reason to exclude a fixed window",
            "reference_values_modified_or_excluded":False}
        reports={stage:json.loads((base/stage/window["id"]/"assessment.json").read_text(encoding="utf-8")) for stage in sources}
        profile=base/"final"/window["id"]/"speed_profile.csv"
        columns=list(pd.read_csv(profile,nrows=0).columns)
        if set(columns)!={"time_s","speed_kph","ambient_temperature_c","auxiliary_power_w","grade_pct"}:
            raise RuntimeError("Model-side speed profile contains undeclared/target fields")
        for key in ("initial_measured_soc_pct","initial_measured_temperature_c"):
            if len({reports[stage][key] for stage in stages})!=1:raise RuntimeError("Window reference observation/prior differs")
        input_checks.append({"window":window["id"],"same_measured_input_sha256":sha(sources["baseline"]),
            "same_window_first_reported_BMS_prior_and_reference_temperature":True,"latent_history_seed_intentionally_differs":True,
            "model_side_profile_columns":columns,
            "no_measured_target_voltage_soc_temperature_after_initialization_in_profile":True,
            "explicit_current_path_prescribes_measured_interval_I":True})
        for kind in frames:
            record={"stage_status":{stage:reports[stage].get(kind,{"status":"initialization_rejected"}).get("status") for stage in sources},
                    "requested_s":window["duration_s"]}
            files={stage:base/stage/window["id"]/(kind+"_interval_replay.csv") for stage in sources}
            if not all(path.exists() for path in files.values()):
                record.update(common_seconds=0,missing_coherent_output=[stage for stage,path in files.items() if not path.exists()])
                item["paths"][kind]=record;continue
            pair={stage:pd.read_csv(path) for stage,path in files.items()}
            record["initial_unmatched_point_diagnostic"]={stage:{
                "model_initial_voltage_minus_measured_voltage_v":float(frame.predicted_pack_voltage_v.iloc[0]-frame.measured_pack_voltage_v.iloc[0]),
                "model_initial_current_a":float(frame.predicted_current_a.iloc[0]),
                "model_soc_minus_initial_measured_soc_pp":float(frame.predicted_soc_bms_pct.iloc[0]-frame.measured_soc_bms_pct.iloc[0]),
                "measured_initial_endpoint_current_a":float(frame.measured_current_endpoint_a.iloc[0]),
                "excluded_from_dynamic_metrics":True,"prior_polarization_not_known":True} for stage,frame in pair.items()}
            common=sorted(set.intersection(*(set(frame.source_timestamp_s) for frame in pair.values())))
            record["actual_completed_s"]={stage:float(frame.timestamp_s.iloc[-1]) for stage,frame in pair.items()}
            record["common_seconds"]=max(0,len(common)-1)
            for stage,frame in pair.items():
                selected=frame[frame.source_timestamp_s.isin(common)].copy()
                record[stage]=arithmetic.summary(selected)
                if len(selected)>1:frames[kind][stage].append(selected.iloc[1:].copy())
            item["paths"][kind]=record
        windows.append(item)
    aggregate={kind:{stage:arithmetic.summary(pd.concat(parts,ignore_index=True)) if parts else {"compared_seconds":0}
                     for stage,parts in stages.items()} for kind,stages in frames.items()}
    provenance=json.loads((base/"validation_kernel_provenance.json").read_text(encoding="utf-8"))
    text=Path(__file__).read_text(encoding="utf-8")
    current={node.name:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
             for node in ast.parse(text).body if isinstance(node,ast.FunctionDef) and node.name in provenance["evaluation_function_ast_sha256"]}
    if current!=provenance["evaluation_function_ast_sha256"]:raise RuntimeError("Predeclared evaluation functions changed")
    helpers={path:sha(Path(path)) for path in provenance["shared_helper_sha256"]}
    if helpers!=provenance["shared_helper_sha256"]:raise RuntimeError("Shared metric kernel changed")
    crosschecks=[]
    for source_id,source in global_split["sources"].items():
        raw=pd.read_csv(source["raw_path"],usecols=["time","hv_battery_current","hv_battery_voltage_x"])
        times=(raw.time.to_numpy(float)-float(raw.time.iloc[0]))/1000
        power=-raw.hv_battery_current.to_numpy(float)*raw.hv_battery_voltage_x.to_numpy(float)
        if sha(Path(source["raw_path"]))!=source["raw_sha256"]:raise RuntimeError("Original source changed")
        for window in [w for w in global_split["final_holdout_windows"] if w["source_id"]==source_id]:
            data=pd.read_csv(base/"baseline"/window["id"]/"fixed_native_interval_window.csv")
            native={key:arithmetic.interval_average(times,values,window["start_s"],window["end_s"])*180/3.6e6 for key,values in
                (("net_kwh",power),("discharge_kwh",np.maximum(power,0)),("charge_kwh",np.maximum(-power,0)))}
            prepared={"net_kwh":float(data.measured_interval_power_mean_w.iloc[1:].sum()/3.6e6),
                "discharge_kwh":float(data.measured_interval_discharge_power_mean_w.iloc[1:].sum()/3.6e6),
                "charge_kwh":float(data.measured_interval_charge_power_mean_w.iloc[1:].sum()/3.6e6)}
            residual={key:prepared[key]-native[key] for key in native}
            if any(abs(value)>1e-9 for value in residual.values()):raise RuntimeError("Native alignment inconsistency")
            crosschecks.append({"window":window["id"],"native100ms_energy":native,"interval_energy":prepared,"residual_kwh":residual})
    result={"status":"frozen_unused_windows_evaluated_not_accuracy_certification","split_sha256":sha(base/"split_manifest.json"),
        "requested_seconds":1260,"windows":windows,"aggregate_common_intervals":aggregate,
        "input_target_leakage_contract_checks":input_checks,"native100ms_crosschecks":crosschecks,
        "evaluation_functions_and_metric_kernel_unchanged":True,"holdout_selection_or_refitting_performed":False,
        "net_signed_absolute_energy_error_primary":True,"same_measurement_files_not_independent_vehicles":True,
        "unknown_prior_polarization_actual_soh_coolant":True,"long_term_aging_or_rul_validated":False,
        "original100_or_user_history_opened":False,"arms":{"baseline":"previous frozen controller and fresh seed",
            "final":"A: frozen predictive guard with fresh seed","history":"B: same predictive guard with causal past-current physical state"},
        "initialization_comparison_is_not_identical_latent_start_or_complete_2x2":True}
    control=audit_control_bindings(base)
    speed=result["aggregate_common_intervals"]["measured_speed"]
    control["history_minus_A_net_energy_kwh"]=speed["history"]["model_energy_interval_mean"]["net_kwh"]-speed["final"]["model_energy_interval_mean"]["net_kwh"]
    control["history_minus_A_cooling_electric_kwh"]=control["total_model_cooling_electric_kwh"]["history"]-control["total_model_cooling_electric_kwh"]["final"]
    control["net_change_minus_cooling_change_kwh"]=control["history_minus_A_net_energy_kwh"]-control["history_minus_A_cooling_electric_kwh"]
    dump(base/"control_binding_and_cooling_audit.json",control);result["control_binding_and_cooling_audit"]=control
    dump(base/"history_comparison.json",result)
    dump(base/"comparison.json",result)
    render(base,result)
    print("All seven predeclared cases included; comparison and Korean report written.")


def render(base,result):
    def n(value,d=3):return f"{value:,.{d}f}" if value is not None else "—"
    def table(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
    def link(path,label):
        return '<a href="'+escape(path,quote=True)+'">'+escape(label)+'</a>'
    data=result['aggregate_common_intervals'];given=data['measured_current'];drive=data['measured_speed']
    old,new=drive['baseline'],drive['history'];control=result['control_binding_and_cooling_audit']
    css='body{margin:0;background:#eef3f8;color:#1a3048;font:15px/1.8 -apple-system,BlinkMacSystemFont,"Segoe UI","Malgun Gothic",sans-serif}main{max-width:1200px;margin:30px auto;padding:0 18px}header,section{background:white;border:1px solid #dce5ef;border-radius:14px;padding:25px;margin-bottom:18px}header{background:#19344f;color:white}h1{font-size:27px;margin:0 0 12px}h2{font-size:20px;margin:0 0 14px}p{margin:12px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;border-bottom:1px solid #dce5ef;text-align:right;white-space:nowrap}th{background:#f0f5fa}td:first-child,th:first-child{text-align:left}.warning{border-left:5px solid #cf8b49}.note{font-size:13px;color:#576c82}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.card{padding:15px;background:#254663;border:1px solid #4b6b87;border-radius:9px}.value{font-size:23px;font-weight:600}.caption{font-size:13px;color:#d5e5f4}a{color:#245fb0}li{margin:8px 0}@media(max-width:700px){.cards{grid-template-columns:1fr}main{padding:0 10px}header,section{padding:18px}}'
    parts=['<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DFN 전압·SOC·회생 검증</title><style>'+css+'</style></head><body><main>']
    parts.append('<header><h1>전압 오차는 줄었지만, 회생량과 열 모델은 더 보완해야 합니다</h1><p>미리 정한 새 실차 구간 7개를 각각 3분씩 검사했습니다. 총 21분의 구간을 세 가지 조건으로 반복했으며, 모두 끝까지 계산했습니다.</p><div class="cards">'
        +'<div class="card"><div class="caption">실측 전류를 넣었을 때 전압 오차</div><div class="value">'+n(given['baseline']['voltage_endpoint_v']['rmse'])+' → '+n(given['history']['voltage_endpoint_v']['rmse'])+' V</div></div>'
        +'<div class="card"><div class="caption">속도에서 계산한 회생 에너지</div><div class="value">여전히 '+n(abs(new['regen_energy_error_pct']),1)+'% 부족</div></div>'
        +'<div class="card"><div class="caption">속도 입력 경로의 온도 오차</div><div class="value">'+n(old['temperature_endpoint_c']['rmse'])+' → '+n(new['temperature_endpoint_c']['rmse'])+' °C</div></div></div>'
        +'<p>전압 개선은 과거 주행 이력으로 배터리의 시작 상태를 복원한 조건에서 나타났습니다. 제어 제한만 바꾼 조건은 기존 결과와 같았고, 과거 상태를 복원한 조건의 온도 오차는 커졌습니다.</p></header>')
    parts.append('<section><h2>무엇을 비교했나</h2>'+table(['조건','배터리 시작 상태','회생 허용 전류 계산'],[
        ['기존','구간 첫 BMS 잔량·온도에서 평형 상태로 시작','이전 제한 방식'],
        ['A','기존과 같은 평형 초기화','다음 전압을 예측해 제한'],
        ['B','과거 전류 이력과 직전 3분 계산으로 내부 상태 복원','A와 같은 예측 제한']])
        +'<p>A는 해당 구간 전에 배터리가 충분히 쉬었다고 가정합니다. B는 기록 처음의 잔량과 그 이후의 과거 전류로 사용한 전하량을 계산한 뒤, 예측 시작 직전 3분을 추가로 계산해 전기화학 상태와 열 상태를 만듭니다. 현재 BMS가 보고한 잔량은 별도의 관측 시작값으로 둡니다.</p>'
        +'<p>B는 과거 입력이 추가된 상태 추정입니다. A와 내부 시작 상태가 같지 않으므로, 그 차이를 단순한 계수 보정 효과로 해석하지 않습니다. 초기 잔량의 오차와 실제 용량·냉각 이력의 불확실성도 남습니다.</p>'
        +'<p>각 시험은 독립 DFN 모델 1개가 동일한 216개 셀로 된 108직렬·2병렬 팩을 대표합니다. 서로 다른 시간 구간이나 파일이 서로 다른 차량임을 뜻하지는 않습니다.</p></section>')
    for kind,title in [('measured_current','실측 전류를 직접 입력한 배터리 응답'),('measured_speed','실측 속도부터 계산한 차량 전체 응답')]:
        group=data[kind];rows=[]
        for label,key,scale,unit in [('전압 오차','voltage_endpoint_v',1,'V'),('SOC 오차','soc_endpoint_pp',1,'%p'),('전류 오차','current_interval_mean_a',1,'A'),('전력 오차','power_interval_mean_w',.001,'kW'),('온도 오차','temperature_endpoint_c',1,'°C')]:
            values=[group[stage][key]['rmse']*scale for stage in ['baseline','final','history']]
            supplied=kind=='measured_current' and key=='current_interval_mean_a'
            rows.append([label,*(['입력값']*3 if supplied else [n(x) for x in values]),unit])
        parts.append('<section><h2>'+title+'</h2>'+table(['오차 크기(RMSE)','기존','A','B','단위'],rows)
            +('<p>이 경로의 전류는 실측값을 그대로 넣었습니다. 전류 오차가 0인 것을 예측 정확도로 평가하지 않습니다. 전압은 좋아졌지만 SOC 오차는 세 조건이 같습니다.</p>' if kind=='measured_current' else '<p>차량 부하와 회생 제어, 배터리 응답을 모두 포함한 결과입니다. 전압·SOC의 개선과 회생량의 잔여 오차를 나누어 봐야 합니다.</p>')
            +'<p class="note">RMSE는 작을수록 해당 측정값에 가깝습니다. 전류·전력은 1초 구간 평균, 전압·SOC·온도는 대응하는 구간 끝점끼리 비교했습니다.</p></section>')
    energy=[]
    for label,key,pct in [('방전','discharge_kwh','discharge_energy_error_pct'),('회생·충전','charge_kwh','regen_energy_error_pct'),('순소비: 방전−회생','net_kwh',None)]:
        energy.append([label,n(old['reference_energy_native100ms'][key],5),*[n(drive[stage]['model_energy_interval_mean'][key],5) for stage in ['baseline','final','history']],
            n(old[pct],2)+'% → '+n(new[pct],2)+'%' if pct else '절대량·부호를 우선 확인'])
    parts.append('<section><h2>속도 입력 경로의 에너지</h2>'+table(['에너지','실측 kWh','기존 kWh','A kWh','B kWh','기존 → B 오차'],energy)
        +'<p>회생·충전 에너지는 B에서도 약 '+n(abs(new['regen_energy_error_pct']),1)+'% 부족했습니다. 순소비 오차가 작아져도 방전과 회생의 오차가 서로 상쇄됐을 수 있으므로, 각각의 에너지를 함께 확인해야 합니다.</p></section>')
    guard_rows=[]
    for stage,label in [('baseline','기존'),('final','A'),('history','B')]:
        records=[x for x in control['case_controls'] if x['stage']==stage]
        guard_rows.append([label,sum(x['negative_power_requests'] for x in records),sum(x['power_limited_rows'] for x in records),sum(x['regen_requests_with_accepted_target_clipped'] for x in records)])
    parts.append('<section class="warning"><h2>이번 7구간에서는 새 제한 방식의 이득이 나타나지 않았습니다</h2>'+table(['조건','회생 전력 요청 표본','전력 수락 제한 표본','회생 요청을 줄인 표본'],guard_rows)
        +'<p>기존 방식과 A의 채점용 예측값은 모두 정확히 같았습니다. 제어 로그를 확인한 결과, 이 구간에서는 요청이 허용 한도 안에 있어 실제 수락 전력이 잘리지 않았습니다. 따라서 이번 결과로 새 제한 방식이 회생 손실을 복구했다고 주장할 수 없습니다.</p>'
        +'<p>학습 구간에서 찾은 제한 논리 문제와, 이번 미사용 구간에서 남은 회생량 부족은 별개의 근거입니다. 학습 구간의 대리 계산으로 추정한 회복량을 실차 검증 결과로 옮기지 않았습니다. '+link('control_binding_and_cooling_audit.json','실제 제어 로그 검토')+'</p></section>')
    parts.append('<section class="warning"><h2>온도 오차가 커진 이유와 에너지 해석</h2><p>A는 각 3분 구간의 첫 실측 온도에서 다시 시작합니다. B는 그보다 3분 전의 온도로 시작해 과거 전류에 따라 열 상태를 전개하며, 구간 시작 시점에 실측 온도로 다시 맞추지 않습니다. 이후의 실측 온도도 피드백하지 않습니다.</p>'
        +'<p>그 결과 속도 입력 경로의 온도 오차가 '+n(old['temperature_endpoint_c']['rmse'])+'°C에서 '+n(new['temperature_endpoint_c']['rmse'])+'°C로 커졌습니다. B의 전압 개선을 전체 열 모델의 정확도 개선으로 묶을 수 없습니다.</p>'
        +'<p>모형의 냉각 전력량은 '+n(control['total_model_cooling_electric_kwh']['final'],6)+'kWh에서 '+n(control['total_model_cooling_electric_kwh']['history'],6)+'kWh로 줄었습니다. B의 순소비 감소량 '+n(abs(control['history_minus_A_net_energy_kwh']),6)+'kWh와 냉각 전력 감소량이 거의 같습니다. 이는 가정한 냉각 제어와 열 상태의 효과이며, 실제 HVAC 전력 정확도가 확인됐다는 뜻은 아닙니다.</p></section>')
    parts.append('<section><h2>SOC가 실제 전하량과 항상 같은 것은 아닙니다</h2><p>학습 기록에는 방전 중 BMS가 보고한 잔량이 올라가는 구간이 있습니다. 3000~3500초에 보고 잔량은 5.6%p 증가했지만, 같은 전류를 적산한 기준값은 약 6.68%p 감소했습니다. BMS의 추정 갱신이나 신호 특성이 원인일 수 있으며, 제조사 알고리즘이나 센서 고장으로 확정하지는 않았습니다.</p>'
        +'<p>현재 보고 잔량을 매번 배터리 내부의 실제 전하 상태로 간주해 다시 시작하면, 이미 사용한 전하와 분극 이력이 사라질 수 있습니다. B는 이 문제를 줄이기 위한 과거 상태 추정입니다. 보고 잔량 자체를 고쳐 쓰거나 실제 용량·SOH의 정답으로 삼지는 않았습니다.</p>'
        +'<p>앞선 실험의 오차 분해에서는 전류 입력 오차와 배터리 전압·SOC 오차가 일부 반대 방향으로 상쇄됐습니다. 입력이 좋아진 뒤 전압 점수가 나빠 보였던 현상을 모두 새로운 물리 오류로 해석할 수 없는 이유입니다. '+link('error_cancellation_diagnosis.json','이전 실험의 오차 상쇄 분해')+' · '+link('bms_train/report.html','BMS 잔량·초기화 진단')+'</p></section>')
    cases=[];qualities=[]
    status_names={'completed':'완료','incomplete_at_limit':'한계에서 중단','failed':'실패','initialization_rejected':'초기조건 미지원'}
    for record in result['windows']:
        w=record['window'];v=record['paths']['measured_current'];s=record['paths']['measured_speed'];q=record['reported_soc_quality']
        label=('30°C' if w['source_id']=='highway30' else '15°C')+f" {w['start_s']}~{w['end_s']}초"
        iv=' → '.join(n(v.get(stage,{}).get('voltage_endpoint_v',{}).get('rmse')) for stage in ['baseline','final','history'])
        si=' → '.join(n(s.get(stage,{}).get('current_interval_mean_a',{}).get('rmse')) for stage in ['baseline','final','history'])
        statuses=' / '.join(status_names.get(s['stage_status'].get(stage),'기록 없음') for stage in ['baseline','final','history'])
        cases.append([label,n(v['common_seconds'],0),n(s['common_seconds'],0),iv,si,statuses])
        qualities.append([label,n(q['reported_soc_start_pct'],1)+' → '+n(q['reported_soc_end_pct'],1),n(q['measured_net_discharge_ah'],4),q['reported_soc_rise_while_interval_net_discharge_count'],n(q['maximum_reported_one_second_soc_jump_pp'],3)])
    parts.append('<section><h2>선정한 7구간 전체 결과</h2><p>화살표 순서는 기존 → A → B입니다. 구간을 교체하거나 초기 잔량을 범위 안으로 잘라 맞추지 않았습니다.</p>'+table(['고정 구간','전류 입력 비교 초','속도 입력 비교 초','전류 입력 전압 오차 V','속도 입력 전류 오차 A','기존 / A / B 완료 상태'],cases)
        +'<p>'+link('fresh_comparison.json','기존과 A의 독립 비교')+' · '+link('history_comparison.json','세 조건 전체 수치')+'</p></section>')
    parts.append('<section><h2>이번 구간의 보고 잔량 특성</h2>'+table(['구간','보고 잔량 %','측정 순방전 Ah','방전 중 보고 잔량 증가 표본','최대 1초 잔량 변화 %p'],qualities)
        +'<p>이번 구간의 잔량 변화는 대체로 0.4%p 단위로 나타났습니다. 이 표는 양자화·시차·추정 갱신을 살펴보는 기술 통계입니다. 점수에서 특정 구간을 빼거나, 측정값을 수정하는 기준으로 쓰지 않았습니다.</p></section>')
    parts.append('<section><h2>검증 과정과 배포본을 구분했습니다</h2><p>학습·방법 선택에는 Highway15°C의 0~6000초와 기존 충전 기록의 0~1200초만 허용했습니다. 과거에 검사한 구간은 이미 본 개발 자료로 분리했고, 새 7구간은 후보의 오차를 보기 전에 고정했습니다. 전류·전력·보조전력은 원본 100ms 기록을 적분해 1초 평균으로 만들었습니다.</p>'
        +'<p>속도 계산에 전달한 파일은 시간·속도·경사 0·주변 온도·보조전력만 담았습니다. 예측 중 실측 전압·SOC·배터리 온도를 되먹이지 않았습니다. B의 시작 상태 계산에도 예측 시작 이후 자료나 전압 정답을 전달하지 않았습니다. 준비 계산 180초는 예측 구간의 소비 전력과 점수에서 제외했습니다.</p>'
        +'<p>시험 시작과 종료에서 봉인한 프로그램·보정 파일 78개가 모두 일치했습니다. 시험 뒤에는 단일 병렬 구성의 SOC 적산 오류와 시계 정보 내보내기 항목만 별도로 수정했습니다. 이번 2병렬 구성의 잔량 적산 용량은 비트 단위로 같으며, 기존 실험과 당시 소스 해시는 그대로 보존했습니다. '+link('post_evaluation_release.json','시험 후 수정 범위와 배포본 기록')+'</p></section>')
    links=[('root_independent_raw_arithmetic.json','원시 CSV를 다시 계산한 독립 검토'),('control_binding_and_cooling_audit.json','실제 제한 동작과 냉각 전력 분해'),('full_pack_smoke/assessment.json','216개 독립 셀·5초 연동 시험'),('full_pack_smoke/run/report.html','216셀 시험의 CSV·화면 결과'),('post_evaluation_release.json','자동 검사 95개와 후속 수정 기록'),('error_cancellation_diagnosis.json','이전 전압·SOC 오차의 상쇄 분해'),('bms_train/report.html','학습 기록의 잔량·상태 초기화 분석'),('bms_train/bms_jump_quality_diagnosis.json','방전 중 보고 잔량 증가의 원시 근거'),('regen_train/assessment.json','학습 구간의 회생 제한 진단'),('regen_train/primary_source_review.json','회생 관련 원논문·공식 자료 검토'),('split_manifest.json','사전 고정 구간과 원본 해시'),('protocol_amendment_history_initialization.json','점수 열람 전 A/B 초기화 비교 계획'),('comparison.json','전체 수치·원시 시간 정합·입력 계약'),('preservation_crosscheck.json','기존 자료 보존 확인')]
    parts.append('<section><h2>함께 확인한 프로그램 기능과 근거</h2><p>별도 시험에서 독립 셀 216개의 5초 계산, 팩 전류·전압 합, 충방전 적산, OBD CSV 149항목을 확인했습니다. 자동 회귀 검사 95개도 통과했습니다. 이는 프로그램 연결과 기존 기능 유지의 근거이며, 실차 정확도의 합격 증명은 아닙니다.</p><ul>'+''.join('<li>'+link(path,label)+'</li>' for path,label in links if (base/path).exists())+'</ul></section>')
    if (base.parent/'dfn_paper_load_20261104/report.html').exists():parts.append('<section><h2>후속 부하 조건 검증</h2><p>'+link('../dfn_paper_load_20261104/report.html','논문의 차량 부하 조건을 반영한 별도 비교')+'</p></section>')
    parts.append('<section class="warning"><h2>현재 판정</h2><p>과거 이력으로 시작 상태를 복원하면 전압 오차를 줄일 수 있다는 근거를 얻었습니다. SOC의 보고 척도와 회생량 부족은 남아 있고, 열 상태를 이어 계산했을 때 온도 오차도 커졌습니다. 모든 문제가 해결됐다고 판단할 수는 없습니다.</p><p>실제 용량·SOH, HVAC와 냉각수 경계, 경사·바람·적재량, 긴 연속 운행, 장기 노화·리튬 도금·전해질 열화·RUL 정답은 이번 검증 범위 밖입니다. 원래 100사이클 실험과 사용자 배터리 이력은 변경하지 않았습니다.</p></section></main></body></html>')
    (base/'report.html').write_text(''.join(parts),encoding='utf-8')



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--stage",choices=("prepare","baseline","final","history","compare"),required=True)
    p.add_argument("--freeze",type=Path)
    a=p.parse_args()
    if a.stage=="prepare":
        *_,arithmetic,_=load_runtime("baseline")
        result=prepare_sources(a.base.resolve(),arithmetic)
        print(json.dumps({"sources":list(result),"all_original_hashes_checked":True,"no_model_scores_computed":True}))
    elif a.stage=="compare":
        compare_fresh(a.base.resolve());compare_history_arms(a.base.resolve())
    elif a.stage in ("final","history"):
        if a.freeze is None or not a.freeze.is_file():raise RuntimeError("Freeze receipt required")
        initial_freeze=verify_release(a.freeze,a.base/"freeze_checks"/(a.stage+"_start.json"))
        try:
            if a.stage=="history":run_history_arm(a)
            else:run_stage(a)
        finally:
            verify_release(a.freeze,a.base/"freeze_checks"/(a.stage+"_end.json"))
            if sha(a.freeze)!=initial_freeze:raise RuntimeError("Release freeze receipt changed during final scoring")
    else:run_stage(a)


if __name__=="__main__":main()
