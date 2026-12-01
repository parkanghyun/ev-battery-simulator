"""Frozen independent Highway holdouts, native-interval alignment, before/after.

No production code, model coefficient or user history is written. Holdout metrics
must not be used to select a fit. Candidate execution requires an explicit fit
freeze receipt; windows and averaging rules are fixed before baseline scoring.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime,timezone
import gc
import hashlib
from html import escape
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evsim.config import read_config,validate_config
from evsim.battery import SimulationLimit
from evsim.simulator import run_simulation
from validate_dfn_measured_replay import current_replay,paired_rows,metrics


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


FROZEN_ROOT=ROOT/"backups/dfn_before_vehicle_calibration_20261103/ev_battery_simulator"


def source_fingerprint(stage):
    source_root=FROZEN_ROOT if stage=="baseline" else ROOT
    paths=[source_root/"evsim/vehicle.py",source_root/"evsim/simulator.py",source_root/"evsim/operating.py",ROOT/"evsim/dfn_pack.py",
        source_root/"configs/id3_dfn.json",source_root/"calibration/id3_realistic_vehicle.json",source_root/"calibration/id3_realistic_thermal.json",
        source_root/"calibration/id3_bms.json",source_root/"calibration/regen_charge_policy.json",source_root/"calibration/operating_policies.json"]
    if stage=="candidate":paths.extend([ROOT/"calibration/dfn_regen_charge_policy.json",ROOT/"calibration/dfn_vehicle_load.json",
                                         ROOT/"evsim/config.py",ROOT/"evsim/vehicle_calibration.py"])
    library=ROOT.parent/"ev_battery_electrochemical"
    paths.extend(library/name for name in ["echem/engine.py","echem/pack.py","echem/shared_engine.py","echem/e78_parameters.py",
                                         "calibration/source/id3_bms.json"])
    return {str(p):sha(p) for p in paths if p.is_file()}


def frozen_speed_runner():
    """Run the pre-change source in this validation process, never edit it."""
    def module(name,path):
        spec=importlib.util.spec_from_file_location(name,path)
        result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
        return result
    vehicle=module("evsim._frozen_vehicle",FROZEN_ROOT/"evsim/vehicle.py")
    operating=module("evsim._frozen_operating",FROZEN_ROOT/"evsim/operating.py")
    operating.ROOT=FROZEN_ROOT  # old policy JSONs, never the new DFN policy
    simulator=module("evsim._frozen_simulator",FROZEN_ROOT/"evsim/simulator.py")
    simulator.drive_demand=vehicle.drive_demand
    simulator.regen_charge_limit=operating.regen_charge_limit
    simulator.regen_charge_policy=lambda *args,**kwargs:operating.regen_charge_policy()
    import evsim.operating as live_operating
    import evsim.dfn_pack as pack_module
    # Their underlying bodies/coefficients are unchanged, but pin the actual
    # thermal calls too so baseline provenance is explicit and reproducible.
    live_operating.cooling_power=operating.cooling_power
    pack_module.cooling_power=operating.cooling_power
    return simulator.run_simulation


def speed_with_guard_prefix(runner,config):
    try:return runner(config,progress=print)
    except SimulationLimit as error:
        tb=error.__traceback__;scope=None
        while tb is not None:
            values=tb.tb_frame.f_locals
            if {"rows","pack","power_control_events"}<=set(values):scope=values
            tb=tb.tb_next
        if scope is None or not scope["rows"]:raise
        pack=scope["pack"];rows=scope["rows"]
        if abs(pack.state["time_s"]-rows[-1]["timestamp_s"])>1e-9:
            raise RuntimeError("Guard exception advanced a plant without a matching public endpoint; cannot recover as a coherent prefix") from error
        return {"observations":deepcopy(rows),"power_control_events":deepcopy(scope["power_control_events"]),
            "dfn_provenance":pack.dfn_provenance,"final_checkpoint":pack.checkpoint(),
            "status":"stopped_at_limit","stop_reason":str(error),"guard_prefix_recovered_without_physics_change":True}


def interval_average(t,values,start,end):
    inside=(t>start)&(t<end)
    nodes=np.r_[start,t[inside],end]
    samples=np.r_[np.interp(start,t,values),values[inside],np.interp(end,t,values)]
    return float(np.trapezoid(samples,nodes)/(end-start))


def prepare(base):
    split_path=base/"split_manifest.json";split=json.loads(split_path.read_text(encoding="utf-8"))
    raw_path=Path(split["raw_path"])
    if sha(raw_path)!=split["raw_sha256"]:raise RuntimeError("Native source hash mismatch")
    protocol_path=base/"evaluation_protocol.json";ambient=float(split.get("ambient_temperature_c",15))
    protocol={"schema_version":1,"frozen_before_scoring":True,"split_sha256":sha(split_path),
        "supersedes_initial_split_sampling_placeholder_only":True,
        "windows_unchanged":True,"native_current_sign":"negative raw hv_battery_current = positive pack discharge",
        "primary_inputs":"Speed at integer-second boundaries; measured auxiliary power is native100ms trapezoidal mean of the outgoing one-second interval, stored on its START profile row.",
        "primary_reference":"Native100ms V*I and I trapezoidal one-second interval means. Model interval-mean power/current are compared with these means, not with endpoint I.",
        "endpoint_reference":"Voltage, BMS SOC and pack-temperature sensor mean at corresponding interval END; endpoint I is a separate secondary diagnostic.",
        "gross_energy":"Native100ms positive and negative power are integrated separately before aggregation; net=discharge-charge.",
        "initialization":f"Measured initial BMS SOC and temperature; each run begins equilibrium, same module-jig temperature, ambient{ambient:g}C, flat grade; no state feedback after initialization.",
        "coverage":"Never replace a fixed window or clip its starting SOC. Record actual completion and guard failures. Before/after aggregate uses matching common interval timestamps and reports coverage.",
        "comparison_limits":"One representative DFN for108S2P; same-file chronological holdout, unknown grade/wind/SOH/coolant/prior polarization; not independent vehicle or lifetime validation.",
        "holdout_selection_for_fit":False}
    target=base/"native_interval_mean_1s.csv";receipt=base/"interval_data_manifest.json"
    if target.exists() or receipt.exists():
        if not (target.exists() and receipt.exists() and protocol_path.exists()):raise RuntimeError("Incomplete preparation; investigate preserved files")
        existing=json.loads(receipt.read_text(encoding="utf-8"))
        if sha(target)!=existing["interval_csv_sha256"] or json.loads(protocol_path.read_text(encoding="utf-8"))!=protocol:
            raise RuntimeError("Frozen protocol or prepared data mismatch")
        return pd.read_csv(target),existing
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8"))!=protocol:
        raise RuntimeError("Protocol already frozen differently")
    dump(protocol_path,protocol)
    sensors=[f"pack_temp_{i}" for i in range(19)]
    columns=["time","hv_aux_power","hv_battery_current","hv_battery_voltage_x","vehicle_speed","hv_soc",*sensors]
    raw=pd.read_csv(raw_path,usecols=columns)
    t=(raw.time.to_numpy(float)-float(raw.time.iloc[0]))/1000
    if not np.all(np.diff(t)>0):raise RuntimeError("Native timestamps must be strictly increasing")
    current=-raw.hv_battery_current.to_numpy(float);voltage=raw.hv_battery_voltage_x.to_numpy(float)
    power=current*voltage;aux=raw.hv_aux_power.to_numpy(float);speed=raw.vehicle_speed.to_numpy(float)
    temperature=raw[sensors].mean(axis=1).to_numpy(float);soc=raw.hv_soc.to_numpy(float)
    endpoints=np.arange(0,int(np.floor(t[-1]))+1,dtype=float)
    data=pd.DataFrame({"timestamp_s":endpoints,"speed_kph":np.interp(endpoints,t,speed),"ambient_temperature_c":ambient,
        "measured_current_endpoint_a":np.interp(endpoints,t,current),"measured_pack_voltage_v":np.interp(endpoints,t,voltage),
        "measured_soc_pct":np.interp(endpoints,t,soc),"measured_temperature_c":np.interp(endpoints,t,temperature)})
    arrays={name:[float(values[0])] for name,values in {"measured_current_a":current,
        "measured_interval_power_mean_w":power,"measured_interval_discharge_power_mean_w":np.maximum(power,0),
        "measured_interval_charge_power_mean_w":np.maximum(-power,0),"measured_interval_aux_mean_w":aux}.items()}
    for start,end in zip(endpoints[:-1],endpoints[1:]):
        left=max(0,np.searchsorted(t,start)-1);right=min(len(t),np.searchsorted(t,end,side="right")+1)
        tt=t[left:right]
        for name,values in (("measured_current_a",current),("measured_interval_power_mean_w",power),
                ("measured_interval_discharge_power_mean_w",np.maximum(power,0)),
                ("measured_interval_charge_power_mean_w",np.maximum(-power,0)),("measured_interval_aux_mean_w",aux)):
            arrays[name].append(interval_average(tt,values[left:right],start,end))
    for name,values in arrays.items():data[name]=values
    data["auxiliary_power_w"]=np.r_[data.measured_interval_aux_mean_w.to_numpy()[1:],data.measured_interval_aux_mean_w.iloc[-1]]
    if not np.isfinite(data.to_numpy(float)).all():raise RuntimeError("Nonfinite native interval preparation")
    data.to_csv(target,index=False,float_format="%.17g")
    native_net=float(np.trapezoid(power,t)/3.6e6)
    prepared_net=float(data.measured_interval_power_mean_w.iloc[1:].sum()/3.6e6)
    # The CSV ends at the last integer second; any trailing fractional raw part
    # is deliberately excluded from this equality and recorded separately.
    whole_end=float(endpoints[-1]);native_integer=interval_average(t,power,0,whole_end)*whole_end/3.6e6
    if abs(prepared_net-native_integer)>1e-9:raise RuntimeError("Native/interval energy mismatch")
    value={"created_at_utc":datetime.now(timezone.utc).isoformat(),"raw_sha256":split["raw_sha256"],
        "split_sha256":sha(split_path),"protocol_sha256":sha(protocol_path),"interval_csv_sha256":sha(target),
        "rows":len(data),"start_s":float(endpoints[0]),"end_s":whole_end,"native_rows":len(raw),
        "native_dt_min_s":float(np.diff(t).min()),"native_dt_max_s":float(np.diff(t).max()),
        "native_full_net_kwh":native_net,"native_integer_seconds_net_kwh":native_integer,
        "interval_net_kwh":prepared_net,"interval_native_net_difference_kwh":prepared_net-native_integer,
        "original_source_unmodified":sha(raw_path)==split["raw_sha256"]}
    dump(receipt,value)
    return data,value


def safe_percent(predicted,reference):
    return 100*(predicted-reference)/abs(reference) if abs(reference)>1e-12 else None


def summary(frame):
    f=frame.iloc[1:] if float(frame.timestamp_s.iloc[0])==0 else frame
    if len(f)==0:return {"status":"no_dynamic_intervals","compared_intervals":0}
    dt=f.interval_s.to_numpy(float)
    ref={"net_kwh":float(np.sum(f.measured_interval_power_mean_w*dt)/3.6e6),
         "discharge_kwh":float(np.sum(f.measured_interval_discharge_power_mean_w*dt)/3.6e6),
         "charge_kwh":float(np.sum(f.measured_interval_charge_power_mean_w*dt)/3.6e6)}
    p=f.model_mean_power_w.to_numpy(float)
    model={"net_kwh":float(np.sum(p*dt)/3.6e6),"discharge_kwh":float(np.sum(np.maximum(p,0)*dt)/3.6e6),
           "charge_kwh":float(np.sum(np.maximum(-p,0)*dt)/3.6e6)}
    return {"compared_intervals":len(f),"compared_seconds":float(dt.sum()),
        "voltage_endpoint_v":metrics(f.predicted_pack_voltage_v,f.measured_pack_voltage_v),
        "current_interval_mean_a":metrics(f.predicted_current_a,f.measured_current_a),
        "current_endpoint_a_secondary":metrics(f.predicted_current_a,f.measured_current_endpoint_a),
        "power_interval_mean_w":metrics(p,f.measured_interval_power_mean_w),
        "soc_endpoint_pp":metrics(f.predicted_soc_bms_pct,f.measured_soc_bms_pct),
        "temperature_endpoint_c":metrics(f.predicted_temperature_mean_c,f.measured_temperature_mean_c),
        "reference_energy_native100ms":ref,"model_energy_interval_mean":model,
        "energy_errors_kwh":{key:model[key]-ref[key] for key in ref},
        "discharge_energy_error_pct":safe_percent(model["discharge_kwh"],ref["discharge_kwh"]),
        "regen_energy_error_pct":safe_percent(model["charge_kwh"],ref["charge_kwh"]),
        "net_energy_sign_mismatch":model["net_kwh"]*ref["net_kwh"]<0,
        "net_relative_error_not_primary":True}


def enrich(observations,source,powers):
    rows=pd.DataFrame(paired_rows(observations,source.iloc[:len(observations)]))
    subset=source.iloc[:len(rows)]
    for key in ("measured_current_endpoint_a","measured_interval_power_mean_w",
                "measured_interval_discharge_power_mean_w","measured_interval_charge_power_mean_w"):
        rows[key]=subset[key].to_numpy()
    rows["model_mean_power_w"]=np.r_[0.,np.asarray(powers,float)]
    rows["interval_s"]=np.r_[0.,np.diff(subset.timestamp_s.to_numpy())]
    return rows


def run_stage(base,stage,config_path,freeze):
    data,prepared=prepare(base)
    split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    if stage=="candidate" and (freeze is None or not freeze.is_file()):raise RuntimeError("A candidate freeze receipt is required before holdout scoring")
    stage_root=base/stage
    if stage_root.exists():raise RuntimeError("Stage already exists; preserve it, do not silently rerun or select a result")
    stage_root.mkdir()
    before=source_fingerprint(stage)
    if stage=="baseline":config_path=FROZEN_ROOT/"configs/id3_dfn.json"
    speed_runner=frozen_speed_runner() if stage=="baseline" else run_simulation
    config=read_config(config_path)
    if stage=="candidate":
        frozen=json.loads(freeze.read_text(encoding="utf-8"))
        if frozen.get("source_fit_limit_s")!=6000 or "vehicle_overrides" not in frozen:
            raise RuntimeError("Expected a training-only frozen vehicle candidate")
        for key,value in frozen["vehicle_overrides"].items():
            actual=config["vehicle"].get(key)
            if isinstance(value,dict):
                if not isinstance(actual,dict) or any(actual.get(k)!=v for k,v in value.items()):
                    raise RuntimeError("Released production config differs from the frozen candidate")
            elif actual!=value:raise RuntimeError("Released production config differs from the frozen candidate")
    dump(stage_root/"base_config.json",config)
    dump(stage_root/"execution_receipt.json",{"stage":stage,"started_at_utc":datetime.now(timezone.utc).isoformat(),
        "source_sha256":before,"split_sha256":sha(base/"split_manifest.json"),"protocol_sha256":sha(base/"evaluation_protocol.json"),
        "interval_csv_sha256":prepared["interval_csv_sha256"],"candidate_freeze":str(freeze) if freeze else None,
        "candidate_freeze_sha256":sha(freeze) if freeze else None,"user_history_opened":False})
    receipts=[]
    for window in split["final_holdout_windows"]:
        name=window["id"];output=stage_root/name;output.mkdir()
        source=data[(data.timestamp_s>=window["start_s"])&(data.timestamp_s<=window["end_s"])].reset_index(drop=True)
        assert len(source)==window["expected_1s_rows"] and np.allclose(np.diff(source.timestamp_s),1)
        source.to_csv(output/"fixed_native_interval_window.csv",index=False,float_format="%.17g")
        profile=source[["timestamp_s","speed_kph","ambient_temperature_c","auxiliary_power_w"]].copy()
        profile.timestamp_s-=profile.timestamp_s.iloc[0];profile=profile.rename(columns={"timestamp_s":"time_s"})
        profile["grade_pct"]=0.;profile.to_csv(output/"speed_profile.csv",index=False,float_format="%.17g")
        c=deepcopy(config);c.pop("cycling",None);c.pop("cycle_context",None);c.pop("lifetime",None)
        c["sensors"]["enabled"]=False
        c["battery"].update(initial_soc_pct=float(source.measured_soc_pct.iloc[0]),
            initial_temperature_c=float(source.measured_temperature_c.iloc[0]),dfn_resolution="representative")
        c["scenario_id"]=f"frozen_{stage}_{name}"
        c["phases"]=[dict(name="native_interval_aligned_real_replay",mode="drive",duration_s=window["duration_s"],
            profile_csv=str(output/"speed_profile.csv"),profile_time_mode="original",ambient_temperature_c=float(source.ambient_temperature_c.iloc[0]))]
        c=validate_config(c);dump(output/"config.json",c)
        report={"window":window,"stage":stage,"sampling":"native100ms interval means; endpoint I secondary",
            "initial_measured_soc_pct":float(source.measured_soc_pct.iloc[0]),
            "initial_temperature_c":float(source.measured_temperature_c.iloc[0]),"independent_dfn_states":1,
            "represented_cells":216,"aging_enabled":False,"prior_polarization_known":False,"coefficient_fit_on_this_window":False}
        for kind in ("measured_current","measured_speed"):
            started=time.perf_counter()
            try:
                with (output/f"{kind}_console.log").open("w",encoding="utf-8") as log,redirect_stdout(log):
                    if kind=="measured_current":observations,powers,provenance=current_replay(c,source,output)
                    else:
                        result=speed_with_guard_prefix(speed_runner,c)
                        observations=result["observations"];powers=[v["actual_mean_power_w"] for v in result["power_control_events"]]
                        provenance=result["dfn_provenance"]
                        dump(output/"speed_checkpoint.json",result["final_checkpoint"])
                        pd.DataFrame(result["power_control_events"]).to_csv(output/"speed_power_control.csv",index=False)
                frame=enrich(observations,source,powers);frame.to_csv(output/(kind+"_interval_replay.csv"),index=False,float_format="%.17g")
                value=summary(frame)
                value.update(status="completed" if float(observations[-1]["timestamp_s"])==window["duration_s"] else "incomplete",
                    actual_completed_s=float(observations[-1]["timestamp_s"]),requested_s=window["duration_s"],
                    stop_reason=result["stop_reason"] if kind=="measured_speed" else "",wall_s=time.perf_counter()-started,
                    provenance=provenance)
                report[kind]=value
            except Exception as error:
                report[kind]={"status":"failed","error":f"{type(error).__name__}: {error}","wall_s":time.perf_counter()-started}
                (output/f"{kind}_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
            dump(output/"assessment.json",report)
            print(stage+" "+name+" "+kind+" "+report[kind]["status"],flush=True)
            gc.collect()
        receipts.append({"window":name,"statuses":{k:report[k]["status"] for k in ("measured_current","measured_speed")}})
    after=source_fingerprint(stage)
    dump(stage_root/"completion_receipt.json",{"stage":stage,"windows":receipts,"source_fingerprints_unchanged":before==after,
        "source_sha256_before":before,"source_sha256_after":after,"completed_at_utc":datetime.now(timezone.utc).isoformat()})
    if after!=before:raise RuntimeError("Production sources/coefficients changed during stage; preserved stage cannot be silently accepted")


def recover_baseline_prefix(base):
    """Recover output lost by a guard exception, preserving the first receipt.

    This deterministic repeat uses the unchanged frozen source/config/input. It
    changes neither a window nor coefficients and is not an alternative fit.
    """
    before=source_fingerprint("baseline");runner=frozen_speed_runner();changed=[]
    for output in (base/"baseline").iterdir():
        path=output/"assessment.json"
        if not output.is_dir() or not path.exists():continue
        report=json.loads(path.read_text(encoding="utf-8"));value=report.get("measured_speed",{})
        if value.get("status")!="failed" or "Low SOC/voltage guard" not in value.get("error",""):continue
        if (output/"measured_speed_interval_replay.csv").exists():raise RuntimeError("Unexpected existing speed prefix; preserve and inspect")
        dump(output/"original_guard_exception_receipt.json",report)
        source=pd.read_csv(output/"fixed_native_interval_window.csv");config=read_config(output/"config.json")
        started=time.perf_counter()
        with (output/"guard_prefix_recovery_console.log").open("w",encoding="utf-8") as log,redirect_stdout(log):
            result=speed_with_guard_prefix(runner,config)
        observations=result["observations"];powers=[e["actual_mean_power_w"] for e in result["power_control_events"]]
        frame=enrich(observations,source,powers);frame.to_csv(output/"measured_speed_interval_replay.csv",index=False,float_format="%.17g")
        dump(output/"speed_checkpoint.json",result["final_checkpoint"])
        pd.DataFrame(result["power_control_events"]).to_csv(output/"speed_power_control.csv",index=False)
        value=summary(frame);value.update(status="incomplete_at_guard",actual_completed_s=observations[-1]["timestamp_s"],
            requested_s=report["window"]["duration_s"],stop_reason=result["stop_reason"],wall_s=time.perf_counter()-started,
            provenance=result["dfn_provenance"],deterministic_repeat_only_to_preserve_previously_lost_guard_prefix=True)
        report["measured_speed"]=value;dump(path,report);changed.append(output.name)
    after=source_fingerprint("baseline")
    dump(base/"baseline/guard_prefix_recovery_receipt.json",{"cases":changed,"source_unchanged":before==after,
        "windows_configs_and_coefficients_unchanged":True,"purpose":"Preserve actual coherent accepted rows lost by an exception, not select a more favorable run"})
    if before!=after:raise RuntimeError("Frozen baseline source changed during prefix recovery")
    print("Guard prefix recovery complete; original exception receipt retained.")


def compare(base):
    split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    frames={kind:{stage:[] for stage in ("baseline","candidate")} for kind in ("measured_current","measured_speed")}
    results=[]
    for window in split["final_holdout_windows"]:
        item={"window":window,"kinds":{}}
        case_reports={stage:json.loads((base/stage/window["id"]/"assessment.json").read_text(encoding="utf-8"))
                      for stage in ("baseline","candidate")}
        fixed_files=[base/stage/window["id"]/"fixed_native_interval_window.csv" for stage in ("baseline","candidate")]
        if sha(fixed_files[0])!=sha(fixed_files[1]):raise RuntimeError("Before/after measured inputs differ")
        configs={stage:read_config(base/stage/window["id"]/"config.json") for stage in ("baseline","candidate")}
        if configs["baseline"]["battery"]!=configs["candidate"]["battery"]:raise RuntimeError("Before/after initial/physical battery configuration differs")
        item["same_initial_battery_and_measured_input"]=True
        for kind in frames:
            pair={stage:pd.read_csv(base/stage/window["id"]/(kind+"_interval_replay.csv")) for stage in ("baseline","candidate")}
            common=sorted(set(pair["baseline"].source_timestamp_s)&set(pair["candidate"].source_timestamp_s))
            item["kinds"][kind]={"common_completed_intervals":max(0,len(common)-1),"requested_intervals":window["duration_s"],
                "stage_status":{stage:case_reports[stage][kind]["status"] for stage in pair},
                "actual_completed_seconds":{stage:float(frame.timestamp_s.iloc[-1]) for stage,frame in pair.items()}}
            for stage,frame in pair.items():
                common_frame=frame[frame.source_timestamp_s.isin(common)].copy()
                item["kinds"][kind][stage]=summary(common_frame)
                frames[kind][stage].append(common_frame.iloc[1:].copy())
            if kind=="measured_current":
                columns=["predicted_pack_voltage_v","predicted_soc_bms_pct","predicted_temperature_mean_c"]
                item["forced_current_battery_output_max_before_after_difference"]={key:float(np.max(abs(pair["baseline"][key].to_numpy()-pair["candidate"][key].to_numpy()))) for key in columns}
        results.append(item)
    aggregate={kind:{stage:summary(pd.concat(parts,ignore_index=True)) for stage,parts in stages.items()} for kind,stages in frames.items()}
    result={"status":"evaluated_frozen_holdouts_not_accuracy_certification","split_sha256":sha(base/"split_manifest.json"),
        "evaluation_protocol_sha256":sha(base/"evaluation_protocol.json"),"windows":results,"aggregate_common_intervals":aggregate,
        "no_holdout_fit_selection":True,"same_file_chronological_windows_not_independent_vehicles":True,
        "net_energy_absolute_signed_error_is_primary":True,"user_history_opened":False,
        "execution_receipt_sha256":{stage:sha(base/stage/"execution_receipt.json") for stage in ("baseline","candidate")}}
    raw=pd.read_csv(split["raw_path"],usecols=["time","hv_battery_current","hv_battery_voltage_x","vehicle_speed"])
    native_time=(raw.time.to_numpy(float)-float(raw.time.iloc[0]))/1000
    native_power=-raw.hv_battery_current.to_numpy(float)*raw.hv_battery_voltage_x.to_numpy(float)
    checks=[]
    for w in split["final_holdout_windows"]:
        frame=pd.read_csv(base/"baseline"/w["id"]/"fixed_native_interval_window.csv")
        native={key:interval_average(native_time,values,w["start_s"],w["end_s"])*w["duration_s"]/3.6e6
                for key,values in (("net_kwh",native_power),("discharge_kwh",np.maximum(native_power,0)),("charge_kwh",np.maximum(-native_power,0)))}
        prepared={"net_kwh":float(frame.measured_interval_power_mean_w.iloc[1:].sum()/3.6e6),
                  "discharge_kwh":float(frame.measured_interval_discharge_power_mean_w.iloc[1:].sum()/3.6e6),
                  "charge_kwh":float(frame.measured_interval_charge_power_mean_w.iloc[1:].sum()/3.6e6)}
        residual={key:prepared[key]-native[key] for key in native}
        if any(abs(value)>1e-9 for value in residual.values()):raise RuntimeError("Native window integration disagrees with prepared means")
        checks.append({"window":w["id"],"native100ms_energy":native,"interval_mean_energy":prepared,"residual_kwh":residual})
    crosscheck={"source_sha256":split["raw_sha256"],"all_windows_native_alignment_checked":True,"windows":checks}
    dump(base/"native_window_crosscheck.json",crosscheck);result["native_window_crosscheck"]=crosscheck
    integration=base/"driving_equivalence_after_non_drive_isolation.json"
    if not integration.exists():integration=base.parent/"driving_equivalence_after_non_drive_isolation.json"
    if integration.exists():
        proof=json.loads(integration.read_text(encoding="utf-8"))
        result["post_validation_non_drive_isolation"]={"path":str(integration),"sha256":sha(integration),
            "maximum_driving_power_change_w":proof["maximum_driving_power_change_w"],
            "planned_intervals_checked":sum(row["planned_intervals_checked"] for row in proof["driving_comparisons"]),
            "original_after_raw_outputs_preserved":proof["original_after_raw_outputs_preserved"]}
    dump(base/"comparison.json",result)
    render_comparison(base,result)
    print("Frozen before/after comparison saved; inspect completion coverage and signed/gross energy errors.",flush=True)


def render_comparison(base,result):
    """Present every fixed case, including incomplete coverage and worse errors."""
    def n(value,d=3):return f"{value:,.{d}f}" if value is not None else "—"
    def tab(headers,rows):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
    split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    independent_file=split.get("source_used_for_training") is False
    title="별도 30°C 실차 파일 검증" if independent_file else "새 고정 실차 구간 · 차량 부하 보정 검증"
    speed=result["aggregate_common_intervals"]["measured_speed"]
    before,after=speed["baseline"],speed["candidate"]
    current=result["aggregate_common_intervals"]["measured_current"]["candidate"]
    requested=sum(w["window"]["duration_s"] for w in result["windows"])
    training_text=("보정에는 Highway15°C 파일의0~6000초만 사용했습니다. 이 별도 Highway30°C 파일은 어느 구간도 학습에 사용하지 않았습니다."
                   if independent_file else "원본 Highway15°C 파일의0~6000초만 새 차량 부하 보정에 사용했습니다.")
    coverage_note=("낮은SOC/전압 가드가 작동한 구간은 구간·초기SOC·가드를 바꾸지 않고 미완료로 보존했습니다. before41초·after69초에서 각각 중단됐고, 두 결과가 모두 있는 앞41초만 비교합니다."
                   if before["compared_seconds"]<requested else "이 보고서의 고정 구간은 before/after 모두 전체 요청 시간을 완료했습니다.")
    rows=[]
    for w in result["windows"]:
        s=w["kinds"]["measured_speed"];a,b=s["baseline"],s["candidate"]
        rows.append([escape(w["window"]["id"]),n(s["requested_intervals"],0),
            n(s["actual_completed_seconds"]["baseline"],0)+" / "+n(s["actual_completed_seconds"]["candidate"],0),
            n(s["common_completed_intervals"],0),n(a["current_interval_mean_a"]["rmse"])+" → "+n(b["current_interval_mean_a"]["rmse"]),
            n(a["power_interval_mean_w"]["rmse"]/1000)+" → "+n(b["power_interval_mean_w"]["rmse"]/1000),
            n(a["energy_errors_kwh"]["net_kwh"],5)+" → "+n(b["energy_errors_kwh"]["net_kwh"],5)])
    aggregate_rows=[]
    for label,key,scale,unit in [("전류 · 1초 평균","current_interval_mean_a",1,"A"),("전력 · 1초 평균","power_interval_mean_w",.001,"kW"),
        ("전압 · 구간 끝점","voltage_endpoint_v",1,"V"),("SOC · 구간 끝점","soc_endpoint_pp",1,"%p"),
        ("센서 평균 온도 · 구간 끝점","temperature_endpoint_c",1,"°C")]:
        a,b=before[key]["rmse"]*scale,after[key]["rmse"]*scale
        aggregate_rows.append([label,n(a),n(b),unit,"오차 감소" if b<a else "동일" if b==a else "오차 증가"])
    energy_rows=[]
    for label,key,pct in [("방전","discharge_kwh","discharge_energy_error_pct"),("회생·충전","charge_kwh","regen_energy_error_pct"),("순소비 = 방전−회생","net_kwh",None)]:
        energy_rows.append([label,n(before["reference_energy_native100ms"][key],5),n(before["model_energy_interval_mean"][key],5),
            n(after["model_energy_interval_mean"][key],5),n(before["energy_errors_kwh"][key],5)+" → "+n(after["energy_errors_kwh"][key],5),
            (n(before[pct],2)+"% → "+n(after[pct],2)+"%") if pct else "절대 kWh·부호 우선"])
    html=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>body{{margin:0;background:#edf2f8;color:#182b40;font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Malgun Gothic",sans-serif}}main{{max-width:1200px;margin:30px auto;padding:0 18px}}section,header{{background:white;padding:25px;margin-bottom:18px;border-radius:14px;border:1px solid #dbe3ef}}header{{background:#152c48;color:#f1f6ff}}h1{{font-size:27px;margin:0 0 12px}}h2{{font-size:20px;margin-top:0}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #dde5f0;padding:10px;text-align:right;white-space:nowrap}}th{{background:#f0f5fb}}td:first-child,th:first-child{{text-align:left}}.note{{color:#53677f;font-size:13px}}.warning{{border-left:5px solid #d38b48}}a{{color:#285fb0;overflow-wrap:anywhere}}img{{width:100%;height:auto}}</style></head><body><main>
<header><h1>{escape(title)}</h1><p>새 보정의 개선과 남은 오차를 분리해 확인했습니다. 임의의 정확도 합격 기준이나 수명 검증으로 해석하지 않습니다.</p></header>
<section><h2>구간과 평가 방법을 먼저 고정</h2><p>{training_text} 이전에 봤던6400~6520초·7800~7920초는 이번 최종 검증에 재사용하지 않았습니다. 이 보고서의 구간은 모델 오차를 보기 전에 고정했습니다.</p>
<p>원본100ms 기록에서 전류·전력·보조전력을 1초 구간으로 적분 평균했습니다. 속도는 구간 경계값, SOC·온도·전압은 해당 끝점 측정값과 비교했습니다. 이전의 1초 첫 표본을 구간 평균 예측과 섞어 비교하던 기준과 다릅니다.</p>
<p><strong>독립 DFN 1개가108S2P·216개 동일 셀을 대표합니다.</strong> 매 구간의 초기SOC·온도만 실측값으로 설정했고 이전 분극·실제SOH·냉각수 이력은 모릅니다. 각 구간을 별도로 초기화하므로 긴 연속 운행 검증이 아닙니다.</p>
<p>주행 경로는 요청{n(requested,0)}초 중 before/after 공통{n(before['compared_seconds'],0)}초를 비교했습니다. 잘린 구간을180초 완료로 세지 않았습니다.</p></section>
<section><h2>모든 고정 구간 · 같은 시각끼리 비교</h2>{tab(['고정 구간','요청 s','완료 before / after s','공통 s','전류 RMSE A','전력 RMSE kW','순소비 오차 kWh'],rows)}
<p class="note">{coverage_note}</p></section>
<section><h2>공통 구간 전체의 오차</h2>{tab(['RMSE 지표','보정 전','보정 후','단위','판정'],aggregate_rows)}
<p>전류·전력 오차가 줄어도 전압·SOC 오차까지 줄었다는 뜻은 아닙니다. 악화한 지표도 그대로 보고합니다. 작은 온도 오차는 실측 초기 온도에서 시작한 짧은 구간의 결과입니다.</p></section>
<section><h2>방전·회생·순소비를 나누어 확인</h2>{tab(['에너지','실측 kWh','보정 전 kWh','보정 후 kWh','모델−실측 kWh','상대 오차'],energy_rows)}
<p>순소비 오차가 작아도 방전과 회생의 오차가 서로 상쇄됐을 수 있습니다. 회생량의 남은 오차와 각 구간의 부호를 함께 봐야 합니다. 순소비 오차율 하나를 다시 보정 계수로 곱하지 않았습니다.</p></section>
<section><h2>배터리 물리 모델을 바꾸었는지 확인</h2><p>측정된 구간 평균 전류를 직접 입력한 별도 경로는{n(current['compared_seconds'],0)}초를 비교했습니다. 이 경로의 전류는 입력값이므로 독립 전류 예측 정확도가 아닙니다.</p>
<p>전압RMSE {n(current['voltage_endpoint_v']['rmse'])}V, SOC RMSE {n(current['soc_endpoint_pp']['rmse'])}%p, 온도RMSE {n(current['temperature_endpoint_c']['rmse'])}°C입니다. before/after의 강제 전류 입력 배터리 출력 차이는 비교JSON에 별도로 기록했습니다. 차량 부하 보정을 DFN 전극·노화 정확도의 개선으로 주장하지 않습니다.</p></section>'''
    if independent_file:
        html+='<section class="warning"><h2>별도 파일의 개선을 해석할 때</h2><p>30°C 기록의600~780초는 다운로드 전에 고정했습니다. 초기 실측SOC91.2%에서 이전85% SOC 가드는 회생을0으로 막았습니다. 새 결과의 개선에는 이 보수 정책 수정이 포함됩니다. 차량 부하 계수만으로 다른 온도·차량까지 일반화됐다는 증거는 아닙니다.</p></section>'
    html+='<section class="warning"><h2>남은 한계</h2><p>주행 부하·일부 제어의 개선이며 모든 오류가 해결된 것은 아닙니다. 회생량 오차, 절대 전압·SOC 오차, 노면 경사·바람·적재량, 실제HVAC·배터리 히터·냉각수 이력은 남아 있습니다. 같은 파일의 후반 구간은 별도 차량 검증이 아니며, 추가30°C 파일도 다른 차량이라는 증거는 없습니다.</p><p>이번 검증은 장기 노화·리튬 도금·전해질 열화·실제RUL 정답을 검증하지 않았습니다. 원래100사이클 실험과 사용자 배터리 이력은 변경하지 않았습니다.</p></section>'
    if (base/"cross_file_30C/comparison.json").exists():html+='<section><h2>새 독립 측정 파일</h2><p><a href="cross_file_30C/report.html">별도 Highway30°C · 사전 고정600~780초 검증 결과</a></p></section>'
    integration=result.get("post_validation_non_drive_isolation")
    if integration:
        path=Path(integration["path"])
        relative=path.relative_to(base).as_posix() if path.is_relative_to(base) else "../"+path.name
        html+='<section><h2>검증 후 비주행 부하 분리</h2><p>보정된 주행용 부하가 외부 충전·정차의 기존 부하까지 바꾸지 않도록 분리했습니다. 주행 계수는 다시 맞추지 않았고, 원래 after 입력·출력·소스 스냅샷도 보존했습니다.</p>'
        html+=f'<p>6개 검증 설정의 예정{n(integration["planned_intervals_checked"],0)}구간에서 주행 수요 필드가 같으며 전력 차이는{n(integration["maximum_driving_power_change_w"],0)}W였습니다. 이 증명은 주행 입력 동등성 검사이며 별도의 새 실차 오차 검증이 아닙니다. <a href="{escape(relative,quote=True)}">수정 범위와 최종 소스 SHA</a></p></section>'
    html+='<section><h2>재현 근거</h2><p><a href="split_manifest.json">구간 선정·원본SHA</a> · <a href="evaluation_protocol.json">사전 고정 평가 기준</a> · <a href="interval_data_manifest.json">전체 원본100ms 적산 일치</a> · <a href="native_window_crosscheck.json">구간별 원본100ms 독립 적산</a> · <a href="comparison.json">전체 비교 수치와 미완료coverage</a></p><p><a href="'+escape(split["source"]["url"],quote=True)+'">원본 실차 기록</a> · <a href="https://mediatum.ub.tum.de/1656314">TUM 공개 데이터셋</a></p></section></main></body></html>'
    (base/"report.html").write_text(html,encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=ROOT/"outputs/dfn_vehicle_recalibration_20261103")
    p.add_argument("--stage",choices=("prepare","baseline","candidate","compare","recover-baseline-prefix"),required=True)
    p.add_argument("--config",type=Path,default=ROOT/"configs/id3_dfn.json")
    p.add_argument("--candidate-freeze",type=Path)
    a=p.parse_args();base=a.base.resolve()
    if a.stage=="prepare":
        _,receipt=prepare(base);print(json.dumps({"prepared_rows":receipt["rows"],"raw_hash_verified":receipt["original_source_unmodified"]}))
    elif a.stage=="compare":compare(base)
    elif a.stage=="recover-baseline-prefix":recover_baseline_prefix(base)
    else:run_stage(base,a.stage,a.config.resolve(),a.candidate_freeze.resolve() if a.candidate_freeze else None)


if __name__=="__main__":main()
