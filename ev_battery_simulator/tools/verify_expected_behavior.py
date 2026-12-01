"""Frozen-model counterfactual audit. No coefficients or production code are edited."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import time
import numpy as np
from evsim.config import ROOT,validate_config
from evsim.web_config import from_web
from evsim.simulator import run_simulation
from evsim.export import write_csv,write_json
from evsim.route import RouteProfile
from evsim.id3 import cell_data


AUDIT=ROOT/"outputs/directional_validation_20261028"


def payload(mode="general",speed=60,a=0,b=0,temperature=25,seed=42):
    return dict(interface_version=3,driving_mode=mode,distance_km=10,
        speed_kph=speed,park_time=0,park_unit="minutes",temperature_c=temperature,
        hard_acceleration_count=a,hard_braking_count=b,seed=seed)


def source_hashes():
    paths=list((ROOT/"evsim").glob("*.py"))+[ROOT/"configs/id3_calibrated.json"]
    paths += [ROOT/"calibration"/(n+".json") for n in
        ("id3_cell","id3_bms","id3_long_rc","id3_cell_variation",
         "id3_realistic_thermal","id3_realistic_vehicle","operating_policies",
         "drive_catalog","driving_dynamics")]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def cell_r0(temperature,soc,pack_current,params):
    """Reconstruct the installed core's exact R0 lookup, including cell factors."""
    data=cell_data()
    z=np.clip(soc/100,.1,.9)
    t=np.clip(temperature,0,40)/20
    maps=[]
    for direction in ("charge","discharge"):
        planes=[]
        for tc in (0,20,40):
            rows=sorted((r for r in data["rc_maps"] if
                r["temperature_c"]==tc and r["direction"]==direction),key=lambda r:r["soc"])
            planes.append(np.interp(z,[r["soc"] for r in rows],[r["r0_ohm"] for r in rows]))
        maps.append(np.where(t<1,planes[0]*(1-t)+planes[1]*t,
                             planes[1]*(2-t)+planes[2]*(t-1)))
    w=(1+np.tanh(pack_current[:,None]/2))/2
    return (maps[0]*(1-w)+maps[1]*w)*np.array([p["r0_factor"] for p in params])[None,:]


def metrics(result,case_id,suite,extra):
    rows=result["observations"]
    t=np.array([r["timestamp_s"] for r in rows])
    dt=np.diff(t)
    data=np.asarray(result["cell_samples"],float)
    v,i,tc,z=[data[:,:,k] for k in range(4)]
    params=result["cell_parameters"]
    q=np.array([p["capacity_ah"] for p in params])
    ip=np.array([r["pack_current_a"] for r in rows])
    r0=cell_r0(tc,z,ip,params)
    cell_i2t=np.sum(i[1:]**2*dt[:,None],axis=0)
    thermal=result["thermal_events"]
    events=result["drive_events"]
    nparallel=result["config"]["battery"]["parallel_cells"]
    distances=np.array([r["odometer_km"] for r in rows])
    distance=float(distances[-1]-distances[0])
    duration=float(t[-1]-t[0])
    ocv=np.interp(z/100,cell_data()["soc_nodes"],cell_data()["ocv_v"])
    # At zero imposed current and zero polarisation: parallel conductance-weighted OCV.
    shape=(len(t),result["config"]["battery"]["series_groups"],nparallel)
    gocv=np.sum((ocv/r0).reshape(shape),axis=2)/np.sum((1/r0).reshape(shape),axis=2)
    open_voltage=gocv.sum(axis=1)
    voltage=np.array([r["pack_voltage_v"] for r in rows])
    discharge=ip>1
    actual_counts={k:len({e["hard_event_id"] for e in events if e["hard_event_type"]==k})
        for k in ("hard_acceleration","hard_braking")}
    regen_start=rows[0]["cumulative_charge_kwh"]
    discharge_start=rows[0]["cumulative_discharge_kwh"]
    charge=rows[-1]["cumulative_charge_kwh"]-regen_start
    discharge_energy=rows[-1]["cumulative_discharge_kwh"]-discharge_start
    value=dict(case_id=case_id,suite=suite,status=result["status"],stop_reason=result["stop_reason"],
        duration_s=duration,actual_distance_km=distance,
        mean_speed_kph=distance/duration*3600,
        peak_speed_kph=max(r["speed_kph"] for r in rows),
        net_energy_kwh=discharge_energy-charge,discharge_energy_kwh=discharge_energy,
        regen_energy_kwh=charge,net_wh_per_km=(discharge_energy-charge)*1000/distance,
        soc_used_pp=rows[0]["soc_bms_pct"]-rows[-1]["soc_bms_pct"],
        peak_discharge_a=float(max(ip)),peak_regen_a=float(max(0,-min(ip))),
        rms_pack_current_a=float(np.sqrt(np.sum(ip[1:]**2*dt)/duration)),
        cell_mean_i2t_a2s=float(np.mean(cell_i2t)),cell_max_i2t_a2s=float(max(cell_i2t)),
        cell_mean_i2t_per_km=float(np.mean(cell_i2t)/distance),
        cell_mean_rms_current_a=float(np.mean(np.sqrt(cell_i2t/duration))),
        peak_cell_c_rate=float(np.max(abs(i)/q[None,:])),
        ohmic_r0_loss_kwh=float(np.sum(i[1:]**2*r0[1:]*dt[:,None])/3.6e6),
        cooling_electric_kwh=float(sum(e["cooling_electric_power_w"]*e["interval_s"] for e in thermal)/3.6e6),
        cooling_heat_removed_kwh=float(sum(e["cooling_heat_rejection_w"]*e["interval_s"] for e in thermal)/3.6e6),
        friction_energy_kwh=float(sum(e["friction_brake_power_kw"]*e["interval_s"]/3600 for e in events)),
        initial_mean_cell_temperature_c=float(tc[0].mean()),
        peak_cell_temperature_c=float(tc.max()),final_mean_cell_temperature_c=float(tc[-1].mean()),
        max_temperature_rise_c=float((tc-tc[0]).max()),
        max_cell_temperature_spread_c=float(np.ptp(tc,axis=1).max()),
        mean_cell_hours_above_35c=float(np.sum((tc[1:]>35)*dt[:,None])/tc.shape[1]/3600),
        mean_cell_degree_hours_above_35c=float(np.sum(np.maximum(tc[1:]-35,0)*dt[:,None])/tc.shape[1]/3600),
        mean_cell_hours_below_0c=float(np.sum((tc[1:]<0)*dt[:,None])/tc.shape[1]/3600),
        minimum_group_voltage_v=float(v.min()),
        max_discharge_pack_voltage_sag_v=float(np.max((open_voltage-voltage)[discharge])) if discharge.any() else 0,
        final_cell_soc_spread_pp=float(np.ptp(z[-1])),
        max_parallel_current_difference_a=float(np.max(np.ptp(i.reshape(shape),axis=2))),
        kcl_error_max_a=float(np.max(abs(i.reshape(shape).sum(axis=2)-ip[:,None]))),
        hard_acceleration_actual=actual_counts["hard_acceleration"],
        hard_braking_actual=actual_counts["hard_braking"],
        initial_soh_pct=rows[0]["soh_bms_pct"],final_soh_pct=rows[-1]["soh_bms_pct"])
    for k in ("mode","speed","a","b","temperature","seed","total_maneuvers","controlled_duration_s"):
        value[k]=extra.get(k)
    profiles=result["driving_provenance"]
    value["retained_anchors"]=sum(p["retained_anchor_count"] for p in profiles) if profiles else None
    value["source_anchors"]=sum(p["input_anchor_count"] for p in profiles) if profiles else None
    return value


def controlled(a,b,temperature=25):
    """Six identical stop-to-stop trips, equal distance, top speed AND elapsed time.

    Number of speed excursions is fixed; only selected ramps become hard.
    Faster ramps get longer stopped dwells so auxiliary operating time is equal.
    These are a separate controlled protocol, not claimed to be the UI profile.
    """
    config=from_web(payload(temperature=temperature))
    templates=[]
    for aa,bb in ((False,False),(True,False),(False,True),(True,True)):
        s=dict(target_speed_kph=60,distance_km=10/6,
            acceleration_style="hard" if aa else "normal",
            braking_style="hard" if bb else "normal",stop_duration_s=0,grade_pct=0)
        duration=RouteProfile([s],config["vehicle"]).duration_s
        templates.append((aa,bb,s,duration))
    cycle=max(v[3] for v in templates)+10
    segments=[]
    for j in range(6):
        _,_,s,base_duration=next(v for v in templates if v[0]==(j<a) and v[1]==(j<b))
        s=dict(s,stop_duration_s=cycle-base_duration)
        segments.append(s)
    route=RouteProfile(segments,config["vehicle"])
    config["phases"]=[dict(name="matched_distance_time_protocol",mode="drive",
        duration_s=route.duration_s,ambient_temperature_c=temperature,
        drive_plan=segments,sample_period_s=1)]
    config["scenario_id"]=f"control_a{a}_b{b}_T{temperature}"
    return validate_config(config),dict(total_maneuvers=6,controlled_duration_s=cycle*6)


def cases(suite):
    if suite=="counts":
        for mode,speed,seed,counts in [
            ("general",60,42,[(0,0),(3,3),(6,6),(10,10)]),
            ("general",60,7,[(0,0),(6,6)]),
            ("urban",60,42,[(0,0),(6,6)]),
            ("highway",100,42,[(0,0),(6,6)])]:
            for a,b in counts:
                extra=dict(mode=mode,speed=speed,seed=seed,a=a,b=b,temperature=25)
                yield f"{mode}_s{seed}_v{speed}_a{a}_b{b}_T25",from_web(payload(mode,speed,a,b,25,seed)),extra
    elif suite=="temperature":
        for temperature in (-5,0,10,25,40,45):
            extra=dict(mode="general",speed=60,seed=42,a=3,b=3,temperature=temperature)
            yield f"general_s42_v60_a3_b3_T{temperature}",from_web(payload(a=3,b=3,temperature=temperature)),extra
    elif suite=="controls":
        for a,b in ((0,0),(3,0),(0,3),(3,3),(6,6)):
            config,extra=controlled(a,b)
            extra.update(mode="controlled_six_maneuvers",speed=60,seed=42,a=a,b=b,temperature=25)
            yield f"controlled_s42_v60_a{a}_b{b}_T25",config,extra
    else:
        raise ValueError(suite)


def run(suite):
    before=source_hashes()
    summaries=[]
    for case_id,config,extra in cases(suite):
        case_id=suite+"__"+case_id
        folder=AUDIT/"cases"/case_id
        if (folder/"summary.json").exists():
            print("EXISTING",case_id,flush=True)
            summaries.append(json.loads((folder/"summary.json").read_text(encoding="utf-8")))
            continue
        start=time.monotonic()
        print("START",case_id,flush=True)
        result=run_simulation(config,progress=lambda msg:None)
        summary=metrics(result,case_id,suite,extra)
        summary["wall_seconds"]=time.monotonic()-start
        folder.mkdir(parents=True,exist_ok=False)
        write_json(folder/"summary.json",summary)
        write_json(folder/"config_snapshot.json",config)
        write_json(folder/"driving_provenance.json",result["driving_provenance"])
        write_json(folder/"private/cell_parameters.json",result["cell_parameters"])
        write_csv(folder/"obd_timeseries.csv",result["observations"])
        write_csv(folder/"drive_events.csv",result["drive_events"])
        write_csv(folder/"thermal_energy.csv",result["thermal_events"])
        np.savez_compressed(folder/"private/cell_states.npz",
            timestamp_s=np.array([r["timestamp_s"] for r in result["observations"]]),
            cell_v_i_t_soc=np.asarray(result["cell_samples"]))
        summaries.append(summary)
        print("DONE",case_id,"status",summary["status"],"energy",round(summary["net_energy_kwh"],5),
            "Ipeak",round(summary["peak_discharge_a"],2),"R0loss",round(summary["ohmic_r0_loss_kwh"],5),
            "wall",round(summary["wall_seconds"],1),flush=True)
    write_json(AUDIT/(suite+"_summary.json"),summaries)
    write_csv(AUDIT/(suite+"_summary.csv"),summaries)
    after=source_hashes()
    write_json(AUDIT/(suite+"_run_manifest.json"),dict(source_sha256=before,
        sources_unchanged=before==after,suite=suite,model_parameters_modified=False,
        actual_cell_current_metrics=True,case_count=len(summaries)))
    print("SUITE COMPLETE",suite,len(summaries),"model_unchanged",before==after,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--suite",choices=["counts","temperature","controls"],required=True)
    args=parser.parse_args()
    run(args.suite)
