"""Out-of-fit electrical/thermal checks using real PyBaMM, plus ID1 trip replay."""
import os
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY","true")
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import pybamm
from evsim import id3
from evsim.config import ROOT,read_config
from evsim.simulator import run_simulation
from tools.calibrate_id3 import save_json


def metrics(pred,true):
    good=np.isfinite(pred)&np.isfinite(true)
    e=np.asarray(pred)[good]-np.asarray(true)[good]
    return dict(n=int(good.sum()),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e**2))),
                bias=float(np.mean(e)))


def validate_measured_current(filename,ambient):
    d=pd.read_csv(ROOT/"calibration"/filename)
    t=d.timestamp_s.to_numpy()
    b=id3.bms_data()
    z0=np.clip(b["physical_soc_low"]+b["physical_soc_span"]*d.measured_soc_pct.iloc[0]/100,.01,.99)
    thermal=json.loads((ROOT/"calibration/id3_thermal.json").read_text())
    p=id3.parameters(z0,float(d.measured_temperature_c.iloc[0]),10,thermal)
    p["Current function [A]"]=pybamm.Interpolant(t,d.measured_current_a.to_numpy()/2,pybamm.t)
    p["Ambient temperature [K]"]=ambient+273.15
    sim=pybamm.Simulation(id3.make_model(),parameter_values=p,
        solver=pybamm.IDAKLUSolver(rtol=1e-6,atol=1e-7,options={"num_threads":1}))
    sol=sim.solve([0,float(t[-1])],t_interp=t)
    if sol.termination!="final time":
        raise RuntimeError(f"Reference replay hit model limit: {sol.termination}")
    pred_v=np.asarray(sol["Voltage [V]"](t)).reshape(-1)*108-d.measured_current_a.to_numpy()*b["bus_resistance_ohm"]
    pred_t=np.asarray(sol["Cell temperature [degC]"](t)).reshape(-1)
    ah=np.cumsum((d.measured_current_a.to_numpy()+np.roll(d.measured_current_a.to_numpy(),1))/2*
                 np.diff(t,prepend=0)/3600)
    pred_soc=d.measured_soc_pct.iloc[0]-100*ah/b["usable_capacity_ah"]
    out=d.assign(predicted_pack_voltage_v=pred_v,predicted_temperature_c=pred_t,
                 predicted_soc_bms_pct=pred_soc)
    out.to_csv(ROOT/"calibration"/(Path(filename).stem+"_comparison.csv"),index=False)
    boundary=int(len(d)*.6) if filename.startswith("Highway") else 0
    result={}
    for name,mask in [("whole",np.ones(len(d),dtype=bool)),
                      ("holdout",np.arange(len(d))>=boundary)]:
        result[name]={"pack_voltage_v":metrics(pred_v[mask],d.measured_pack_voltage_v.to_numpy()[mask]),
            "temperature_c":metrics(pred_t[mask],d.measured_temperature_c.to_numpy()[mask]),
            "soc_pp":metrics(pred_soc[mask],d.measured_soc_pct.to_numpy()[mask])}
    print(filename,json.dumps(result),flush=True)
    return result


def validate_id1():
    index=json.loads((ROOT/"datasets/tum_uds/prepared/trip_index.json").read_text())
    summaries=[]
    for trip in [t for t in index["trips"] if t["split"]=="holdout"]:
        d=pd.read_csv(ROOT/trip["file"])
        if not 11<=d.measured_soc_pct.iloc[0]<=94:
            continue
        c=read_config(ROOT/"configs/id3_calibrated.json")
        # Uniform module states: one model is mathematically identical to all nine.
        c["battery"]["modules"]=1
        c["battery"]["initial_soc_pct"]=float(d.measured_soc_pct.iloc[0])
        temp=d.measured_temp_max_c.iloc[0]
        if not pd.notna(temp) or not -5<=temp<=45:
            temp=d.ambient_temperature_c.iloc[0]
        if not -5<=temp<=45 or d.ambient_temperature_c.min() < -5:
            continue
        c["battery"]["initial_temperature_c"]=float(temp)
        c["scenario_id"]=f"id1_validation_{trip['session']}"
        prof=ROOT/"calibration"/f"id1_input_{trip['session']}.csv"
        pd.DataFrame(dict(time_s=d.timestamp_s,speed_kph=d.speed_kph,grade_pct=0,
            ambient_temperature_c=d.ambient_temperature_c,auxiliary_power_w=d.auxiliary_power_w)).to_csv(prof,index=False)
        c["phases"]=[dict(name="real_drive",mode="drive",duration_s=trip["duration_s"],
            profile_csv=str(prof),profile_time_mode="original",
            ambient_temperature_c=float(d.ambient_temperature_c.iloc[0]))]
        r=run_simulation(c,progress=lambda *_:None)
        pred=pd.DataFrame(r["observations"])
        out=d.merge(pred[["timestamp_s","pack_voltage_v","soc_bms_pct","battery_temp_max_c"]],
                    on="timestamp_s",how="inner")
        out.to_csv(ROOT/"calibration"/f"id1_holdout_{trip['session']}_comparison.csv",index=False)
        record=dict(session=trip["session"],status=r["status"],seconds=r["duration_s"],
            soc_pp=metrics(out.soc_bms_pct.to_numpy(),out.measured_soc_pct.to_numpy()),
            pack_voltage_v=metrics(out.pack_voltage_v.to_numpy(),out.measured_pack_voltage_v.to_numpy()),
            endpoint_soc_error_pp=float(out.soc_bms_pct.iloc[-1]-out.measured_soc_pct.iloc[-1]))
        summaries.append(record)
        print("ID1",trip["session"],record["status"],record["soc_pp"]["mae"],flush=True)
    return summaries


def main():
    pybamm.set_logging_level("ERROR")
    result=dict(method="Real PyBaMM two-RC Thevenin; initial measured BMS SOC/T and fixed TRAIN mapping only. No future observed voltage/SOC/T fed back.",
        highway=validate_measured_current("Highway_15deg_1s.csv",15),
        charging_development=validate_measured_current("Fast_charging_10-80_VW_warm_1s.csv",25),
        charging_holdout=validate_measured_current("Fast_charging_40-80_VW_warm_1s.csv",25))
    save_json(ROOT/"calibration/reference_validation.json",result)
    result["id1_holdout"]=validate_id1()
    save_json(ROOT/"calibration/validation_summary.json",result)


if __name__=="__main__":
    main()
