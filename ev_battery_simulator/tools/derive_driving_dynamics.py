"""Driving-style ranges from TRAIN traces only; no new calibration of cell physics."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from evsim.config import ROOT


def main():
    index=json.loads((ROOT/"datasets/tum_uds/prepared/trip_index.json").read_text())
    frames=[pd.read_csv(ROOT/t["file"]) for t in index["trips"] if t["split"]=="train"]
    highway=pd.read_csv(ROOT/"calibration/Highway_15deg_1s.csv")
    highway=highway.iloc[:int(len(highway)*.6)]
    acceleration=np.concatenate([((d.speed_kph.diff()/3.6)/d.timestamp_s.diff()).dropna()
                                 for d in [highway]+frames])
    pos=acceleration[(acceleration>.05)&(acceleration<4)]
    neg=-acceleration[(acceleration<-.05)&(acceleration>-6)]
    styles={}
    for name,q in [("gentle",.7),("normal",.9),("hard",.995)]:
        styles[name]=dict(acceleration_mps2=float(np.quantile(pos,q)),
                         braking_mps2=float(np.quantile(neg,q)),quantile=q)
    power=highway.measured_current_a*highway.measured_pack_voltage_v/1000
    result=dict(schema_version=1,styles=styles,
        planning_battery_power_limit_kw=float(power[power>0].quantile(.99)),
        source="31 ID1 TRAIN trips at5s + reference highway first60% at1s",
        samples=int(len(acceleration)),positive_samples=len(pos),negative_samples=len(neg),
        limitations=["Synthetic requested-distance routes, not original recorded trips.",
            "Empirical quantiles, not OEM acceleration limits or emergency-braking certification.",
            "Reference1s/ID1 5s sampling cannot identify subsecond transients.",
            "Conservative planned acceleration power cap from reference99th percentile.",
            "Actual pack guards still apply and can stop an infeasible route."])
    (ROOT/"calibration/driving_dynamics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
