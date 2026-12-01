"""Identify BMS usable-SOC window and an effective thermal boundary on TRAIN only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from evsim import id3
from evsim.config import ROOT
from tools.calibrate_id3 import save_json


def map_array(key,temp,current,soc):
    data=id3.cell_data()
    curves=[]
    for direction in ["charge","discharge"]:
        ts=[]
        for t in [0,20,40]:
            rows=[r for r in data["rc_maps"] if r["temperature_c"]==t and r["direction"]==direction]
            rows=sorted(rows,key=lambda r:r["soc"])
            ts.append(np.interp(soc,[r["soc"] for r in rows],[r[key] for r in rows]))
        f=np.clip(temp/20,0,2)
        j=np.minimum(f.astype(int),1)
        values=np.asarray(ts)
        k=np.arange(len(f))
        curves.append(values[j,k]*(1-(f-j))+values[j+1,k]*(f-j))
    w=(1+np.tanh(current))/2
    return curves[0]*(1-w)+curves[1]*w


def main():
    d=pd.read_csv(ROOT/"calibration/Highway_15deg_1s.csv")
    d=d.iloc[:int(len(d)*.6)].copy()  # no held-out record enters fitting
    dt=np.diff(d.timestamp_s,prepend=0)
    current=d.measured_current_a.to_numpy()
    ah=np.cumsum((current+np.roll(current,1))/2*dt/3600)
    soc=d.measured_soc_pct.to_numpy()
    fit=least_squares(lambda p:(p[0]-100*ah/p[1]-soc),
                      [soc[0],148],bounds=([soc[0]-2,120],[soc[0]+2,170]),
                      loss="soft_l1",f_scale=.4)
    # This log has a sustained SOC rise during net discharge. An unconstrained
    # SOC fit gives an implausible usable capacity; retain rated Ah, flag mismatch.
    capacity=156.0
    span=1.0
    temp=d.measured_temperature_c.to_numpy()
    i=current/2
    # Use observed SOC/T only to identify fixed global model constants.
    z_count=soc[0]/100-ah/156
    r0=map_array("r0_ohm",temp,i,z_count)
    r1=map_array("r1_ohm",temp,i,z_count)
    c1=map_array("c1_f",temp,i,z_count)
    polarization=np.zeros(len(i))
    for k in range(1,len(i)):
        a=np.exp(-dt[k]/(r1[k]*c1[k]))
        polarization[k]=polarization[k-1]*a+i[k]*r1[k]*(1-a)
    cell=id3.cell_data()
    def voltage(p):
        z=np.clip(p[0]+z_count,0,1)
        return 108*(np.interp(z,cell["soc_nodes"],cell["ocv_v"])-i*r0-polarization)-current*p[1]
    vf=least_squares(lambda p:voltage(p)-d.measured_pack_voltage_v.to_numpy(),
                     [0,.002],bounds=([-.04,0],[.04,.05]),
                     loss="soft_l1",f_scale=1)
    bms=dict(usable_capacity_ah=capacity,physical_soc_low=float(vf.x[0]),
             physical_soc_span=span,bus_resistance_ohm=float(vf.x[1]),
             soc_train_rmse_pp=float(np.sqrt(np.mean(fit.fun**2))),
             description="Rated 156Ah retained. Global initial cell-SOC offset fitted against training voltage.",
             source="Highway_15deg first60% measured current, SOC and voltage only",
             rejected_soc_capacity_fit_ah=float(fit.x[1]),
             limitations=["Reference BMS SOC has rises during net discharge; capacity fitting rejected.",
                          "One car/session; not an OEM BMS algorithm or aged-capacity measurement.",
                          "SOC capacity is an observation scale, not SOH."])
    save_json(ROOT/"calibration/id3_bms.json",bms)
    heat=i*i*r0+i*polarization
    mass=cell["cell_thermal_mass_j_k"]
    def thermal(p):
        tc=tj=float(temp[0]);out=[tc]
        kc,ka=p
        for k in range(1,len(heat)):
            delta=dt[k]
            tc,tj=(tc+delta*(heat[k]-kc*(tc-tj))/mass,
                   tj+delta*(kc*(tc-tj)-ka*(tj-15))/mass)
            out.append(tc)
        return np.array(out)
    th=least_squares(lambda p:(thermal(p)-temp)[::5],[2,.5],
                     bounds=([.03,.01],[30,30]),loss="soft_l1",f_scale=.5)
    record=dict(cell_jig_w_k=float(th.x[0]),jig_air_w_k=float(th.x[1]),
                jig_mass_j_k=mass,train_rmse_c=float(np.sqrt(np.mean(th.fun**2))),
                boundary_assumed_ambient_c=15,
                limitations=["Effective passive two-node fit to reference highway train only.",
                "No OEM liquid cooling, heater, pump, temperature gradients or entropic heat.",
                "Charge and temperature extremes require separate validation."])
    save_json(ROOT/"calibration/id3_thermal.json",record)
    print("BMS",bms,flush=True)
    print("THERMAL",record,flush=True)


if __name__=="__main__":
    main()
