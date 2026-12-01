"""Add a slow polarization branch using separate 0-100% charge TRAIN data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from evsim.config import ROOT
from evsim import id3
from tools.calibrate_id3 import save_json
from tools.calibrate_bms_thermal import map_array


def main():
    cell=id3.cell_data()
    highway=pd.read_csv(ROOT/"calibration/Highway_15deg_1s.csv")
    highway=highway.iloc[:int(len(highway)*.6)].copy()
    charge=pd.read_csv(ROOT/"calibration/Fast_charging_0-100_VW_warm_1s.csv")
    # Estimate initial cell SOC from the two TRAIN traces' low-current first samples.
    initial=[]
    for d in [highway,charge]:
        assert abs(d.measured_current_a.iloc[0])<10
        i=d.measured_current_a.iloc[0]/2
        u=d.measured_pack_voltage_v.iloc[0]/108+i*id3.rc_value("r0_ohm",
            d.measured_temperature_c.iloc[0],i,d.measured_soc_pct.iloc[0]/100)
        initial.append(float(np.interp(u,np.maximum.accumulate(cell["ocv_v"]),cell["soc_nodes"])))
    x=np.array([highway.measured_soc_pct.iloc[0],charge.measured_soc_pct.iloc[0]])/100
    span=float((initial[0]-initial[1])/(x[0]-x[1]))
    low=float(initial[0]-span*x[0])
    bms=dict(usable_capacity_ah=156*span,physical_soc_low=low,physical_soc_span=span,
        bus_resistance_ohm=0.0,source="Two low-current initial samples: highway TRAIN and separate 0-100 charge TRAIN",
        limitations=["Approximate initial OCV inversion, no long-rest guarantee.",
            "BMS SOC is an observation scale, not SOH; raw logs contain SOC recalibration.",
            "Mapping calibrated only over observed 5.2..96% BMS SOC; cell SOC clipped at boundaries."])
    save_json(ROOT/"calibration/id3_bms.json",bms)
    arrays=[]
    for d,z0,ambient in [(highway,initial[0],15),(charge,initial[1],25)]:
        i=d.measured_current_a.to_numpy()/2
        dt=np.diff(d.timestamp_s,prepend=0)
        q=np.cumsum((i+np.roll(i,1))/2*dt/3600)
        z=np.clip(z0-q/78,.001,.999)
        temp=d.measured_temperature_c.to_numpy()
        r0=map_array("r0_ohm",temp,i,z)
        r1=map_array("r1_ohm",temp,i,z)
        c1=map_array("c1_f",temp,i,z)
        eta=np.zeros(len(i))
        for k in range(1,len(i)):
            a=np.exp(-dt[k]/(r1[k]*c1[k]))
            eta[k]=eta[k-1]*a+i[k]*r1[k]*(1-a)
        base=108*(np.interp(z,cell["soc_nodes"],cell["ocv_v"])-i*r0-eta)
        arrays.append(dict(i=i,dt=dt,temp=temp,r0=r0,eta=eta,base=base,
            voltage=d.measured_pack_voltage_v.to_numpy(),ambient=ambient))
    def slow(a,p):
        rdis,rch,tau=p
        i=a["i"];dt=a["dt"]
        w=(1+np.tanh(i))/2
        r=rch*(1-w)+rdis*w
        out=np.zeros(len(i))
        for k in range(1,len(i)):
            decay=np.exp(-dt[k]/tau)
            out[k]=out[k-1]*decay+i[k]*r[k]*(1-decay)
        return out
    def residual(p):
        return np.concatenate([(a["base"]-108*slow(a,p)-a["voltage"])[::4] for a in arrays])
    fit=least_squares(residual,[.0003,.0005,300],
        bounds=([.000001,.000001,60],[.006,.01,3600]),loss="soft_l1",f_scale=1,max_nfev=100)
    long=dict(r2_discharge_ohm=float(fit.x[0]),r2_charge_ohm=float(fit.x[1]),tau2_s=float(fit.x[2]),
        sources="Highway first60% and separate 0-100% charging measurement",
        training_voltage_rmse_v=float(np.sqrt(np.mean(fit.fun**2))),
        limitations=["Slow branch is an empirical concentration/polarization correction.",
            "R2 is direction-dependent but not separately mapped by SOC/temperature.",
            "10-80% used for development diagnostics; 40-80% reserved for final charge check."])
    save_json(ROOT/"calibration/id3_long_rc.json",long)
    heat=[a["i"]**2*a["r0"]+a["i"]*(a["eta"]+slow(a,fit.x)) for a in arrays]
    mass=cell["cell_thermal_mass_j_k"]
    def thermal(a,h,p):
        kc,ka,cj,kcool=p
        tc=tj=float(a["temp"][0]);out=[tc]
        for k in range(1,len(h)):
            dt=a["dt"][k]
            tc,tj=(tc+dt*(h[k]-kc*(tc-tj))/mass,
                   tj+dt*(kc*(tc-tj)-ka*(tj-a["ambient"])-min(25,kcool*max(tj-25,0)))/cj)
            out.append(tc)
        return np.array(out)
    def therm_res(p):
        return np.concatenate([(thermal(a,h,p)-a["temp"])[::5] for a,h in zip(arrays,heat)])
    th=least_squares(therm_res,[1,.1,1500,1],bounds=([.03,.001,100,0],[30,30,20000,30]),
                      loss="soft_l1",f_scale=.5,max_nfev=100)
    record=dict(cell_jig_w_k=float(th.x[0]),jig_air_w_k=float(th.x[1]),jig_mass_j_k=float(th.x[2]),
        cooling_conductance_w_k=float(th.x[3]),cooling_setpoint_c=25,cooling_max_w_per_cell=25,
        train_rmse_c=float(np.sqrt(np.mean(th.fun**2))),source=long["sources"],
        limitations=["Two-node thermal fit with assumed bounded heat rejection above 25C; no OEM controller.",
            "Cooling cap 25W/physical cell (5.4kW pack); auxiliary power already represents total electrical loads.",
            "Cooling electricity is not separately coupled; no cold battery heater.",
            "Reference ambient 15C highway/25C charging assumed from experiment labels.",
            "Do not treat nine identical module temperatures as measured gradients."])
    save_json(ROOT/"calibration/id3_thermal.json",record)
    print("BMS",bms,flush=True);print("LONG_RC",long,flush=True);print("THERMAL",record,flush=True)


if __name__=="__main__":
    main()
