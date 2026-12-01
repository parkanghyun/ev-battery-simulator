"""Reproducible ID.3 calibration. Never executes downloaded MATLAB code."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from evsim.config import ROOT

RAW = ROOT / "datasets/id3_reference"
OUT = ROOT / "calibration"


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def fit_cell():
    d = pd.read_csv(RAW/"VW_78Ah_1964_pOCV_C40_20deg.csv")
    soc = np.linspace(0, 1, 101)
    curves = []
    capacities = []
    for line in [4, 5]:
        x = d[d.Line == line].copy()
        q = abs(x.AhStep.iloc[-1])
        z = 1+x.AhStep/q if line == 4 else x.AhStep/q
        order = np.argsort(z)
        curves.append(np.interp(soc, z.iloc[order], x.U.iloc[order]))
        capacities.append(float(q))
    ocv = np.mean(curves, axis=0)
    maps, checks = [], []
    files = [(0, "1828"), (20, "1794"), (40, "1856")]
    for temp, cell in files:
        f = RAW/f"VW_78Ah_{cell}_HPPC_3C_9steps_{temp}deg.csv"
        if not f.exists() or not Path(str(f)+".source.json").exists():
            raise RuntimeError(f"Download complete HPPC file first: {f.name}")
        d = pd.read_csv(f, usecols=["Timeh","Line","UV","IA","CycCount","AhStep"])
        for cycle in range(1, 10):
            z0 = cycle/10
            for line, direction in [(37, "discharge"), (32, "charge")]:
                x = d[(d.Line == line) & (d.CycCount == cycle)]
                t = (x.Timeh.to_numpy()-x.Timeh.iloc[0])*3600
                i = x.IA.to_numpy()
                u = x.UV.to_numpy()
                good = (t >= .02) & (t <= 30.1) & (abs(i-i[0]) > 10) & (u > 2.5) & (u < 4.2)
                if good.sum() < 10:
                    continue
                # Bench current is positive CHARGE. Remove slow OCV movement.
                z = z0+(x.AhStep.to_numpy()-x.AhStep.iloc[0])/78
                du_ocv = np.interp(z, soc, ocv)-np.interp(z0, soc, ocv)
                r = (u-u[0]-du_ocv)/(i-i[0]+1e-20)
                tt, rr = t[good], r[good]
                # Equal weight per logarithmic time bin, not logger burst frequency.
                bins = np.geomspace(.02, 30.2, 80)
                grouped = pd.DataFrame({"t":tt,"r":rr}).groupby(pd.cut(tt,bins), observed=True).median().dropna()
                tt, rr = grouped.t.to_numpy(), grouped.r.to_numpy()
                def residual(p):
                    return 1000*(p[0]+p[1]*(1-np.exp(-tt/p[2]))-rr)
                fit = least_squares(residual, [.001,.001,20],
                                    bounds=([.00005,.00001,.1],[.02,.03,500]),
                                    loss="soft_l1", f_scale=.05)
                r0, r1, tau = fit.x
                maps.append(dict(temperature_c=temp, soc=z0, direction=direction,
                                 r0_ohm=float(r0),r1_ohm=float(r1),
                                 c1_f=float(tau/r1),tau_s=float(tau),
                                 fit_resistance_rmse_mohm=float(np.sqrt(np.mean(residual(fit.x)**2)))))
            # Held-out amplitudes: +/-1C and +/-2C; no fitting on these pulses.
        print("HPPC fitted", temp, flush=True)
        for cycle in range(1, 10):
            for line in [42,47,52,57]:
                x = d[(d.Line == line) & (d.CycCount == cycle)]
                if len(x) < 3:
                    continue
                direction = "charge" if x.IA.median() > 0 else "discharge"
                pars = next((m for m in maps if m["temperature_c"] == temp and
                             m["soc"] == cycle/10 and m["direction"] == direction), None)
                if pars is None:
                    continue
                t = (x.Timeh.to_numpy()-x.Timeh.iloc[0])*3600
                i, u = x.IA.to_numpy(), x.UV.to_numpy()
                good = (t >= .02) & (t <= 30) & (abs(i-i[0]) > 10) & (u > 2.51) & (u < 4.19)
                if good.sum() < 10:
                    continue
                z = cycle/10+(x.AhStep.to_numpy()-x.AhStep.iloc[0])/78
                pred = u[0]+np.interp(z,soc,ocv)-np.interp(cycle/10,soc,ocv)+(i-i[0])*(
                    pars["r0_ohm"]+pars["r1_ohm"]*(1-np.exp(-t/pars["tau_s"])))
                error = pred[good]-u[good]
                checks.append(dict(temperature_c=temp,soc=cycle/10,line=line,
                                   current_a=float(np.median(i[good])),
                                   rmse_mv=float(1000*np.sqrt(np.mean(error**2))),
                                   mae_mv=float(1000*np.mean(abs(error))),n=int(good.sum())))
    result = dict(schema_version=1,chemistry="ID3_78Ah_NMC_graphite",
                  nominal_capacity_ah=78.0,cell_thermal_mass_j_k=1.101*1045,
                  soc_nodes=soc.tolist(),ocv_v=ocv.tolist(),rc_maps=maps,
                  pocv_measured_capacity_ah=capacities,
                  sources=["https://mediatum.ub.tum.de/1656314",
                           "https://github.com/TUMFTM/TruckBatteryDesign"],
                  limitations=["OCV measured at 20C; entropic voltage term is zero.",
                               "RC maps: 0/20/40C, 10..90% SOC, +/-0.5C fit.",
                               "Outside map bounds the nearest tested endpoint is used.",
                               "No cell aging/SOH or RUL ground truth is fitted."])
    save_json(OUT/"id3_cell.json", result)
    pd.DataFrame(maps).to_csv(OUT/"cell_rc_parameters.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"heldout_pulses.csv",index=False)
    print("Heldout pulse RMSE mV median:", pd.DataFrame(checks).rmse_mv.median(),flush=True)
    return result


def prepare_vehicle(filename, ambient_c=15):
    """Original vehicle CSV has a 100 ms common grid. Coarsen causally to 1 s."""
    d = pd.read_csv(RAW/filename)
    temps = [c for c in d if c.startswith("pack_temp_")]
    d["temperature_mean_c"] = d[temps].where((d[temps]>=-20)&(d[temps]<=70)).mean(axis=1)
    d["timestamp_s"] = (d.time-d.time.iloc[0])/1000
    # Last available record in each full second; avoid averaging future samples.
    d = d.groupby(np.floor(d.timestamp_s).astype(int)).first()
    current = -d.hv_battery_current  # vehicle log negative discharge
    x = pd.DataFrame(dict(timestamp_s=d.timestamp_s-d.timestamp_s.iloc[0],
        speed_kph=d.vehicle_speed.clip(0,180),ambient_temperature_c=ambient_c,
        auxiliary_power_w=(d.hv_aux_power.clip(0,20000) if "hv_aux_power" in d else 700),
        measured_current_a=current,
        measured_pack_voltage_v=d.hv_battery_voltage_x,measured_soc_pct=d.hv_soc,
        measured_temperature_c=d.temperature_mean_c)).reset_index(drop=True)
    x.to_csv(OUT/(Path(filename).stem+"_1s.csv"),index=False)
    return x


def power_trace(d, eta=.92, regen=.7, extra_aux=0):
    speed = d.speed_kph.to_numpy()/3.6
    dt = np.diff(d.timestamp_s,prepend=d.timestamp_s.iloc[0])
    a = np.divide(np.diff(speed,prepend=speed[0]), dt, out=np.zeros(len(dt)), where=dt>0)
    v = (speed+np.roll(speed,1))/2
    v[0] = speed[0]
    # Published road-load coefficients: speed in km/h.
    kph = v*3.6
    road = (110+.855*kph+.02445*kph**2)*(v>0)
    wheel = (1820*a+road)*v
    return np.where(wheel>=0,wheel/eta,np.maximum(wheel*regen,-75000))+d.auxiliary_power_w.to_numpy()+extra_aux


def fit_vehicle(cell):
    highway = prepare_vehicle("Highway_15deg.csv")
    charge = prepare_vehicle("Fast_charging_10-80_VW_warm.csv",25)
    boundary = int(len(highway)*.6)
    train = highway.iloc[:boundary]
    target = (train.measured_current_a*train.measured_pack_voltage_v).to_numpy()
    index=json.loads((ROOT/"datasets/tum_uds/prepared/trip_index.json").read_text())
    trips=[(t,pd.read_csv(ROOT/t["file"])) for t in index["trips"]]
    def soc_end(d,p):
        volts=np.interp(d.measured_soc_pct.iloc[0]/100,cell["soc_nodes"],cell["ocv_v"])*108
        power=power_trace(d,*p)
        dt=np.diff(d.timestamp_s,prepend=0)
        return -100*np.sum(power/volts*dt)/3600/156
    def residual(p):
        # 1 kW dynamic power residual plus one trip endpoint constraint per 30 points.
        dyn=(power_trace(train,*p)-target)[::3]/3000
        ends=[(soc_end(d,p)-t["soc_change_pct"])*2 for t,d in trips if t["split"]=="train"]
        return np.r_[dyn,np.repeat(ends,5)]
    before=[.92,.7,0]
    fit=least_squares(residual,before,bounds=([.6,.1,-500],[.99,.95,3000]),
                      loss="soft_l1",f_scale=1,max_nfev=120)
    after=fit.x
    metrics={}
    for name,part in [("train",train),("holdout",highway.iloc[boundary:])]:
        metrics[name]={}
        true=(part.measured_current_a*part.measured_pack_voltage_v).to_numpy()
        for label,p in [("before",before),("calibrated",after)]:
            e=(power_trace(part,*p)-true)/1000
            metrics[name][label]=dict(power_mae_kw=float(np.mean(abs(e))),
                power_rmse_kw=float(np.sqrt(np.mean(e**2))))
    trip_metrics=[]
    for t,d in trips:
        trip_metrics.append(dict(file=t["file"],split=t["split"],
            measured_soc_change_pct=t["soc_change_pct"],
            before_error_pp=soc_end(d,before)-t["soc_change_pct"],
            calibrated_error_pp=soc_end(d,after)-t["soc_change_pct"]))
    pd.DataFrame(trip_metrics).to_csv(OUT/"id1_trip_endpoint_validation.csv",index=False)
    result=dict(mass_kg=1820,road_load_f0_n=110,road_load_f1_n_per_kph=.855,
        road_load_f2_n_per_kph2=.02445,drivetrain_efficiency=float(after[0]),
        regen_efficiency=float(after[1]),auxiliary_offset_w=float(after[2]),
        auxiliary_default_w=float(np.median(np.concatenate([d.auxiliary_power_w.to_numpy()
            for t,d in trips if t["split"]=="train"]))+after[2]),
        max_regen_kw=75,highway_train_end_s=float(highway.timestamp_s.iloc[boundary]),
        metrics=metrics,notes=["Road-load is fixed to published ID.3 coefficients.",
        "Efficiencies and auxiliary offset fitted jointly to highway first60% and ID1 train SOC endpoints.",
        "ID1 current is unavailable; endpoint comparison uses model-derived current.",
        "Unknown grade, wind, payload and changing HVAC cause unresolved errors.",
        "One reference highway session split in time is not cross-vehicle validation."])
    save_json(OUT/"id3_vehicle.json",result)
    print("VEHICLE",json.dumps(result),flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    cell=fit_cell()
    fit_vehicle(cell)


if __name__=="__main__":
    main()
