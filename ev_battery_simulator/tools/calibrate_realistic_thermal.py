"""Fit a mode-aware two-node ECM thermal boundary to declared TRAIN only.

The numerical twin uses PyBaMM's ECM heat convention I^2 R0 + I eta1 +
I eta2, temperature-dependent RC maps, and a zero-order-held cooler command
on the 1s prepared grid. No later measured temperature is fed into the
electrical/thermal state trajectory. CasADi differentiates the recurrence.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import time
import casadi as ca
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from evsim.config import ROOT
from evsim.id3 import cell_data, bms_data

OUT = ROOT / "calibration/id3_realistic_thermal.json"
NAMES = ["cell_jig_w_k", "jig_air_w_k", "jig_mass_j_k",
         "cooling_conductance_w_k", "cooling_setpoint_c"]
LOW = np.array([.03, .001, 100., 0., 25.])
HIGH = np.array([30., 30., 20000., 30., 40.])


def metrics(pred, measured):
    e = np.asarray(pred) - np.asarray(measured)
    good = np.isfinite(e)
    e = e[good]
    return dict(n=int(len(e)), mae_c=float(np.mean(abs(e))),
                rmse_c=float(np.sqrt(np.mean(e*e))), bias_c=float(np.mean(e)))


def prepare(name, ambient, training=False):
    d = pd.read_csv(ROOT / "calibration" / name)
    if training and name.startswith("Highway"):
        d = d.iloc[:int(len(d)*.6)].copy()
    b = bms_data()
    cell = cell_data()
    i = d.measured_current_a.to_numpy(dtype=float) / 2
    t = d.timestamp_s.to_numpy(dtype=float)
    dt = np.diff(t)
    imid = (i[:-1] + i[1:]) / 2
    q = np.r_[0., np.cumsum(imid*dt/3600)]
    z0 = np.clip(b["physical_soc_low"] + b["physical_soc_span"] *
                 d.measured_soc_pct.iloc[0]/100, .001, .999)
    zmid = np.clip(z0-(q[:-1]+q[1:])/2/78, .1, .9)
    w = (1+np.tanh(imid))/2
    curves = []
    for key in ["r0_ohm", "r1_ohm", "c1_f"]:
        for temp in [0,20,40]:
            pairs=[]
            for direction in ["charge","discharge"]:
                rows=sorted([r for r in cell["rc_maps"]
                    if r["temperature_c"]==temp and r["direction"]==direction],
                    key=lambda r:r["soc"])
                pairs.append(np.interp(zmid,[r["soc"] for r in rows],[r[key] for r in rows]))
            curves.append(pairs[0]*(1-w)+pairs[1]*w)
    long=json.loads((ROOT/"calibration/id3_long_rc.json").read_text())
    r2=long["r2_charge_ohm"]*(1-w)+long["r2_discharge_ohm"]*w
    u=np.vstack([imid,dt,np.full(len(dt),ambient),*curves,r2])
    return dict(name=name,t=t,dt=dt,u=u,temp=d.measured_temperature_c.to_numpy(),
                initial_temperature=float(d.measured_temperature_c.iloc[0]),
                ambient_c=ambient,frame=d)


def recurrence():
    x=ca.SX.sym("state",4) # cell T, jig T, eta1, eta2
    p=ca.SX.sym("parameters",5)
    u=ca.SX.sym("inputs",13)
    mass=cell_data()["cell_thermal_mass_j_k"]
    tau2=json.loads((ROOT/"calibration/id3_long_rc.json").read_text())["tau2_s"]
    kc,ka,cj,kcool,target=[p[k] for k in range(5)]
    qcool=ca.fmin(25,kcool*ca.fmax(x[1]-target,0))
    def rhs(y):
        tc,tj,e1,e2=[y[k] for k in range(4)]
        f=ca.fmin(2,ca.fmax(0,tc/20))
        def lookup(start):
            return ca.if_else(f<1,u[start]*(1-f)+u[start+1]*f,
                              u[start+1]*(2-f)+u[start+2]*(f-1))
        r0,r1,c1=lookup(3),lookup(6),lookup(9)
        current=u[0]
        heat=current*current*r0+current*e1+current*e2
        transfer=kc*(tc-tj)
        return ca.vertcat((heat-transfer)/mass,
            (transfer-ka*(tj-u[2])-qcool)/cj,
            (current*r1-e1)/(r1*c1),(current*u[12]-e2)/tau2)
    h=u[1]
    a=rhs(x); b=rhs(x+h*a/2); c=rhs(x+h*b/2); d=rhs(x+h*c)
    xn=x+h*(a+2*b+2*c+d)/6
    return ca.Function("thermal_step",[x,p,u],[xn])


def simulator(a):
    step=recurrence()
    n=len(a["dt"])
    p=ca.MX.sym("parameters",5)
    initial=np.array([a["initial_temperature"],a["initial_temperature"],0.,0.])
    trajectory=step.mapaccum("trajectory_"+str(n),n)(
        initial,ca.repmat(p,1,n),a["u"])
    return ca.Function("simulation_"+str(n),[p],[trajectory])


def export_reference_predictions(record=None):
    """Export final fixed-fit forward runs without another fit/selection."""
    if record is None:
        record=json.loads(OUT.read_text(encoding="utf-8"))
    p=np.array([record[k] for k in NAMES])
    output=[]
    for name,ambient,split in [
            ("Highway_15deg_1s.csv",15,"chronological"),
            ("Fast_charging_0-100_VW_warm_1s.csv",25,"train"),
            ("Fast_charging_40-80_VW_warm_1s.csv",25,"holdout")]:
        a=prepare(name,ambient)
        states=np.column_stack([
            [a["initial_temperature"],a["initial_temperature"],0.,0.],
            np.asarray(simulator(a)(p))])
        # Interval ending at t[k] used the cooler command from t[k-1].
        cooling=np.r_[0.,np.minimum(record["cooling_max_w_per_cell"],
            record["cooling_conductance_w_k"] *
            np.maximum(states[1,:-1]-record["cooling_setpoint_c"],0))]
        labels=np.full(len(a["t"]),split,dtype=object)
        if split=="chronological":
            labels[:int(len(labels)*.6)]="train"
            labels[int(len(labels)*.6):]="holdout"
        frame=pd.DataFrame(dict(timestamp_s=a["t"],
            measured_temperature_c=a["temp"],
            predicted_temperature_c=states[0],
            predicted_jig_temperature_c=states[1],
            heat_rejection_w_per_cell=cooling,
            pack_heat_rejection_w=cooling*216,
            cooling_electric_power_w=cooling*216/2.5,
            split=labels,
            measured_current_a=a["frame"].measured_current_a.to_numpy()))
        target=ROOT/"calibration"/("realistic_thermal_"+name.replace(".csv","_comparison.csv"))
        frame.to_csv(target,index=False)
        output.append(dict(file=target.relative_to(ROOT).as_posix(),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),rows=len(frame)))
    record["reference_prediction_files"]=output
    record["reference_prediction_cop"]=2.5
    OUT.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("REFERENCE CSV",json.dumps(output),flush=True)
    return output


def main():
    started=time.monotonic()
    train=[prepare("Highway_15deg_1s.csv",15,True),
           prepare("Fast_charging_0-100_VW_warm_1s.csv",25,True)]
    p=ca.MX.sym("fit_parameters",5)
    models=[simulator(a) for a in train]
    residual=ca.vertcat(*[(model(p)[0,::5].T-ca.DM(a["temp"][1::5]))
                         for model,a in zip(models,train)])
    func=ca.Function("residual",[p],[residual])
    jac=ca.Function("jacobian",[p],[ca.jacobian(residual,p)])
    def fun(v): return np.asarray(func(v)).reshape(-1)
    def derivative(v): return np.asarray(jac(v))
    candidates=[]
    for initial in ([1.,.06,1200.,2.,30.],[1.,.06,1200.,2.,35.]):
        fit=least_squares(fun,initial,jac=derivative,bounds=(LOW,HIGH),
            loss="soft_l1",f_scale=.5,max_nfev=120,x_scale=[1,.1,1000,2,5],
            ftol=1e-7,xtol=1e-7,gtol=1e-7)
        candidates.append(fit)
        print("TRAIN candidate",fit.cost,fit.x,"nfev",fit.nfev,flush=True)
    fit=min(candidates,key=lambda f:f.cost)
    values=dict(zip(NAMES,[float(v) for v in fit.x]))
    values.update(cooling_max_w_per_cell=25,
        cell_thermal_mass_j_k=cell_data()["cell_thermal_mass_j_k"])
    baseline=json.loads((ROOT/"calibration/id3_thermal.json").read_text())
    old=np.array([baseline[k] for k in NAMES])
    results={}
    for a,model in zip(train,models):
        pred=np.r_[a["initial_temperature"],np.asarray(model(fit.x))[0]]
        before=np.r_[a["initial_temperature"],np.asarray(model(old))[0]]
        results[a["name"]]=dict(split="train",before=metrics(before,a["temp"]),
            calibrated=metrics(pred,a["temp"]))
    # These records enter only after all training candidates have been chosen.
    for name,ambient in [("Highway_15deg_1s.csv",15),
                         ("Fast_charging_40-80_VW_warm_1s.csv",25)]:
        a=prepare(name,ambient)
        model=simulator(a)
        pred=np.r_[a["initial_temperature"],np.asarray(model(fit.x))[0]]
        before=np.r_[a["initial_temperature"],np.asarray(model(old))[0]]
        mask=np.arange(len(a["t"]))>=int(len(a["t"])*.6) if name.startswith("Highway") else np.ones(len(a["t"]),bool)
        results[name.replace(".csv","_holdout")]=dict(split="holdout",
            before=metrics(before[mask],a["temp"][mask]),
            calibrated=metrics(pred[mask],a["temp"][mask]))
    bound_hits=[]
    for name,v,lo,hi in zip(NAMES,fit.x,LOW,HIGH):
        if (v-lo)/(hi-lo)<.001: bound_hits.append(dict(parameter=name,bound="lower",value=float(v)))
        if (hi-v)/(hi-lo)<.001: bound_hits.append(dict(parameter=name,bound="upper",value=float(v)))
    sources=["calibration/Highway_15deg_1s.csv",
        "calibration/Fast_charging_0-100_VW_warm_1s.csv",
        "calibration/id3_cell.json","calibration/id3_long_rc.json","calibration/id3_bms.json"]
    record=dict(schema_version=1,**values,source="Highway first60% and independent 0-100 charging TRAIN",
        training_rows=[len(a["temp"]) for a in train],
        optimizer=dict(cost=float(fit.cost),success=bool(fit.success),message=fit.message,
            candidates=len(candidates),bound_hits=bound_hits,
            lower_bounds=dict(zip(NAMES,LOW.tolist())),upper_bounds=dict(zip(NAMES,HIGH.tolist()))),
        heat_convention="PyBaMM ECM I_cell^2*R0+I_cell*eta1+I_cell*eta2",
        integration="RK4 at prepared1s grid; cooler held at start-of-interval command; midpoint measured current",
        active_cooling_modes=["drive","charge"],passive_only_modes=["rest"],
        validation=results,source_sha256={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},
        limitations=["Empirical two-node boundary; not an OEM coolant circuit or controller.",
            "Cooling target fitted from TRAIN, but heat cap25W/cell retained as an unverified model limit.",
            "Ambient15C highway and25C charging remain experiment-label assumptions.",
            "Cell temperature used only for the initial condition and fitting residual; no later measured T enters simulated RC/thermal states.",
            "COP electrical coupling and auxiliary-load refitting are separate from this measured-current thermal validation.",
            "Homogeneous reference-cell validation does not validate synthetic cell spatial gradients.",
            "The same Highway record is split chronologically; charging40-80 is a separate file.",
            "Existing legacy calibration files and old results are preserved."])
    OUT.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    export_reference_predictions(record)
    lines=["# 열 모델 재보정 결과","",
        "실측 전류를 입력한 동질 셀 기준이다. 주행 속도→전류 또는 셀 간 온도 분포 정확도를 검증한 수치가 아니다.","",
        "TRAIN: Highway 앞60% 및 별도0→100% 충전. 파라미터·초기값 선택은 TRAIN 비용만 사용했다.",
        "HOLDOUT: Highway 뒤40%, 별도40→80% 충전. 후보 선택 뒤 한 번 비교했다.","",
        "가열식은 설치된 PyBaMM Thevenin의 I²R0+Iη1+Iη2와 일치한다.",
        "RC는 예측 셀 온도로 갱신하며, 이후 실측 온도는 상태 입력에 쓰지 않는다.",
        "냉각은1초 구간 시작의 주변 구조 온도로 정하고 같은 구간에 고정한다.",
        "주차는 능동 냉각을 끈다. 전기 소비는 별도 운영 정책 Q/COP와 결합해야 한다.","",
        "| 계수 | 새 값 |","|---|---:|"]
    lines += [f"| {k} | {v:.8g} |" for k,v in values.items()]
    lines += ["","| 구간 | 기존 MAE°C | 새 MAE°C | 새 RMSE°C |","|---|---:|---:|---:|"]
    lines += [f"| {k} ({v['split']}) | {v['before']['mae_c']:.4f} | {v['calibrated']['mae_c']:.4f} | {v['calibrated']['rmse_c']:.4f} |" for k,v in results.items()]
    lines += ["","경계 도달: "+json.dumps(bound_hits,ensure_ascii=False),
        "","25W/셀 열제거 상한은 여전히 모델 가정이며 OEM 성능값이 아니다.",
        "탐색 경계·표본/외기온·동질 모델의 한계는 JSON에도 보관한다.",
        "기존 id3_thermal.json을 덮어쓰지 않고 id3_realistic_thermal.json으로 분리했다.",
        f"","실행시간: "+str(round(time.monotonic()-started,2))+"초."]
    (ROOT/"docs/THERMAL_RECALIBRATION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(record,indent=2),flush=True)


if __name__=="__main__":
    if "--export-only" in sys.argv:
        export_reference_predictions()
    else:
        main()
