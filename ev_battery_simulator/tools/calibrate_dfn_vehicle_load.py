"""Fit a small vehicle-demand candidate strictly on source seconds0..6000.

Road load is fixed. Source100ms measured V*I is integrated into1s means before
fitting; interval inertia uses exact endpoint kinetic energy. No DFN voltage,
SOC, parameter or later source value is fitted here. Three models are declared
before fitting; chronological0..4000 fit and4000..6000 development selection
precede the final0..6000 refit. The artifact is a candidate for independent
runtime/holdout validation, not an OEM efficiency or HVAC map.
"""
from __future__ import annotations

import hashlib
from html import escape
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
OUT=ROOT/"outputs/dfn_vehicle_recalibration_20261103/train"
RAW=ROOT/"datasets/id3_reference/Highway_15deg.csv"
MODELS=["constant_efficiency", "speed_dependent_motor_loss", "low_speed_regen_blend"]
BOUNDS=dict(effective_mass_factor=[1.,1.15],drivetrain_efficiency=[.75,.99],
            regen_efficiency=[.5,.98],auxiliary_offset_w=[0.,1500.],
            motor_loss_w_at_100kph=[0.,2000.],regen_full_efficiency_speed_kph=[5.,30.])


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def stats(pred,target):
    p,y=np.asarray(pred),np.asarray(target);e=p-y
    def ek(a):return float(np.sum(a)/3.6e6)
    return dict(n=len(e),rmse_w=float(np.sqrt(np.mean(e*e))),mae_w=float(np.mean(abs(e))),bias_w=float(np.mean(e)),
        measured_net_kwh=ek(y),predicted_net_kwh=ek(p),net_energy_error_kwh=ek(e),
        measured_discharge_kwh=ek(np.maximum(y,0)),predicted_discharge_kwh=ek(np.maximum(p,0)),
        measured_regen_kwh=ek(-np.minimum(y,0)),predicted_regen_kwh=ek(-np.minimum(p,0)),
        net_energy_error_pct=100*float(np.sum(e)/abs(np.sum(y))))


def measured_temperature_conditioned_cooling(raw):
    """Fixed existing jig/cooler, conditioned on measured cell-sensor mean.

    It is not measured compressor power and does not fit thermal coefficients.
    Its preexisting thermal prior used the former0..6162 split, disclosed below.
    A final DFN runtime must be validated independently because its temperature
    prediction replaces the measured conditioning used for this training proxy.
    """
    th=json.loads((ROOT/"calibration/id3_realistic_thermal.json").read_text(encoding="utf-8"))
    policy=json.loads((ROOT/"calibration/operating_policies.json").read_text(encoding="utf-8"))
    columns=[c for c in raw if c.startswith("pack_temp_")]
    cell=raw[columns].where((raw[columns]>=-20)&(raw[columns]<=70)).mean(axis=1).to_numpy()
    if not np.isfinite(cell).all():raise ValueError("Missing TRAIN mean temperature")
    jig=float(cell[0]);gcell=th["cell_jig_w_k"];gair=th["jig_air_w_k"];cj=th["jig_mass_j_k"]
    conductance=th["cooling_conductance_w_k"];setpoint=th["cooling_setpoint_c"];maximum=th["cooling_max_w_per_cell"]
    cooling=[];jigs=[]
    for temperature in cell:
        rejection=float(np.clip(conductance*(jig-setpoint),0,maximum))
        cooling.append(216*rejection/policy["cooling"]["cop"]);jigs.append(jig)
        jig+=.1*(gcell*(float(temperature)-jig)-gair*(jig-15)-rejection)/cj
    return np.asarray(cooling),np.asarray(jigs),th,policy


def prepare():
    header=pd.read_csv(RAW,nrows=0).columns
    columns=[c for c in header if c.startswith("pack_temp_")]+[
        "time","vehicle_speed","hv_battery_current","hv_battery_voltage_x","hv_aux_power","hv_soc",
        "clima_compressor_hv_current","clima_compressor_hv_voltage","power_heatpump","ptc_batt_current",
        "inverter_dc_link_current","inverter_dc_link_voltage","inverter_intermed_current","axle_torque_nominal"]
    # The100ms source has exactly60000 rows before6000s. Later rows are not read.
    raw=pd.read_csv(RAW,nrows=60000,usecols=columns)
    t=(raw.time-raw.time.iloc[0]).to_numpy()/1000
    if len(raw)!=60000 or t[0]!=0 or t[-1]>=6000 or not np.allclose(np.diff(t),.1):
        raise ValueError("Source no longer has the declared frozen100ms TRAIN prefix")
    power=(-raw.hv_battery_current*raw.hv_battery_voltage_x).to_numpy()
    cooling,jigs,th,policy=measured_temperature_conditioned_cooling(raw)
    speed=raw.vehicle_speed.to_numpy()/3.6;aux=raw.hv_aux_power.to_numpy()
    starts=np.arange(0,59990,10); ends=starts+10
    interval=lambda a:np.array([np.trapezoid(a[i:j+1],t[i:j+1]) for i,j in zip(starts,ends)])
    mean_speed=(speed[starts]+speed[ends])/2
    kph=mean_speed*3.6
    terms=dict(t=t[starts],speed=kph,kinetic=.5*1820*(speed[ends]**2-speed[starts]**2),
        road=(110+.855*kph+.02445*kph*kph)*mean_speed,
        aux=interval(aux),cooling=interval(cooling),target=interval(power),endpoint_target=power[ends],
        soc=raw.hv_soc.to_numpy()[ends])
    # No smoother, interpolation or lag consumes values across fit/dev boundary.
    fit=(terms["t"]>=1)&(terms["t"]<3999)
    dev=(terms["t"]>=4001)&(terms["t"]<5998)
    full=(terms["t"]>=1)&(terms["t"]<5998)
    proof=dict(source_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),read_rows=len(raw),
        source_relative_min_s=float(t.min()),source_relative_max_s=float(t.max()),
        source_timestamp_epoch_ms=int(raw.time.iloc[0]),
        epoch_interpreted_utc=str(pd.to_datetime(raw.time.iloc[0],unit="ms",utc=True)),
        original_logger_timezone="not independently established",
        fit_range="0<=t<4000; split-edge intervals excluded",development_range="4000<=t<6000; split-edge intervals excluded",
        final_refit_range="0<=t<6000 only after model selection",new_post6000_measurement_values_used=False,
        applied_time_shift_s=0,models_declared=MODELS,parameter_bounds=BOUNDS,
        selection_rule="simplest; add parameters only for>=2% lower development RMSE, no holdout selection",
        frozen_road_load=dict(mass_kg=1820,f0_n=110,f1_n_per_kph=.855,f2_n_per_kph2=.02445,grade_pct=0),
        thermal_prior_scope="Fixed existing id3_realistic_thermal coefficients were previously fit on source0..6162 and charging data; not re-estimated here. New demand fitting reads only0..6000.",
        cooling_training_conditioning="Existing jig/cooler differential model conditioned on measured TRAIN temperature; not measured HVAC and not final DFN runtime temperature.",
        cooler_counted_once=True,auxiliary_signal_scope="hv_aux_power is observed200..300W in this TRAIN prefix; exact component boundary not established",
        raw_sign="pack power=-hv_battery_current*hv_battery_voltage_x; discharge positive",
        interval_definition="1s trapezoid means from original100ms; inertia=delta kinetic energy/dt; no endpoint-as-mean alias")
    dump(OUT/"sourcesplitproof.json",proof)
    pd.DataFrame(terms).to_csv(OUT/"train_interval_terms.csv",index=False)
    finite=np.isfinite(raw.inverter_dc_link_current)&np.isfinite(raw.inverter_dc_link_voltage)
    inverter=(raw.inverter_dc_link_current[finite]*raw.inverter_dc_link_voltage[finite]).to_numpy()
    bp=power[finite];intermed=(raw.inverter_intermed_current-raw.inverter_dc_link_current).dropna()
    aux_audit=dict(valid_inverter_rows=int(sum(finite)),inverter_current_min=float(raw.inverter_dc_link_current.min()),
        inverter_current_max=float(raw.inverter_dc_link_current.max()),
        inverter_link_power_min_w=float(np.min(inverter)),pack_vs_unsigned_inverter_correlation=float(np.corrcoef(bp,inverter)[0,1]),
        intermed_and_link_current_max_absolute_difference=float(abs(intermed).max()),
        inverter_excluded_from_fit="Reported current is nonnegative even on battery regeneration; sign/component definition unverified, not traction ground truth",
        hv_aux_min_w=float(aux.min()),hv_aux_max_w=float(aux.max()),hv_aux_mean_w=float(aux.mean()),
        compressor_current_max=float(raw.clima_compressor_hv_current.max()),heatpump_power_max=float(raw.power_heatpump.max()),
        battery_ptc_current_max=float(raw.ptc_batt_current.max()),
        uncertainty="Zero compressor/heatpump/PTC channels do not prove that every cooling component is zero or included in hv_aux",
        cooling_proxy_mean_w=float(np.mean(terms["cooling"])),cooling_proxy_max_w=float(np.max(terms["cooling"])),
        cooler_cop=policy["cooling"]["cop"],cooling_prior_sha256=hashlib.sha256((ROOT/"calibration/id3_realistic_thermal.json").read_bytes()).hexdigest())
    dump(OUT/"auxiliary_and_inverter_audit.json",aux_audit)
    return terms,fit,dev,full,proof,aux_audit


def cap_from(t,mask):
    # Training-data lower bound on observed electrical recuperation, rounded up.
    return float(np.ceil(np.max(np.maximum(-(t["target"][mask]-t["aux"][mask]-t["cooling"][mask]),0))/5000)*5000)


def predict(t,p,index,cap):
    mass,drive,regen,extra=p[:4]
    wheel=mass*t["kinetic"]+t["road"]
    loss=p[4]*(t["speed"]/100)**2 if index>0 else 0
    blend=np.minimum(t["speed"]/p[5],1) if index>1 else 1
    return np.where(wheel>=0,wheel/drive,np.maximum(wheel*regen*blend,-cap))+t["aux"]+extra+loss+t["cooling"]


def fit_model(terms,mask,index,cap,start=None):
    keys=list(BOUNDS)[:4]+(["motor_loss_w_at_100kph"] if index>0 else [])+(["regen_full_efficiency_speed_kph"] if index>1 else [])
    lower=[BOUNDS[k][0] for k in keys];upper=[BOUNDS[k][1] for k in keys]
    initial=[1.03,.9,.85,300]+([100] if index>0 else [])+([15] if index>1 else [])
    if start is not None:initial=list(start)
    f=least_squares(lambda p:(predict(terms,p,index,cap)[mask]-terms["target"][mask])/1000,
                    initial,bounds=(lower,upper),loss="soft_l1",f_scale=1,max_nfev=100)
    return f,keys


def render_report(assessment,artifact):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame=pd.read_csv(OUT/"train_power_comparison.csv")
    figure,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for field,label,color in (("measured_mean_pack_power_w","Measured100ms integrated","black"),
                              ("old_predicted_power_w","Previous demand","#a9b4c3"),
                              ("candidate_predicted_power_w","Candidate final TRAIN refit","#16847e")):
        axes[0].plot(frame.timestamp_s,frame[field]/1000,label=label,color=color,linewidth=.7,alpha=.8)
        axes[1].plot(frame.timestamp_s,np.cumsum(frame[field])/3.6e6,label=label,color=color)
    axes[0].set_ylabel("Interval mean power / kW");axes[1].set_ylabel("Cumulative signed energy / kWh")
    axes[1].set_xlabel("Source time / s");axes[0].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2);ax.axvline(4000,color="#cc6600",linestyle="--")
    figure.suptitle("TRAIN-only algebraic demand calibration; not independent DFN validation")
    figure.tight_layout();figure.savefig(OUT/"train_comparison.png",dpi=140);plt.close(figure)
    candidate_rows="".join(f"<tr><td>{escape(x['model'])}</td><td>{x['fit']['rmse_w']/1000:.3f}</td>"
        f"<td>{x['development']['rmse_w']/1000:.3f}</td><td>{x['development']['bias_w']:.1f}</td>"
        f"<td>{x['development']['net_energy_error_pct']:+.2f}%</td></tr>" for x in assessment["candidate_models"])
    old=assessment["existing_model_development"]
    params="".join(f"<li>{escape(k)}: {v:.8g}</li>" for k,v in assessment["final_refit_parameters"].items())
    html=f'''<!doctype html><meta charset="utf-8"><title>실차 TRAIN 차량부하 보정</title>
<style>body{{max-width:1150px;margin:35px auto;font:16px/1.7 Arial,sans-serif;color:#172432}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border:1px solid #bbc8d6}}img{{width:100%}}li{{margin:6px 0}}</style>
<h1>실차 차량부하 보정 후보 · 학습 범위만 사용</h1>
<p>원본100ms 로그0~6000초 안에서만 새 부하 계수를 맞췄습니다. 0~4000초로 맞춘 세 모델을4000~6000초에서 비교한 후, 선택한 단순 모델만0~6000초로 다시 맞췄습니다. 독립 검증 결과는 아직 포함하지 않습니다.</p>
<p>원본은 <a href="https://doi.org/10.1016/j.etran.2022.100167">TUM ID.3 실험 자료</a>이며 SHA로 확인했습니다. 배터리 전압·SOC·DFN 계수는 보정하지 않았습니다. 구간 평균 전력에 끝점 전력을 잘못 비교하는 차이만도 RMSE {assessment['endpoint_vs_interval_mean_target_rmse_w']/1000:.3f}kW였습니다.</p>
<table><tr><th>모델</th><th>학습 RMSE kW</th><th>개발 RMSE kW</th><th>개발 편향 W</th><th>개발 순에너지 오차</th></tr>{candidate_rows}
<tr><td>기존 부하식, 동일 구간평균·냉각 기준</td><td>—</td><td>{old['rmse_w']/1000:.3f}</td><td>{old['bias_w']:.1f}</td><td>{old['net_energy_error_pct']:+.2f}%</td></tr></table>
<p>매개변수가 늘면 개발 RMSE가2%이상 줄어야 채택한다는 규칙으로 <strong>{escape(assessment['selected_model'])}</strong>를 선택했습니다. 회생전력 제한은 기존75kW보다 큰 실측 회생이 학습 범위에 있어, 그 범위의 관측 상한을 올림한 {artifact['max_regen_kw']:.0f}kW로 바꾼 후보입니다. 제조사 정격값은 아닙니다.</p>
<h2>최종 전체 학습 재적합 값</h2><ul>{params}</ul>
<p>회생효율이0.98상한에 닿았습니다. 이 값은 도로조건·제동 분담까지 섞인 유효 계수이며 실제 모터 효율98%를 측정했다는 뜻이 아닙니다. 원래 열 계수는 과거0~6162초 자료에 보정된 고정 사전값을 재사용했습니다. 이번 새 차량부하 적합에서6000초 이후 실측값을 읽거나 선택하지 않은 것과 구분해야 합니다.</p>
<p>보조부하는 관측 HV aux + 비음수 잔차 + 명시 냉각 전기를 각각 한 번 더합니다. HV aux가 어떤 부품을 모두 포함하는지는 확인되지 않았습니다. 냉각 전기는 측정 셀 온도를 넣은 기존 열 모델의 추정이므로, 독립 DFN 실행에서는 실제 모델 온도와 결합해 다시 검증해야 합니다.</p>
<img src="train_comparison.png"><p>위 곡선은 최종 전체 학습 재적합 결과이며 독립 검증 그래프가 아닙니다.</p>
<h2>한계</h2><ul>{''.join('<li>'+escape(x)+'</li>' for x in artifact['limitations'])}</ul>
<p><a href="assessment.json">모든 수치</a> · <a href="sourcesplitproof.json">자료 분리 증명</a> · <a href="auxiliary_and_inverter_audit.json">보조부하·인버터 항목 확인</a> · <a href="control_limitation_flags.json">제어 제한 의심 구간</a> · <a href="candidate.json">고정 후보</a></p>'''
    (OUT/"report.html").write_text(html,encoding="utf-8")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    terms,fit,dev,full,proof,aux_audit=prepare()
    cap=cap_from(terms,fit);candidates=[]
    for index,model in enumerate(MODELS):
        f,keys=fit_model(terms,fit,index,cap)
        pred=predict(terms,f.x,index,cap)
        entry=dict(model=model,index=index,parameters=dict(zip(keys,map(float,f.x))),
            fit=stats(pred[fit],terms["target"][fit]),development=stats(pred[dev],terms["target"][dev]),
            regen_cap_fit_kw=cap/1000,optimization_success=bool(f.success),nfev=int(f.nfev))
        candidates.append(entry)
    chosen=0
    for index in range(1,3):
        if candidates[index]["development"]["rmse_w"] <= .98*candidates[chosen]["development"]["rmse_w"]:
            chosen=index
    final_cap=cap_from(terms,full)
    final,keys=fit_model(terms,full,chosen,final_cap,start=candidates[chosen]["parameters"].values())
    p=dict(zip(keys,map(float,final.x)));pred=predict(terms,final.x,chosen,final_cap)
    legacy=json.loads((ROOT/"calibration/id3_realistic_vehicle.json").read_text(encoding="utf-8"))
    w=terms["kinetic"]+terms["road"]
    old=np.where(w>=0,w/legacy["drivetrain_efficiency"],np.maximum(w*legacy["regen_efficiency"],-legacy["max_regen_kw"]*1000))+terms["aux"]+legacy["auxiliary_offset_w"]+terms["cooling"]
    assessment=dict(source_split=proof,candidate_models=candidates,selected_index=chosen,selected_model=MODELS[chosen],
        complexity_rule="Require>=2% development RMSE improvement for each added-complexity model",holdout_evaluated=False,
        final_refit_parameters=p,final_refit_regen_cap_kw=final_cap/1000,
        final_train=stats(pred[full],terms["target"][full]),
        existing_model_fit=stats(old[fit],terms["target"][fit]),existing_model_development=stats(old[dev],terms["target"][dev]),
        endpoint_vs_interval_mean_target_rmse_w=float(np.sqrt(np.mean((terms["endpoint_target"][full]-terms["target"][full])**2))),
        fitting_model_development_improvement_rmse_pct=100*(1-candidates[chosen]["development"]["rmse_w"]/stats(old[dev],terms["target"][dev])["rmse_w"]),
        measured_regen_beyond_old75kw_intervals=int(sum(terms["target"][full]<-75000)),
        bound_hits=[k for k,v in p.items() if min(abs(v-BOUNDS[k][0]),abs(v-BOUNDS[k][1]))<1e-4],
        auxiliary_audit=aux_audit)
    dump(OUT/"assessment.json",assessment)
    flag_table=pd.DataFrame(dict(timestamp_s=terms["t"],
        high_bms_soc_ge90=terms["soc"]>=90,
        measured_regen_beyond_legacy75kw=terms["target"] < -75000,
        mechanical_braking_without_net_regen=((p["effective_mass_factor"]*terms["kinetic"]+terms["road"]) < -5000)&(terms["target"]>=0),
        measured_regen_with_flat_road_positive_wheel=((p["effective_mass_factor"]*terms["kinetic"]+terms["road"]) > 5000)&(terms["target"] < -5000)))
    flag_table.to_csv(OUT/"control_limitation_flags.csv",index=False)
    dump(OUT/"control_limitation_flags.json",dict(
        count_by_flag={key:int(flag_table[key].sum()) for key in flag_table if key!="timestamp_s"},
        fit_policy="All declared intervals are fitted with robust soft-L1; flags are not hidden or silently relabelled as efficiency measurements",
        interpretation="Braking allocation, CAN timing, unavailable grade/wind or control limits cannot be separated from conversion efficiency with these channels alone",
        eta_regen_at_upper_bound=abs(p["regen_efficiency"]-BOUNDS["regen_efficiency"][1])<1e-5,
        intrinsic_motor_regen_efficiency_identified=False))
    pd.DataFrame(dict(timestamp_s=terms["t"],measured_mean_pack_power_w=terms["target"],
        old_predicted_power_w=old,candidate_predicted_power_w=pred,measured_aux_w=terms["aux"],
        explicit_cooling_proxy_w=terms["cooling"],speed_kph=terms["speed"],
        original_split=np.where(fit,"fit",np.where(dev,"development","edge_excluded")))).to_csv(OUT/"train_power_comparison.csv",index=False)
    artifact=dict(schema_version=1,status="candidate_frozen_for_independent_validation",model_id="id3_interval_power_v1",
        selected_model=MODELS[chosen],mass_kg=1820,road_load_f0_n=110,road_load_f1_n_per_kph=.855,road_load_f2_n_per_kph2=.02445,
        effective_mass_factor=p["effective_mass_factor"],drivetrain_efficiency=p["drivetrain_efficiency"],
        regen_efficiency=p["regen_efficiency"],regen_full_efficiency_speed_kph=p.get("regen_full_efficiency_speed_kph",0.),
        motor_loss_w_at_100kph=p.get("motor_loss_w_at_100kph",0.),auxiliary_offset_w=p["auxiliary_offset_w"],
        max_regen_kw=final_cap/1000,default_measured_component_auxiliary_w=300.,
        auxiliary_default_w=300.+p["auxiliary_offset_w"],
        measured_auxiliary_profile="profile supplies original interval-mean HVaux component only; runtime adds residual once",
        default_auxiliary_scope="300W is TRAIN median at15C with HVAC channel flags0, not an EV average or climate HVAC model",
        cooling_electric_policy="explicit separately computed cooling electricity added once; already included in this training predictor",
        source_sha256=proof["source_sha256"],source_fit_limit_s=6000,selection_fit_end_s=4000,selection_development_end_s=6000,
        source_split_proof="outputs/dfn_vehicle_recalibration_20261103/train/sourcesplitproof.json",
        equations="wheel=massFactor*deltaKE/dt+fixedRoadLoad; positive wheel/etaD; negative max(wheel*etaR*min(v/vfull,1),-cap); add speedLoss+measuredAux+residual+explicitCooler",
        limitations=["Demand candidate only; not a voltage/SOC/DFN or aging fit",
            "No new source measurement at or after6000s entered fitting or model selection",
            "Existing thermal prior was previously fit through6162s; reused fixed, not newly fitted; reported separately from new demand split",
            "Cooling training proxy is conditioned on measured cell temperature; runtime DFN thermal feedback requires independent validation",
            "HVaux component boundary is not fully identified; fitted nonnegative residual is effective demand, not measured device power",
            "Regeneration efficiency includes effective braking allocation and may hit the imposed bound; it is not an identified motor efficiency",
            "Low-speed blend, if selected, is an estimated control policy, not an OEM braking map",
            "Road grade/wind and added payload are unavailable; fixed flat road does not remove that uncertainty",
            "Recuperation power cap is a rounded TRAIN observed electrical lower bound, not OEM rated maximum",
            "Synthetic/default profiles must not add the residual both in profile auxiliary and vehicle auxiliary offset",
            "Independent DFN runtime/holdout validation must accept or reject this candidate before production adoption"])
    artifact["vehicle_overrides"]={
        "mass_kg":1820.,"road_load_f0_n":110.,"road_load_f1_n_per_kph":.855,"road_load_f2_n_per_kph2":.02445,
        "drivetrain_efficiency":artifact["drivetrain_efficiency"],"regen_efficiency":artifact["regen_efficiency"],
        "max_regen_kw":artifact["max_regen_kw"],"auxiliary_offset_w":artifact["auxiliary_offset_w"],
        "auxiliary_power_w":artifact["auxiliary_default_w"],
        "power_model":{"model_id":"id3_interval_power_v1","effective_mass_factor":artifact["effective_mass_factor"],
            "regen_full_efficiency_speed_kph":artifact["regen_full_efficiency_speed_kph"],
            "motor_loss_w_at_100kph":artifact["motor_loss_w_at_100kph"]}}
    dump(ROOT/"calibration/dfn_vehicle_load_candidate.json",artifact)
    dump(OUT/"candidate.json",artifact)
    render_report(assessment,artifact)
    print(json.dumps(dict(selected=MODELS[chosen],parameters=p,cap_kw=final_cap/1000,
        final_train=assessment["final_train"],dev=candidates[chosen]["development"],old_dev=assessment["existing_model_development"],
        endpoint_alias_rmse_w=assessment["endpoint_vs_interval_mean_target_rmse_w"],cooling_proxy_mean_w=aux_audit["cooling_proxy_mean_w"]),indent=2),flush=True)


if __name__=="__main__":main()
