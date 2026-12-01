"""Read-only TRAIN channel/energy-boundary audit; no fit or holdout reads."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/dfn_voltage_soc_regen_20261104/regen_train"
PAPER="https://www.hub-edrive.de/fileadmin/media/Publikation/Quantifying_the_state_of_the_art_of_electric_powertrains_in_battery_electric_vehicles__Range__efficiency__and_lifetime_from_component_to_system_level_of_the_Volkswagen_ID.3.pdf"


def main():
    columns=["time","hv_battery_current","hv_battery_voltage_x","vehicle_speed","hv_aux_power",
        "axle_torque_nominal","engine_rpm","inverter_dc_link_current","inverter_intermed_current",
        "inverter_dc_link_voltage","clima_compressor_hv_current","clima_compressor_hv_voltage",
        "power_heatpump","ptc_batt_current"]
    raw_path=ROOT/"datasets/id3_reference/Highway_15deg.csv"
    f=pd.read_csv(raw_path,nrows=60000,usecols=columns)
    t=(f.time.to_numpy(float)-float(f.time.iloc[0]))/1000
    assert len(f)==60000 and t[-1]<6000 and np.allclose(np.diff(t),.1)
    p=-f.hv_battery_current.to_numpy()*f.hv_battery_voltage_x.to_numpy()
    nominal=f.axle_torque_nominal.to_numpy()*f.engine_rpm.to_numpy()*np.pi/30
    inverter=f.inverter_dc_link_current.to_numpy()*f.inverter_dc_link_voltage.to_numpy()
    ii=np.arange(0,59990,10);indices=ii[:,None]+np.arange(11)
    avg=lambda a:np.trapezoid(np.asarray(a)[indices],dx=.1,axis=1)
    energy=lambda a:dict(discharge_kwh=float(np.maximum(a,0).sum()/3.6e6),
        regen_kwh=float(np.maximum(-a,0).sum()/3.6e6),net_kwh=float(np.sum(a)/3.6e6))
    previous=pd.read_csv(OUT/"train_interval_diagnosis.csv")
    assert np.array_equal(previous.timestamp_start_s.to_numpy(),t[ii])
    pp=avg(p);tn=avg(nominal);wheel=previous.wheel_power_flat_w.to_numpy()
    braking=tn<-5000
    apparent=-(pp[braking]-avg(f.hv_aux_power.to_numpy())[braking])/(-tn[braking])
    stats={}
    for name in columns[1:]:
        a=f[name].dropna()
        stats[name]=dict(valid_rows=len(a),minimum=float(a.min()),median=float(a.median()),maximum=float(a.max()),negative_rows=int((a<0).sum()))
    current_measured=f.hv_battery_current.to_numpy();r=(current_measured>5)&np.isfinite(inverter)
    inv_valid=np.isfinite(inverter)
    delay=[]
    mask=(t>=1)&(t<3999)
    for lag in [-.5,-.2,-.1,0,.1,.2,.5]:
        shifted=np.interp(t[mask]+lag,t,nominal)
        delay.append(dict(nominal_product_shift_s=lag,correlation=float(np.corrcoef(p[mask],shifted)[0,1])))
    variants=[]
    v=f.vehicle_speed.to_numpy()/3.6;v0=v[ii];v1=v[ii+10];vm=(v0+v1)/2
    aux=previous.measured_aux_w.to_numpy()+373.79275201038314+previous.fixed_cooling_proxy_w.to_numpy()
    for label,mass,factor,f0,f1,f2 in [
        ("current",1820,1.0016473126195127,110,.855,.02445),
        ("paper2022_energy_analysis_inertia_assumption_only",1970,1.03,110,.855,.02445),
        ("paper2022_measured_full_road_force_only",1820,1.0016473126195127,121.7,4.62/3.6,.275/12.96),
        ("paper2022_inertia_assumption_and_measured_road_force",1970,1.03,121.7,4.62/3.6,.275/12.96)]:
        w=.5*mass*factor*(v1*v1-v0*v0)+(f0+f1*vm*3.6+f2*(vm*3.6)**2)*vm
        requested=np.where(w>=0,w/.8660375148186258,np.maximum(w*.98,-110000))+aux
        variants.append(dict(label=label,mass_kg=mass,rotational_inertia_factor=factor,
            effective_inertial_mass_kg=mass*factor,road_force_kph_coefficients=[f0,f1,f2],
            mechanical_wheel_energy=energy(w),unchanged_efficiency_requested_energy=energy(requested)))
    values=dict(status="read_only_diagnosis_no_fit",source_rows_read=60000,source_relative_last_s=float(t[-1]),
        source_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),holdout_values_read=False,
        production_modified=False,channel_stats=stats,
        torque_times_rpm_unverified_proxy=dict(expression="axle_torque_nominal*engine_rpm*2*pi/60",
            shaft_boundary="Original2022 Eq7 uses motor torque and motor speed; CSV nominal label to actual torque UDS ID mapping is not supplied by CSV header alone",
            not_a_direct_torque_sensor_truth=True,raw_correlation_with_signed_pack_power=float(np.corrcoef(p,nominal)[0,1]),
            one_second_energy=energy(tn),current_flat_wheel_energy=energy(wheel),
            apparent_regen_ratio_percentiles_5_50_95=[float(v) for v in np.percentile(apparent,[5,50,95])],
            ratio_definition="-(packPower-measuredAux)/(-nominalTorqueTimesRPM); contains component-boundary uncertainty, no efficiency fit",
            raw_battery_regen_rows=int(np.sum(p<0)),negative_nominal_torque_during_battery_regen=int(np.sum((p<0)&(f.axle_torque_nominal<0)))),
        inverter=dict(common_valid_rows=int(inv_valid.sum()),negative_link_current_rows=int(np.sum(f.inverter_dc_link_current<0)),
            maximum_duplicate_current_difference_a=float(abs(f.inverter_dc_link_current-f.inverter_intermed_current).max()),
            measured_regen_over5a_rows=int(np.sum(current_measured>5)),
            link_current_during_regen_median_a=float(f.loc[r,"inverter_dc_link_current"].median()),
            link_current_during_regen_p95_a=float(f.loc[r,"inverter_dc_link_current"].quantile(.95)),
            signed_dc_power_ground_truth_usable=False,
            reason="Both current columns duplicate one nonnegative signal; they do not encode observed signed regenerative battery current. Do not add them or invent their signs."),
        no_latency_correction=dict(applied_shift_s=0,diagnostic_only_fixed_lags=delay,
            interpretation="Sequential CAN acquisition, component losses and channel boundary are confounded; these correlations do not identify a physical sensor delay."),
        pure_external_physics_sensitivity_not_selected=variants,
        conclusion="Existing channels support additional causal diagnosis and an externally sourced mechanics candidate, not a unique12.9percent correction. Correctly defined motor/shaft load, dynamometer equivalent inertia and auxiliaries must be distinguished. No blanket regen multiplier or eta>1 is justified.")
    (OUT/"channel_balance_diagnosis.json").write_text(json.dumps(values,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    pd.DataFrame(dict(timestamp_start_s=t[ii],measured_mean_pack_power_w=pp,
        unverified_nominal_torque_rpm_proxy_w=tn,current_flat_wheel_power_w=wheel,
        measured_auxiliary_mean_w=avg(f.hv_aux_power.to_numpy()),
        inverter_unsigned_mean_w_not_regen_truth=avg(inverter))).to_csv(OUT/"channel_interval_balance.csv",index=False)
    receipt=dict(status="primary_source_mechanics_receipt_not_a_parameter_adoption",
        original_paper=dict(doi="10.1016/j.etran.2022.100167",url=PAPER,
            measured_unloaded_mass=dict(pdf_page=3,section="2.1",mass_kg=1820,scope="실차 무적재 질량 실측; Highway 측정 때의 전체 적재·관성 설정을 직접 명시한 값은 아님"),
            measured_road_force=dict(pdf_page=6,section="2.4.6",equation=2,coefficients_mps=[121.7,4.62,.275],
                source_kind="실제 coast-down 회귀 결과",runtime_kph_coefficients=[121.7,4.62/3.6,.275/12.96]),
            kinetic_energy_assumptions=dict(pdf_page=15,section="4.6",equation=9,
                rotational_factor=1.03,driver_passenger_mass_kg=150,source_kind="저자의 에너지 손실 분해 가정; 실측 적재질량 또는 dyno 관성설정 확인값 아님",
                candidate_mass_kg=1970,candidate_inertial_mass_kg=2029.1,
                verbatim_under25words="For Ekin, a rotational inertia factor of 1.03 and a driver and passenger mass of 150 kg is assumed."),
            motor_power_boundary=dict(pdf_page=15,equation=7,interpretation="모터 토크×모터 각속도; 배터리 전력에서 보조전력을 뺀 인버터 입력과 비교. 냉각 압축기도 보조전력에 포함"),
            torque_uncertainty=dict(pdf_page=16,interpretation="OBD 토크는 직접 센서 실측보다 다른 차량 센서에서 계산한 값일 수 있음을 원저자가 경고"),
            actual_signal_table=dict(pdf_page=20,table="B",torque_uds_id="0x033B",torque_label="Axle actual torque",torque_unit="Nm",
                rotations_uds_id="0x3DF8",rotations_unit="1/min",auxiliary_uds_id="0x0364",auxiliary_unit="W"),
            dynamometer_scope=dict(pdf_pages=[6,20],interpretation="공도 속도루트를 평지 dyno에 재현,15/30C 실내HVAC OFF.54.1/3.48/.295는 차량 자체저항을 고려해 조정한 dyno 인가부하이므로 전체 도로저항으로 직접 대입하지 말 것")),
        followup_paper=dict(doi="10.18178/ijeetc.13.6.494-502",url="https://www.ijeetc.com/vol13/IJEETC-V13N6-494.pdf",pdf_page=2,
            different_test_mass_kg=1937.5,rotating_equivalent_mass_kg=78.82,total2016p3_not_transferred=True),
        decision="1970kg/1.03과 실측도로저항은 원논문 가정을 명시한 독립 후보로 비교할 근거가 있다. 현재η/aux와 묶인 기존회귀값에 바로 덮어써 정확도가 입증됐다고 하면 안 된다. TRAIN 재적합과 새 미열람 구간 검증이 필요하며 기존7창 결과는 보존한다.")
    (OUT/"paper_mechanics_receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"out":str(OUT),"source_rows":60000,"physical_candidates_only":len(variants),
        "nominal_proxy_energy":energy(tn),"current_wheel_energy":energy(wheel)},indent=2))


if __name__=="__main__":main()
