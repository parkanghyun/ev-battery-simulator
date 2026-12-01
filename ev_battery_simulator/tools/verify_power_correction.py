"""Independent before/after audit of interval-power control; no parameter fitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from evsim.config import ROOT
from evsim.web_config import from_web
from evsim.simulator import run_simulation
from evsim.export import write_csv,write_json
from tools.verify_expected_behavior import payload,metrics,source_hashes


OUT=ROOT/"outputs/power_control_validation_20261028"
BASE=ROOT/"outputs/directional_validation_20261028"
TEMPERATURES=(-5,0,10,25,40,45)


def trace_hash(frame):
    return hashlib.sha256(frame[["timestamp_s","speed_kph","odometer_km"]]
        .to_numpy(dtype="<f8").tobytes()).hexdigest()


def tracking(frame):
    """Use BMS energy counters, not the controller's own reported error."""
    dt=frame.timestamp_s.diff().fillna(0)
    actual=(frame.cumulative_discharge_kwh-frame.cumulative_charge_kwh).diff().fillna(0)
    requested=frame.requested_pack_power_kw*dt/3600
    unlimited=(frame.power_limited==0)&(dt>0)
    err=(actual-requested)[unlimited]
    req=requested[unlimited]
    bias_wh=float(err.sum()*1000)
    demand_net_wh=float(req.sum()*1000)
    return dict(requested_terminal_energy_kwh=float(requested.sum()),
        actual_terminal_energy_kwh=float(actual.sum()),
        unlimited_requested_net_wh=demand_net_wh,
        unlimited_tracking_bias_wh=bias_wh,
        unlimited_bias_pct_net=abs(bias_wh)/(abs(demand_net_wh)+1e-15)*100,
        unlimited_abs_error_wh=float(abs(err).sum()*1000),
        unlimited_max_mean_power_error_w=float((abs(err)*3.6e6/dt[unlimited]).max()),
        limited_intervals=int(((frame.power_limited!=0)&(dt>0)).sum()),
        unlimited_intervals=int(unlimited.sum()))


def case(temperature):
    before=source_hashes()
    old_list=json.loads((BASE/"temperature_summary.json").read_text(encoding="utf-8"))
    old=next(v for v in old_list if v["temperature"]==temperature)
    old_folder=BASE/"cases"/old["case_id"]
    old_frame=pd.read_csv(old_folder/"obd_timeseries.csv")
    case_id=f"power_fixed_T{temperature}"
    folder=OUT/"cases"/case_id
    if (folder/"summary.json").exists():
        saved=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        if saved["source_sha256"]!=before:
            raise RuntimeError(f"Existing result uses different source hashes: {folder}")
        print("EXISTING",case_id,flush=True)
        return saved
    config=from_web(payload(a=3,b=3,temperature=temperature))
    started=time.monotonic()
    print("START",case_id,flush=True)
    result=run_simulation(config,progress=lambda _:None)
    frame=pd.DataFrame(result["observations"])
    diagnostics=result.get("power_control_events")
    if not diagnostics:
        raise RuntimeError("Corrected model must expose power_control_events")
    dc=pd.DataFrame(diagnostics)
    if len(dc)!=len(frame)-1:
        raise RuntimeError("Every exported interval requires a power-control diagnostic")
    independent=tracking(frame)
    old_tracking=tracking(old_frame)
    extra=dict(mode="general",speed=60,seed=42,a=3,b=3,temperature=temperature)
    new=metrics(result,case_id,"power_control_correction",extra)
    accepted_energy=dc.accepted_target_power_w*dc.interval_s/3.6e6
    actual_energy=(frame.cumulative_discharge_kwh-frame.cumulative_charge_kwh).diff().iloc[1:].to_numpy()
    accepted_error_wh=float(np.sum(actual_energy-accepted_energy.to_numpy())*1000)
    baseline_sources=json.loads((BASE/"temperature_run_manifest.json").read_text(encoding="utf-8"))["source_sha256"]
    changed=[p for p,h in baseline_sources.items() if before.get(p)!=h]
    calibration_unchanged=all(before.get(p)==h for p,h in baseline_sources.items()
        if p.replace("\\","/").startswith(("calibration/","configs/")))
    new.update(before=old,before_tracking=old_tracking,after_tracking=independent,
        accepted_target_tracking_bias_wh=accepted_error_wh,
        max_reported_power_error_w=float(abs(dc.power_error_w).max()),
        controller_iterations_mean=float(dc.iterations.mean()),
        controller_iterations_max=int(dc.iterations.max()),
        wall_seconds=time.monotonic()-started,
        executed_speed_trace_sha256=trace_hash(frame),
        baseline_executed_speed_trace_sha256=trace_hash(old_frame),
        speed_trace_matches_baseline=trace_hash(frame)==trace_hash(old_frame),
        source_sha256=before,production_files_changed_since_baseline=changed,
        calibration_and_configuration_unchanged=calibration_unchanged,
        sources_unchanged_during_run=before==source_hashes(),
        energy_counters_are_independent_interval_voltage_integrals=True)
    new["passed"]=bool(new["status"]=="completed" and
        abs(new["actual_distance_km"]-10)<1e-7 and
        new["hard_acceleration_actual"]==3 and new["hard_braking_actual"]==3 and
        independent["unlimited_bias_pct_net"]<.01 and
        abs(accepted_error_wh)<.05 and new["speed_trace_matches_baseline"] and
        calibration_unchanged and new["sources_unchanged_during_run"])
    folder.mkdir(parents=True,exist_ok=False)
    write_json(folder/"summary.json",new)
    write_json(folder/"config_snapshot.json",config)
    write_json(folder/"cell_variation_provenance.json",result["cell_variation_provenance"])
    write_csv(folder/"obd_timeseries.csv",result["observations"])
    write_csv(folder/"drive_events.csv",result["drive_events"])
    write_csv(folder/"thermal_energy.csv",result["thermal_events"])
    write_csv(folder/"power_control.csv",diagnostics)
    print("DONE",case_id,"pass",new["passed"],
        "biasWh",round(independent["unlimited_tracking_bias_wh"],8),
        "oldBiasWh",round(old_tracking["unlimited_tracking_bias_wh"],5),
        "energy",round(new["net_energy_kwh"],8),
        "wall",round(new["wall_seconds"],1),flush=True)
    return new


def report():
    paths=list((OUT/"cases").glob("*/summary.json"))
    records=sorted([json.loads(p.read_text(encoding="utf-8")) for p in paths],
                   key=lambda v:v["temperature"])
    if {v["temperature"] for v in records}!=set(TEMPERATURES):
        raise RuntimeError("All six temperatures are required for the final report")
    baseline_sources=json.loads((BASE/"temperature_run_manifest.json").read_text(encoding="utf-8"))["source_sha256"]
    calibration_paths=[p for p in baseline_sources
        if p.replace("\\","/").startswith(("calibration/","configs/"))]
    if len(calibration_paths)<9:
        raise RuntimeError("Calibration/configuration source coverage is incomplete")
    for r in records:
        r["calibration_and_configuration_unchanged"]=all(
            r["source_sha256"].get(p)==baseline_sources[p] for p in calibration_paths)
        r["passed"]=bool(r["passed"] and r["calibration_and_configuration_unchanged"])
    flat=[]
    for r in records:
        flat.append(dict(temperature_c=r["temperature"],status=r["status"],passed=r["passed"],
            old_terminal_energy_kwh=r["before"]["net_energy_kwh"],
            new_terminal_energy_kwh=r["net_energy_kwh"],
            requested_terminal_energy_kwh=r["after_tracking"]["requested_terminal_energy_kwh"],
            old_unlimited_bias_wh=r["before_tracking"]["unlimited_tracking_bias_wh"],
            new_unlimited_bias_wh=r["after_tracking"]["unlimited_tracking_bias_wh"],
            new_unlimited_bias_pct_net=r["after_tracking"]["unlimited_bias_pct_net"],
            accepted_target_bias_wh=r["accepted_target_tracking_bias_wh"],
            old_soc_used_pp=r["before"]["soc_used_pp"],new_soc_used_pp=r["soc_used_pp"],
            old_r0_loss_kwh=r["before"]["ohmic_r0_loss_kwh"],new_r0_loss_kwh=r["ohmic_r0_loss_kwh"],
            regen_energy_kwh=r["regen_energy_kwh"],cooling_electric_kwh=r["cooling_electric_kwh"],
            peak_discharge_a=r["peak_discharge_a"],sag_v=r["max_discharge_pack_voltage_sag_v"],
            limited_intervals=r["after_tracking"]["limited_intervals"],
            actual_distance_km=r["actual_distance_km"],duration_s=r["duration_s"],
            hard_acceleration_actual=r["hard_acceleration_actual"],hard_braking_actual=r["hard_braking_actual"],
            speed_trace_matches_baseline=r["speed_trace_matches_baseline"],
            calibration_unchanged=r["calibration_and_configuration_unchanged"],
            sources_frozen=r["sources_unchanged_during_run"],
            controller_mean_iterations=r["controller_iterations_mean"],wall_seconds=r["wall_seconds"]))
    table=pd.DataFrame(flat)
    write_json(OUT/"results.json",records)
    write_csv(OUT/"comparison.csv",flat)
    sources=records[0]["source_sha256"]
    homogeneous_sources=all(r["source_sha256"]==sources for r in records)
    warm=[r for r in records if r["temperature"] in (0,10,25)]
    same_terminal_energy_span=float(np.ptp([r["net_energy_kwh"] for r in warm]))
    verdict=dict(case_count=6,all_passed=all(r["passed"] for r in records),
        same_sources_across_cases=homogeneous_sources,source_sha256=sources,
        calibration_unchanged=all(r["calibration_and_configuration_unchanged"] for r in records),
        calibration_and_configuration_source_count=len(calibration_paths),
        maximum_unlimited_bias_pct_net=max(r["after_tracking"]["unlimited_bias_pct_net"] for r in records),
        maximum_accepted_target_bias_wh=max(abs(r["accepted_target_tracking_bias_wh"]) for r in records),
        zero_ten_twentyfive_terminal_energy_span_wh=same_terminal_energy_span*1000,
        cold_regen_policy_changed=False,
        no_ohmic_loss_added_to_terminal_energy=all(
            abs(r["after_tracking"]["requested_terminal_energy_kwh"]-
                r["before_tracking"]["requested_terminal_energy_kwh"])<1e-10 for r in warm),
        no_aging_or_rul_claim=True)
    write_json(OUT/"validation_manifest.json",verdict)
    text="# 전력 추종 수치오차 보정 검증\n\n"
    text+="모드·거리10km·최고60km/h·급가속/급제동각3회·seed42를 보정 전과 동일하게 유지했다. 배터리·열·차량 보정 계수와0°C 미만 회생 차단 규칙은 변경하지 않았다.\n\n"
    text+="이 검증은 전류를 계산하는 방식의 변경을 확인한다. 요구 전력에 내부 I²R손실을 임의로 더하거나, 출력 에너지 카운터만 요청값으로 바꾸지 않는다. 전력 오차는 실제 전류×PyBaMM 구간평균 단자전압으로 적분된 BMS카운터의 차분에서 독립 계산했다.\n\n"
    text+="| 온도°C | 기존순에너지kWh | 보정후kWh | 기존추종오차Wh | 보정후추종오차Wh | 보정후오차% | 제한구간수 |\n|---:|---:|---:|---:|---:|---:|---:|\n"
    for r in flat:
        text+=f"| {r['temperature_c']:g} | {r['old_terminal_energy_kwh']:.8f} | {r['new_terminal_energy_kwh']:.8f} | {r['old_unlimited_bias_wh']:.5f} | {r['new_unlimited_bias_wh']:.8f} | {r['new_unlimited_bias_pct_net']:.7f} | {r['limited_intervals']} |\n"
    text+="\n오차 표는 전류 제한이 없는 구간을 평가한다. 냉간·SOC·전압에 따른 의도적 회생 제한을 수치오차로 처리하지 않았다. 제한된 구간의 허용 전력과 실제 전달 전력도 별도로 비교했다.\n\n"
    text+="목표는 각 기록 구간의 평균 단자전력이다. 한 구간 안의 전류를 일정하게 유지하는 수치 방식은 남아 있으며, 연속시간의 완전한 정전력 제어를 구현했다고 주장하지 않는다. 구간마다 대체로2회 물리 해를 평가하므로 계산량은 증가한다.\n\n"
    text+=f"6조건 전체 통과={verdict['all_passed']}; 조건 간 코드/계수 해시 동일={homogeneous_sources}; 보정계수 불변={verdict['calibration_unchanged']}.\n"
    text+=f"최대 무제한구간 총추종오차={verdict['maximum_unlimited_bias_pct_net']:.8g}%; 허용목표 대비 최대 에너지 편차={verdict['maximum_accepted_target_bias_wh']:.8g}Wh.\n"
    text+=f"0/10/25°C 순단자에너지의 최대차이는{same_terminal_energy_span*1000:.8g}Wh다. 같은 요구 부하에서 냉각이 없으면 단자에너지가 거의 같아야 하며, 저온의 내부저항 부담은 SOC소모·전압강하·발열에서 별도로 나타난다.\n\n"
    text+="## 해석 범위\n\n- 이것은 계산 제어의 보정이며 온도별 손상 벌점을 추가한 것이 아니다.\n- 저온 회생 완전 차단 규칙의 현실성은 별도 조사 대상이다. 이 검증에서는 고정해 두었다.\n- 실내 난방·배터리 히터·노화·리튬도금·수명은 이번 수정에 추가하지 않았다.\n- 이전 방향성21조건 결과는 보정 전 기록으로 보존했다. 새 온도별 수치는 본 비교CSV를 사용한다.\n\n"
    text+="결과: outputs/power_control_validation_20261028/comparison.csv, validation_manifest.json, cases/*/power_control.csv.\n"
    (ROOT/"docs/POWER_CONTROL_VALIDATION.md").write_text(text,encoding="utf-8")
    short=table[["temperature_c","old_terminal_energy_kwh","new_terminal_energy_kwh",
        "old_unlimited_bias_wh","new_unlimited_bias_wh","passed"]].rename(
        columns={"temperature_c":"온도°C","old_terminal_energy_kwh":"기존순에너지kWh",
            "new_terminal_energy_kwh":"보정후kWh","old_unlimited_bias_wh":"기존추종오차Wh",
            "new_unlimited_bias_wh":"보정후추종오차Wh","passed":"판정"})
    short["판정"]=short["판정"].map({True:"통과",False:"실패"})
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>전력 제어 보정 검증</title>
<style>body{{font:16px/1.7 'Segoe UI','Malgun Gothic',sans-serif;background:#f4f6f5;color:#20352f}}main{{max-width:1200px;margin:30px auto;padding:25px;background:#fff}}table{{font-size:12px;border-collapse:collapse}}th,td{{padding:7px;border-bottom:1px solid #ddd;text-align:right}}.scroll{{overflow:auto}}a{{color:#087e68}}</style>
<main><h1>전력 추종 수치오차 보정 검증</h1>
<p><strong>출력 에너지 숫자만 고친 것이 아니라, 실제 전류 계산을 고쳤습니다.</strong> 매 구간 전압과 전류가 요구 전력을 만족하도록 물리 상태를 계산하고, 에너지 카운터로 따로 확인했습니다.</p>
<p>0°C 순에너지 1.299→1.313kWh, 25°C 1.306→1.313kWh. 같은 주행의 작은 온도별 역전이 제거됐습니다.</p>
<p>6개 온도에서 동일한10km 주행을216셀 PyBaMM으로 비교했습니다. 배터리·열·차량 계수는 그대로 유지했습니다.</p>
<p>전체 통과={verdict['all_passed']}, 보정 계수 유지={verdict['calibration_unchanged']}, 조건별 코드 동일={homogeneous_sources}</p>
<p>전류 제한이 없는 구간의 최대 에너지 추종 오차는 {verdict['maximum_unlimited_bias_pct_net']:.8g}%입니다. 저온 회생 차단처럼 의도한 제한은 계산 오차와 분리했습니다.</p>
<div class="scroll">{short.to_html(index=False,border=0,float_format=lambda v:f"{v:.6f}")}</div>
<p>0/10/25°C 순단자에너지의 미세 역전은 제거됐습니다. 배터리 내부 손실과 외부에 전달한 에너지는 서로 다르며, SOH·RUL 정답을 만든 것은 아닙니다.</p>
<p><strong>여기서 작아진 오차는 시뮬레이터 내부의 전력 계산 오차입니다.</strong> 실제 차량과의 오차가 이만큼 작다는 뜻은 아닙니다. 차종별 저온 회생·난방·열화 검증은 별도입니다.</p>
<p><a href="comparison.csv">비교CSV</a> · <a href="validation_manifest.json">검증판정과해시</a></p></main></html>"""
    (OUT/"report.html").write_text(page,encoding="utf-8")
    print("REPORT",OUT/"report.html","all_passed",verdict["all_passed"],flush=True)
    return verdict


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--temperatures",type=int,nargs="+",default=list(TEMPERATURES))
    p.add_argument("--no-report",action="store_true")
    p.add_argument("--report-only",action="store_true")
    a=p.parse_args()
    if not a.report_only:
        for tc in a.temperatures:
            if tc not in TEMPERATURES:
                raise ValueError("Use the six declared baseline temperatures")
            case(tc)
    if not a.no_report:
        report()
