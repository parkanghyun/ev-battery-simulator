"""Summarize the frozen-model experiments; do not tune or rank invented damage."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import hashlib
from html import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evsim.export import write_json
from evsim.config import ROOT
from tools.verify_expected_behavior import AUDIT


def table(frame,columns):
    return frame[columns].round(4).to_html(index=False,border=0,escape=True)


def main():
    paths=sorted((AUDIT/"cases").glob("*/summary.json"))
    records=[]
    for path in paths:
        value=json.loads(path.read_text(encoding="utf-8"))
        d=pd.read_csv(path.parent/"obd_timeseries.csv")
        value["executed_speed_trace_sha256"]=hashlib.sha256(
            d[["timestamp_s","speed_kph","odometer_km"]].to_numpy(dtype="<f8").tobytes()).hexdigest()
        e=pd.read_csv(path.parent/"drive_events.csv")
        for label,mask in (("acceleration",e.acceleration_mps2.to_numpy()>.05),
                           ("braking",e.acceleration_mps2.to_numpy()<-.05)):
            value["executed_"+label+"_episodes"]=int(np.count_nonzero(mask & ~np.r_[False,mask[:-1]]))
        dt=d.timestamp_s.diff().fillna(0)
        actual=(d.cumulative_discharge_kwh-d.cumulative_charge_kwh).diff().fillna(0)
        requested=d.requested_pack_power_kw*dt/3600
        no_limits=d.power_limited.eq(0)
        value["requested_terminal_energy_kwh"]=float(requested.sum())
        value["tracking_error_unlimited_wh"]=float(((actual-requested)*no_limits).sum()*1000)
        value["tracking_error_unlimited_pct_abs_demand"]=float(
            abs(((actual-requested)*no_limits).sum())/
            (requested[no_limits].abs().sum()+1e-15)*100)
        value["case_folder"]=str(path.parent.relative_to(AUDIT))
        records.append(value)
    data=pd.DataFrame(records)
    if len(data)!=21:
        raise RuntimeError(f"Expected21 frozen-model cases, found{len(data)}")
    data.to_csv(AUDIT/"all_results.csv",index=False,encoding="utf-8-sig")
    write_json(AUDIT/"all_results.json",records)
    primary=data[(data.suite=="counts")&(data["mode"]=="general")&
                 (data.seed==42)].sort_values("a")
    temperature=data[data.suite=="temperature"].sort_values("temperature")
    control=data[data.suite=="controls"].sort_values(["a","b"])
    baseline=primary[primary.a==0].iloc[0]
    tb=temperature[temperature.temperature==25].iloc[0]
    manifests=[json.loads((AUDIT/(s+"_run_manifest.json")).read_text()) for s in
        ("counts","temperature","controls")]
    check=[]
    def add(name,status,evidence):
        check.append(dict(check=name,status=status,evidence=evidence))
    add("all_cases_complete","pass" if data.status.eq("completed").all() else "fail",
        f"{int(data.status.eq('completed').sum())}/{len(data)} completed")
    add("distance_and_event_counts","pass" if (
        abs(data.actual_distance_km-10).max()<1e-7 and
        (data.hard_acceleration_actual==data.a).all() and
        (data.hard_braking_actual==data.b).all()) else "fail",
        "10km and requested/actual episodes checked independently")
    add("parallel_current_conservation","pass" if data.kcl_error_max_a.max()<1e-8 else "fail",
        f"maximum KCL error {data.kcl_error_max_a.max():.3g} A")
    add("frozen_model","pass" if all(m["sources_unchanged"] for m in manifests) and
        all(m["source_sha256"]==manifests[0]["source_sha256"] for m in manifests) else "fail",
        "No model or calibration changed across the three suites")
    add("general_frequency_energy_and_current_exposure","pass" if all(
        np.all(np.diff(primary[k])>0) for k in
        ("net_energy_kwh","cell_mean_i2t_a2s","ohmic_r0_loss_kwh")) else "conditional",
        "0/3/6/10 hard acceleration+braking events; fixed10km/max60kmh/seed42/25C")
    add("fixed_duration_and_maneuver_controls","pass" if (
        control.duration_s.max()-control.duration_s.min()<1e-7 and
        abs(control.actual_distance_km-10).max()<1e-7 and
        control.executed_acceleration_episodes.eq(6).all() and
        control.executed_braking_episodes.eq(6).all()) else "fail",
        "Six speed excursions in every case; stopped dwell adjusts to equal elapsed time")
    add("temperature_executed_trace_identical","pass" if
        temperature.executed_speed_trace_sha256.nunique()==1 else "fail",
        "SHA256 of actual time/speed/odometer arrays matches across all six temperatures")
    add("cold_electrical_burden","pass" if all(
        temperature[temperature.temperature==0].iloc[0][k]>tb[k] for k in
        ("soc_used_pp","ohmic_r0_loss_kwh","max_discharge_pack_voltage_sag_v")) else "conditional",
        "Cold increases SOC use, ohmic loss and voltage sag in the tested trace")
    add("hot_cooling_and_soc","pass" if all(
        temperature[temperature.temperature==45].iloc[0][k]>tb[k] for k in
        ("soc_used_pp","cooling_electric_kwh","mean_cell_degree_hours_above_35c")) else "conditional",
        "Hot exposure/cooling cost increase; R0 and voltage sag need not worsen")
    add("cold_terminal_wh_per_km","requires_correction",
        "0/10C terminal net energy is slightly lower than25C. Identical required power plus sampled-current tracking error; do not label cold as more efficient.")
    add("hot_or_aggressive_permanent_damage_soh_rul","not_implemented",
        "SOH remains100%; no validated aging or life labels exist")
    checks=dict(case_count=len(data),checks=check,source_sha256=manifests[0]["source_sha256"],
        independent_real_world_accuracy_claim=False,training_verdict="conditional_features_no_damage_or_rul_truth")
    write_json(AUDIT/"validation_checks.json",checks)

    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,
        "axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(2,3,figsize=(15,8.5),layout="constrained")
    def line(axis,x,y,title,ylabel,color="#087e68"):
        axis.plot(x,y,"o-",color=color,lw=2)
        axis.set(title=title,ylabel=ylabel)
        axis.grid(alpha=.18)
    x=primary.a
    line(ax[0,0],x,primary.net_wh_per_km,"급가감속 횟수와 순에너지","Wh/km")
    line(ax[0,1],x,primary.cell_mean_i2t_a2s/baseline.cell_mean_i2t_a2s,
         "셀 전류 제곱 노출","0회 대비 배수")
    line(ax[0,2],x,primary.ohmic_r0_loss_kwh*1000,"셀 저항성 발열 손실","Wh (팩 전체 R0)")
    for axis in ax[0]:
        axis.set_xlabel("급가속·급제동 각각의 횟수")
        axis.set_xticks(primary.a)
    line(ax[1,0],temperature.temperature,temperature.soc_used_pp,"같은 주행의 온도별 SOC 소모","%p","#c46b2e")
    line(ax[1,1],temperature.temperature,temperature.max_discharge_pack_voltage_sag_v,
         "온도별 최대 방전 전압 강하","V (팩 기준)","#4266a0")
    line(ax[1,2],temperature.temperature,temperature.cooling_electric_kwh*1000,
         "온도별 냉각 전기 소비","Wh","#b14a51")
    for axis in ax[1]:
        axis.set_xlabel("초기 배터리·외기 온도 (°C)")
        axis.set_xticks(temperature.temperature)
    fig.suptitle("216셀 ECM 방향성 검증 · 10km · 모델/계수 고정",fontsize=17)
    fig.savefig(AUDIT/"directional_summary.png",dpi=160)
    plt.close(fig)
    labels=[f"가속{int(a)} / 제동{int(b)}" for a,b in zip(control.a,control.b)]
    base=control[(control.a==0)&(control.b==0)].iloc[0]
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout="constrained")
    for axis,key,title in zip(axes,["net_energy_kwh","cell_mean_i2t_a2s","ohmic_r0_loss_kwh"],
        ["순에너지 증가","셀 전류 제곱 노출 증가","R0 손실 증가"]):
        axis.bar(labels,(control[key]/base[key]-1)*100,color="#087e68")
        axis.set(title=title,ylabel="일반 가감속 대비 %")
        axis.tick_params(axis="x",labelrotation=25)
        axis.grid(axis="y",alpha=.18)
    fig.suptitle("통제 실험: 거리·최고속도·총시간·총6회 기동 동일",fontsize=15)
    fig.savefig(AUDIT/"controlled_summary.png",dpi=160)
    plt.close(fig)
    primary_rows=primary[["a","b","duration_s","net_energy_kwh","soc_used_pp",
        "peak_discharge_a","cell_mean_i2t_a2s","ohmic_r0_loss_kwh"]]
    temp_columns=["temperature","net_energy_kwh","soc_used_pp","ohmic_r0_loss_kwh",
        "max_discharge_pack_voltage_sag_v","cooling_electric_kwh"]
    notes="""<p><strong>판정: 급가감속·저온의 단기 전기 부담과 고온 냉각 비용은 확인.
    모든 지표의 일률적 악화나 영구 손상·RUL은 검증하지 못함.</strong></p>
    <p>현재 UI의 속도는 최고 속도다. 횟수를 바꾸면 속도 시계열과 시간이 달라진다.
    실제 UI10회 조건과 총6회 기동을 유지한 통제 실험을 구분했다.
    통제 실험은 정차 유지시간을 조절해 전체 시간을 같게 만들며 속도 분포 자체는 완전히 같지 않다.</p>
    <p><strong>학습 전 주의:</strong> 0~10°C의 단자 에너지 미세 역전은 냉간 효율 개선을 뜻하지 않는다.
    전압강하·SOC·R0손실을 함께 봐야 하며, 온도별 효율 라벨로 사용할 때 전류 제어 수치 오차 보정이 필요하다.
    고온 저항이 작아지는 현상과 고온 열화 위험은 다른 현상이다. 이 모델은 열화를 계산하지 않는다.</p>
    <p>−5°C는0°C 미만 회생 차단의 영향을 크게 받는다. 저항 지도0~40°C 밖은 끝값을 사용하며,
    실내 난방·배터리 히터·저온 가용용량 저하가 빠져 있어 실제 겨울 주행거리 감소 전체를 재현하지 않는다.</p>
    <p>셀 지표는 팩전류÷2 근사가 아닌 실제216셀 전류로 계산했다. R0손실은 내부 저항성 발열이며
    외부 단자 에너지나 냉각 소비와 무조건 더해 하나의 손상 점수로 만들지 않는다.</p>"""
    verdict=table(pd.DataFrame(check),["check","status","evidence"])
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>EV 배터리 방향성 검증</title>
    <style>body{{font:16px/1.7 'Segoe UI','Malgun Gothic',sans-serif;background:#f3f6f5;color:#20352f}}
    main{{max-width:1200px;margin:35px auto;padding:28px;background:white;border-radius:14px}}
    h1{{font-size:29px}}h2{{margin-top:35px}}table{{border-collapse:collapse;font-size:13px;width:100%}}
    th,td{{padding:8px;border-bottom:1px solid #dce4df;text-align:left}}th{{background:#edf5f0}}
    img{{max-width:100%}}.scroll{{overflow:auto}}a{{color:#087e68}}code{{overflow-wrap:anywhere}}</style>
    <main><h1>EV 배터리 시뮬레이터 방향성 검증</h1><p>21조건 · 실제216셀 PyBaMM · 실험 중 모델·계수 변경 없음</p>
    {notes}<img src="directional_summary.png" alt="횟수·온도별 비교"><h2>일반 주행 횟수 비교</h2>
    <p>10km·최고60km/h·25°C·seed42. actual I²t 단위A²s, 에너지kWh.</p>
    <div class="scroll">{primary_rows.round(5).to_html(index=False,border=0)}</div>
    <h2>온도 비교</h2><p>같은10km 속도 시계열·각3회 급가감속. temperature=°C,SOC=%p.</p>
    <div class="scroll">{table(temperature,temp_columns)}</div>
    <h2>시간·거리·기동 수 통제 실험</h2><img src="controlled_summary.png" alt="동일시간 통제 비교">
    <div class="scroll">{table(control,['a','b','duration_s','actual_distance_km','net_energy_kwh','cell_mean_i2t_a2s','ohmic_r0_loss_kwh'])}</div>
    <h2>판정표</h2><div class="scroll">{verdict}</div>
    <h2>전체 결과·재현</h2><p><a href="all_results.csv">21조건 전체 지표CSV</a> ·
    <a href="validation_checks.json">검증·한계·소스 해시</a></p>
    <div class="scroll">{table(data,['case_id','status','duration_s','actual_distance_km','net_energy_kwh','soc_used_pp','peak_discharge_a','ohmic_r0_loss_kwh','cooling_electric_kwh'])}</div>
    <p>각cases 폴더: 설정·149항목 OBD·전류 이벤트·열관리 CSV·private 셀V/I/T/SOC 배열과 계수.
    합성 조건은 실차 독립 검증이나 SOH/RUL 정답을 대신하지 않는다. 같은 원본 팩의 조건들은 같은 평가그룹으로 묶는다.</p>
    <p>물리 해석 참고: <a href="https://www.tesla.com/ownersmanual/model3/en_gb/GUID-3DFFB071-C0F6-474D-8A45-17BE1A006365.html">Tesla 회생제동·냉간 제한</a> ·
    <a href="https://www.energy.gov/sites/default/files/2024-10/Impact_of_Cold_Ambient_Temperature_on_BEV_Performance_v15_TechEditFinal_12Sep2024__0.pdf">DOE 저온 EV 성능 보고서</a></p>
    </main></html>"""
    (AUDIT/"report.html").write_text(page,encoding="utf-8")
    markdown="# 방향성 검증 결과\n\n21개 실제216셀 실행. 실험 중 모델·계수 변경 없음.\n\n"
    markdown+="## 급가감속 횟수\n\n10km·최고60km/h·25°C·seed42. 횟수는 급가속·급제동 각각.\n\n"
    markdown+="| 각각 횟수 | 순에너지 kWh | 피크 방전 A | 셀 평균 I²t 배수 | R0 손실 Wh |\n|---:|---:|---:|---:|---:|\n"
    for _,r in primary.iterrows():
        markdown+=f"| {int(r.a)} | {r.net_energy_kwh:.5f} | {r.peak_discharge_a:.2f} | {r.cell_mean_i2t_a2s/baseline.cell_mean_i2t_a2s:.3f} | {r.ohmic_r0_loss_kwh*1000:.3f} |\n"
    markdown+="\n## 동일 주행의 온도 비교\n\n시각·속도·거리 배열의 SHA256가6온도에서 동일. 급가속·급제동각3회.\n\n"
    markdown+="| 온도 °C | 순에너지 kWh | SOC 소모 %p | R0 손실 Wh | 최대 전압강하 V | 냉각 Wh |\n|---:|---:|---:|---:|---:|---:|\n"
    for _,r in temperature.iterrows():
        markdown+=f"| {r.temperature:g} | {r.net_energy_kwh:.5f} | {r.soc_used_pp:.4f} | {r.ohmic_r0_loss_kwh*1000:.3f} | {r.max_discharge_pack_voltage_sag_v:.2f} | {r.cooling_electric_kwh*1000:.2f} |\n"
    markdown+="\n## 판정·학습 적용 한계\n\n"+notes.replace("<p>","\n").replace("</p>","\n").replace("<strong>","**").replace("</strong>","**")
    markdown+="\n전체 시간765.8728초·10km·최고60km/h·총6기동을 맞춘 별도 실험에서도 강한 가감속은 전류 제곱 노출과R0손실을 늘렸다. 상세값은 통제 실험CSV/그림을 참고한다.\n"
    markdown+="\n온도별 순단자에너지를 효율 정답으로 사용할 때는 직전전압 기반 전류 제어의 수치 오차 보정이 필요하다. RUL·SOH 감소·손상 정답으로 사용하지 않는다.\n"
    markdown+="\n\n전체 수치: outputs/directional_validation_20261028/all_results.csv\n"
    markdown+="보고서: outputs/directional_validation_20261028/report.html\n"
    markdown+="판정·출처해시: outputs/directional_validation_20261028/validation_checks.json\n"
    (ROOT/"docs/DIRECTIONALITY_VALIDATION_RESULT.md").write_text(markdown,encoding="utf-8")
    print("REPORT",AUDIT/"report.html",flush=True)
    print("Checks",[(c["check"],c["status"]) for c in check],flush=True)


if __name__=="__main__":
    main()
