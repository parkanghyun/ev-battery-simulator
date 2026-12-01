"""Render the isolated DFN evidence in Korean without rerunning battery physics.

Final outputs are refused until all twelve planned matrix summaries are present.
Numerical consistency is reported separately from measured vehicle accuracy;
there is deliberately no invented realism pass/fail tolerance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import hashlib
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
EXPECTED=("matched_smooth","matched_hard","ui_urban_smooth","ui_urban_hard",
          "ui_highway_100","ui_cold_minus5","ui_hot_45","ui_low_soc20",
          "ui_high_soc90","charge_warm","charge_cold","charge_high_soc")
LABELS={"matched_smooth":"동일 조건 · 완만한 속도 변화","matched_hard":"동일 조건 · 큰 속도 변화",
        "ui_urban_smooth":"UI 도심 · 급가감속 0/0회","ui_urban_hard":"UI 도심 · 급가감속 2/2회",
        "ui_highway_100":"UI 고속도로 · 최고 100km/h","ui_cold_minus5":"UI 저온 -5°C",
        "ui_hot_45":"UI 고온 45°C","ui_low_soc20":"UI 초기 SOC 20%","ui_high_soc90":"UI 초기 SOC 90%",
        "charge_warm":"충전 · 20°C / SOC 60%","charge_cold":"충전 · -5°C / SOC 60%",
        "charge_high_soc":"충전 · 20°C / SOC 90%"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fmt(value,digits=2,sign=False):
    if value is None:return "—"
    if not isinstance(value,(int,float)):return escape(str(value))
    if not math.isfinite(value):return "계산 불가"
    return f"{value:+,.{digits}f}" if sign else f"{value:,.{digits}f}"


def table(headers,rows):
    head="".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body="".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def ratio_change(a,b):
    return 100*(b/a-1) if isinstance(a,(float,int)) and a else None


def svg_bars(title,labels,values,unit):
    maximum=max(values) if values else 1
    maximum=maximum if maximum>0 else 1
    bars=[]
    for index,(label,value) in enumerate(zip(labels,values)):
        y=48+index*48;width=240*value/maximum
        bars.append(f'<text x="14" y="{y+15}" class="chart-label">{escape(label)}</text>'
                    f'<rect x="116" y="{y}" width="{max(0,width):.3f}" height="24" rx="4" fill="{("#4f8cff","#ffaf67")[index%2]}"/>'
                    f'<text x="{124+width:.3f}" y="{y+17}" class="chart-value">{fmt(value)} {escape(unit)}</text>')
    return f'<svg viewBox="0 0 490 158" role="img" aria-label="{escape(title)}"><text x="14" y="24" class="chart-title">{escape(title)}</text>{"".join(bars)}</svg>'


def local_link(path,base,label):
    relative=path.relative_to(base).as_posix()
    return f'<a href="{escape(relative,quote=True)}">{escape(label)}</a>'


def urls(value):
    if isinstance(value,dict):
        return set().union(*(urls(v) for v in value.values())) if value else set()
    if isinstance(value,list):
        return set().union(*(urls(v) for v in value)) if value else set()
    if isinstance(value,str):
        return {m.rstrip(".,);]}") for m in re.findall(r"https?://[^\s<>\"']+",value)}
    return set()


def measured_section(path,base,number):
    evidence=load(path);current=evidence["measured_current"];speed=evidence["measured_speed"]
    window=evidence.get("source_window_s",[])
    rows=[]
    nonpositive_measured_net=current["measured_energy"]["net_kwh"]<=0
    for label,row in (("실측 전류를 DFN에 입력",current),("실측 속도 → 차량 모델 → DFN",speed)):
        difference=row["model_energy"]["net_kwh"]-row["measured_energy"]["net_kwh"]
        sign_mismatch=row["model_energy"]["net_kwh"]*row["measured_energy"]["net_kwh"]<0
        net_error=(fmt(difference,5,True)+" kWh"+(" · 부호 불일치" if sign_mismatch else "")) if nonpositive_measured_net else fmt(row["net_energy_error_pct"],sign=True)+"%"
        rows.append([label,fmt(row["voltage_v"]["rmse"]),fmt(row["voltage_v"]["bias"],sign=True),
                     fmt(row["current_a"]["rmse"]),fmt(row["measured_energy"]["net_kwh"],4),
                     fmt(row["model_energy"]["net_kwh"],4),net_error])
    decomposition=table(["속도 입력 경로의 에너지 오차","실측 kWh","계산 kWh","상대 오차"],[
        ["방전 에너지",fmt(speed["measured_energy"]["discharge_kwh"],4),fmt(speed["model_energy"]["discharge_kwh"],4),fmt(speed.get("discharge_energy_error_pct"),sign=True)+"%"],
        ["회생·충전 에너지",fmt(speed["measured_energy"]["charge_kwh"],4),fmt(speed["model_energy"]["charge_kwh"],4),fmt(speed.get("regen_energy_error_pct"),sign=True)+"%"]])
    detrended=math.sqrt(max(0.,current["voltage_v"]["rmse"]**2-current["voltage_v"]["bias"]**2))
    count=evidence.get("topology",{}).get("independently_solved_DFN_cells",1)
    text=(f'<section><h2>실측 비교 {number} · Highway 원본 {escape(str(window))}초</h2>'
          f'<p>{fmt(current["completed_seconds"],0)}초·{fmt(current["distance_km"],3)}km 구간입니다. '
          f'108S2P 크기를 <strong>독립 DFN {count}개</strong>로 축약했으며, 동일한 셀 216개를 가정합니다. 셀 편차 검증은 이 비교에 포함되지 않습니다.</p>'
          +table(["입력 경로","전압 RMSE V","전압 평균편차 V","전류 RMSE A","실측 순소비 kWh","계산 순소비 kWh","순소비 오차"],rows)
          +f'<p>전류 입력 경로의 전류 오차 0A는 측정 전류를 그대로 입력했기 때문입니다. 독립적인 전류 예측 정확도가 아닙니다. '
          f'전압 RMSE {fmt(current["voltage_v"]["rmse"])}V는 그대로 평가해야 합니다. 평균편차 {fmt(current["voltage_v"]["bias"],sign=True)}V를 제거한 잔차 RMS는 {fmt(detrended)}V이나, 오프셋을 보정하거나 재학습하지 않았고 공식 오차를 대체하지 않습니다.</p>'
          +(f'<p class="warning"><strong>이 구간의 실측은 순회수 {fmt(abs(speed["measured_energy"]["net_kwh"]),5)}kWh인데, 속도 입력 모델은 순소비 {fmt(speed["model_energy"]["net_kwh"],5)}kWh로 방향까지 달랐습니다. 절대차는 {fmt(speed["model_energy"]["net_kwh"]-speed["measured_energy"]["net_kwh"],5)}kWh입니다.</strong> '
            '순값이 방전·회생의 작은 차이이므로 큰 백분율을 대표 정확도로 사용하지 않고 절대차·부호와 두 에너지 성분을 확인합니다.</p>' if nonpositive_measured_net and speed["model_energy"]["net_kwh"]>0 else '')
          +decomposition
          +'<p>순소비는 방전 에너지에서 회생·충전 에너지를 뺀 값입니다. 방전량과 회생량의 오차가 함께 작용하므로, 순소비 오차율 하나를 전체 전비에 곱하는 보정은 근거가 없습니다.</p>'
          +'<p class="note">초기 분극·실차 SOH·냉각수 이력은 확인되지 않았습니다. 실측 초기 SOC·센서 평균 온도로 시작한 짧은 구간 비교이며, 전체 주행·주행거리·수명 검증으로 일반화할 수 없습니다.</p>'
          +f'<p>{local_link(path,base,"실측 비교 수치·초기 조건·원본 SHA256")}</p>')
    image=path.parent/"comparison.png"
    if image.exists():
        text+=f'<details><summary>실측·계산 그래프 보기</summary><img class="comparison" src="{escape(image.relative_to(base).as_posix(),quote=True)}" alt="전압·전류·SOC·온도의 실측 및 계산 비교" loading="lazy"></details>'
    text+='</section>'
    summary={"path":str(path.relative_to(base)),"source_window_s":window,"independent_dfn_states":count,
        "current_input":{"voltage_rmse_v":current["voltage_v"]["rmse"],"voltage_bias_v":current["voltage_v"]["bias"],
                         "voltage_centered_residual_rms_v":detrended,"net_energy_error_pct":None if nonpositive_measured_net else current["net_energy_error_pct"],
                         "net_energy_error_kwh":current["model_energy"]["net_kwh"]-current["measured_energy"]["net_kwh"],
                         "current_error_zero_is_imposed_input":True},
        "speed_input":{"voltage_rmse_v":speed["voltage_v"]["rmse"],"current_rmse_a":speed["current_a"]["rmse"],
                       "measured_net_energy_kwh":speed["measured_energy"]["net_kwh"],
                       "model_net_energy_kwh":speed["model_energy"]["net_kwh"],
                       "net_energy_error_kwh":speed["model_energy"]["net_kwh"]-speed["measured_energy"]["net_kwh"],
                       "net_energy_sign_mismatch":speed["model_energy"]["net_kwh"]*speed["measured_energy"]["net_kwh"]<0,
                       "net_energy_error_pct":None if nonpositive_measured_net else speed["net_energy_error_pct"],
                       "net_percentage_suppressed_for_small_net_recovery":nonpositive_measured_net,
                       "discharge_energy_error_pct":speed.get("discharge_energy_error_pct"),
                       "regen_energy_error_pct":speed.get("regen_energy_error_pct")}}
    return text,summary,evidence


def render(base,draft=False,review_paths=()):
    matrix={name:load(base/"matrix"/name/"summary.json") for name in EXPECTED
            if (base/"matrix"/name/"summary.json").exists()}
    missing=[name for name in EXPECTED if name not in matrix]
    pending=[name for name,row in matrix.items() if row.get("status") in ("running","queued","pending")]
    if (missing or pending) and not draft:
        raise RuntimeError("12개 조건의 결과 수집이 끝나지 않았습니다. 최종 보고서는 만들지 않습니다. "+str({"missing":missing,"pending":pending}))
    full_path=base/"full216/assessment.json"
    measured_paths=[base/"measured_replay/assessment.json"]
    second=base/"measured_replay_second/assessment.json"
    if second.exists():measured_paths.append(second)
    for path in [full_path,*measured_paths]:
        if not path.exists():raise RuntimeError(f"Required evidence missing: {path}")
    input_paths=[full_path,*measured_paths,*[base/"matrix"/name/"summary.json" for name in matrix]]
    input_paths.extend(base/"matrix"/name/"input_config.json" for name in matrix
                       if (base/"matrix"/name/"input_config.json").exists())
    reviews=[]
    automatic=base/"independent_review.json"
    for path in dict.fromkeys([*review_paths,*([automatic] if automatic.exists() else [])]):
        if not path.exists():raise RuntimeError(f"Review missing: {path}")
        input_paths.append(path);reviews.append((path,load(path)))
    previous_errors=sorted((base/"matrix").glob("*/previous_validation_script_failure.json"))
    input_paths.extend(previous_errors)
    raw_check_path=base/"raw_matrix_independent_check.json"
    raw_check=load(raw_check_path) if raw_check_path.exists() else None
    if raw_check is not None:input_paths.append(raw_check_path)
    hashes={str(path.relative_to(base)) if path.is_relative_to(base) else str(path):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in input_paths}
    full=load(full_path)
    complete=len(matrix)==len(EXPECTED) and not pending
    incomplete=[name for name,row in matrix.items() if row.get("status")!="completed"]
    collected_status=("draft" if not complete else "complete_with_terminal_errors" if incomplete else "complete")
    created=datetime.now(timezone.utc).isoformat()
    banner="중간 결과 · 최종 판정 전" if not complete else "12개 조건 결과 수집 완료"
    if incomplete:banner+=f" · 정상 완료 외 {len(incomplete)}건"
    pieces=[f'<header><div class="eyebrow">뽀삐 · DFN EV 배터리</div><h1>주행·충전 동작 검증</h1><div class="tag">{escape(banner)}</div>'
            '<p class="lead">기능과 단기 변화 방향은 확인했습니다. 실측 에너지 오차와 순회수·순소비의 방향 불일치가 있어 실차 수준 정확도로 판정할 수 없습니다.</p>'
            '<p>아래 값은 보정 계수를 다시 맞추지 않고 실행한 결과입니다. 임의의 오차 합격선을 만들어 실차 수준으로 판정하지 않았습니다.</p></header>']
    pieces.append('<section class="scope"><h2>서로 다른 세 가지 시험</h2>'+table(["시험","독립 DFN 상태","확인한 범위"],[
        ["셀별 회로·열 연동", "216개 / 108S2P / 9모듈", "20°C·-5°C 각각 10초. 병렬 전류, 전압 합, 적산·열수지"],
        ["UI 주행·충전 조건", "9개 / 모듈별 같은 셀·병렬 가지 가정", "12가지 짧은 조건. 기능·순소비·전류·온도 변화 방향"],
        ["실측 주행 재생", "1개 / 216개 동일 셀 가정", f"120초 구간 {len(measured_paths)}개. 측정 전류 입력 및 측정 속도 입력 경로 비교"]])
        +'<p>9개·1개 축약 시험의 성공을 216셀 편차나 전체 주행 정확도의 검증으로 확대하지 않습니다.</p></section>')
    pair={}
    if "matched_smooth" in matrix and "matched_hard" in matrix:
        a,b=matrix["matched_smooth"],matrix["matched_hard"]
        keys=("duration_s","distance_km","average_speed_kph","max_speed_kph")
        comparable=all(math.isclose(a[k],b[k],rel_tol=1e-10,abs_tol=1e-10) for k in keys)
        energy_change=ratio_change(a["kwh_100km"],b["kwh_100km"])
        i2ratio=b["impact"]["cell_i2t_a2s"]/a["impact"]["cell_i2t_a2s"]
        pair={"controlled_speed_distance_time_max_match":comparable,"independent_dfn_states":a["independent_dfn_states"],
              "distance_km":a["distance_km"],"duration_s":a["duration_s"],"average_speed_kph":a["average_speed_kph"],
              "max_speed_kph":a["max_speed_kph"],"net_energy_increase_pct":energy_change,"cell_i2t_ratio":i2ratio,
              "smooth_kwh_100km":a["kwh_100km"],"hard_kwh_100km":b["kwh_100km"],
              "smooth_peak_discharge_a":a["peak_discharge_a"],"hard_peak_discharge_a":b["peak_discharge_a"],
              "smooth_max_temperature_rise_c":a["impact"]["temperature_rise_c"],"hard_max_temperature_rise_c":b["impact"]["temperature_rise_c"]}
        pieces.append('<section><h2>같은 거리·시간에서 속도 변화가 커지면</h2>'
            +f'<p>두 파형 모두 <strong>{fmt(a["distance_km"],6)}km · {fmt(a["duration_s"],0)}초 · 평균 {fmt(a["average_speed_kph"])}km/h · 최고 {fmt(a["max_speed_kph"],0)}km/h</strong>입니다. '
            +'속도 변화가 커진 파형의 순소비·전류 피크·전류 제곱 적산·발열이 커졌습니다.</p>'
            +(f'<p class="warning">동일 조건 확인 결과가 달라 비교에 주의가 필요합니다.</p>' if not comparable else '')
            +table(["지표","완만한 속도 변화","큰 속도 변화","해석"],[
                ["순소비 전비 kWh/100km",fmt(a["kwh_100km"],4),fmt(b["kwh_100km"],4),fmt(energy_change,2,True)+"%"],
                ["SOC 감소 %p",fmt(a["soc_used_pp"],4),fmt(b["soc_used_pp"],4),"짧은 합성 주행 결과"],
                ["최대 방전 전류 A",fmt(a["peak_discharge_a"],2),fmt(b["peak_discharge_a"],2),"부하 피크 증가"],
                ["셀 평균 I²t A²s",fmt(a["impact"]["cell_i2t_a2s"],1),fmt(b["impact"]["cell_i2t_a2s"],1),fmt(i2ratio)+"배"],
                ["최대 셀 온도 상승 °C",fmt(a["impact"]["temperature_rise_c"],4),fmt(b["impact"]["temperature_rise_c"],4),"열화량·수명 감소의 정답이 아님"]])
            +'<div class="charts">'+svg_bars("순소비 전비",["완만","큰 변화"],[a["kwh_100km"],b["kwh_100km"]],"kWh/100km")
            +svg_bars("최대 방전 전류",["완만","큰 변화"],[a["peak_discharge_a"],b["peak_discharge_a"]],"A")+'</div>'
            +'<p class="note">I²t는 전류 노출 지표입니다. 저항·온도·SOC·지속시간에 따라 노화 영향이 달라지므로, 이 값이나 120초의 온도 차이만으로 수명 감소량을 계산하지 않았습니다.</p></section>')
    measured_summaries=[];source_evidence=[]
    for index,path in enumerate(measured_paths,1):
        section,summary,evidence=measured_section(path,base,index)
        pieces.append(section);measured_summaries.append(summary);source_evidence.append(evidence)
    drive_rows=[];charge_rows=[]
    for name in EXPECTED:
        if name not in matrix:continue
        r=matrix[name]
        if r.get("status")!="completed":
            row=[escape(LABELS[name]),escape(str(r.get("status"))),escape(str(r.get("error",r.get("stop_reason",""))))]
            pieces.append('<section class="warning"><h2>정상 완료하지 않은 조건</h2>'+table(["조건","상태","사유"],[row])+'</section>')
            continue
        soc=f'{fmt(r["soc_start_pct"],1)} → {fmt(r["soc_end_pct"],3)}'
        currents=f'{fmt(r["peak_discharge_a"],1)} / -{fmt(r["peak_charge_or_regen_a"],1)}'
        if name.startswith("charge_"):
            charge_rows.append([escape(LABELS[name]),fmt(r["duration_s"],0),soc,fmt(-r["net_energy_kwh"],4),
                fmt(r["charge_ah"],4),fmt(r["peak_charge_or_regen_a"],1),f'{fmt(r["temp_start_c"],1)} → {fmt(r["temp_max_c"],3)}'])
        else:
            drive_rows.append([escape(LABELS[name]),fmt(r["temp_start_c"],1),soc,fmt(r["distance_km"],3),
                fmt(r["duration_s"],1),fmt(r["kwh_100km"],3),currents,fmt(r["temp_max_c"],3)])
    pieces.append('<section><h2>주행 조건별 실제 출력</h2>'
        +table(["조건","초기 온도 °C","SOC %","거리 km","시간 s","kWh/100km","피크 방전 / 충전 A","최대 셀 온도 °C"],drive_rows)
        +'<p class="note">UI 도심·고속도로는 생성된 서로 다른 속도 이력을 사용합니다. 거리만 같고 시간·가감속이 다른 UI 조건끼리는 하나의 변수만 바꾼 비교가 아닙니다. 위의 동일 조건 2분 파형을 인과 비교의 기준으로 삼았습니다.</p></section>')
    pieces.append('<section><h2>30초 충전 조건</h2>'
        +table(["조건","시간 s","SOC %","순유입 kWh","충전 Ah","최대 충전 A","온도 시작 → 최대 °C"],charge_rows)
        +'<p>저온·높은 SOC의 제한은 구현된 허용 전류 지도에 따른 동작입니다. 제조사의 비공개 BMS 지도와 전 온도 충전 정확도를 검증한 결과는 아닙니다.</p></section>')
    temperature_attribution={}
    if all(name in matrix and matrix[name].get("status")=="completed" for name in ("ui_high_soc90","ui_urban_hard","ui_hot_45","ui_cold_minus5","charge_cold")):
        high=matrix["ui_high_soc90"];normal=matrix["ui_urban_hard"];hot=matrix["ui_hot_45"];cold_charge=matrix["charge_cold"]
        cold=matrix["ui_cold_minus5"]
        high_config=load(base/"matrix/ui_high_soc90/input_config.json")
        guard=high_config["battery"]["charge_target_soc_pct"]
        temperature_attribution={"hot_extra_net_kwh":hot["net_energy_kwh"]-normal["net_energy_kwh"],
            "hot_cooling_electric_kwh":hot["thermal_cooling_kwh"],
            "cold_extra_net_kwh":cold["net_energy_kwh"]-normal["net_energy_kwh"],
            "cold_lost_regen_kwh":normal["impact"]["regen_energy_kwh"]-cold["impact"]["regen_energy_kwh"],
            "interpretation":"Temperature-dependent energy differences largely reflect assumed control policies, not validation of DFN material properties"}
        pieces.append('<section class="warning"><h2>숫자보다 먼저 해석해야 하는 제어 가정</h2>'
            +f'<p><strong>SOC 90%의 회생 0A:</strong> 이 시험에서는 충전 목표 {fmt(guard,0)}%의 SOC 가드가 회생까지 막았습니다. '
            f'그래서 {fmt(high["kwh_100km"],3)}kWh/100km가 기준 SOC 60%의 {fmt(normal["kwh_100km"],3)}보다 크게 나왔습니다. '
            '이는 현재의 인위적인 보수 정책 결과이며, 실차가 SOC 90%에서 항상 회생 0A라는 검증 결과가 아닙니다.</p>'
            +f'<p><strong>-5°C 충전 {fmt(cold_charge["peak_charge_or_regen_a"],0)}A:</strong> 기존의 영하 충전 제한 공학 규칙이 작동한 것입니다. 실제 ID.3/E78의 제조사 허용 충전전류 지도를 맞췄다는 뜻이 아닙니다.</p>'
            +f'<p><strong>45°C 고온:</strong> 냉각 전력량 {fmt(hot["thermal_cooling_kwh"],4)}kWh가 추가되고 셀 최대 온도는 종료 시 {fmt(hot["temp_end_c"],3)}°C로 내려갔습니다. '
            f'순소비 전비 {fmt(hot["kwh_100km"],3)}kWh/100km는 냉각 부하가 포함된 출력입니다. 고온 노화 악화나 실제 HVAC 전력 정확도를 검증한 시험은 아닙니다.</p>'
            +table(["온도 전비 차이의 출처","기준보다 추가된 순소비 kWh","제어에서 설명되는 에너지 kWh"],[
                ["45°C · 냉각 전기 부하",fmt(temperature_attribution["hot_extra_net_kwh"],6),fmt(temperature_attribution["hot_cooling_electric_kwh"],6)],
                ["-5°C · 회생 회수량 감소",fmt(temperature_attribution["cold_extra_net_kwh"],6),fmt(temperature_attribution["cold_lost_regen_kwh"],6)]])
            +'<p>두 에너지 차이가 거의 일치합니다. 온도별 전비 악화 그래프는 주로 가정한 제어 규칙의 효과이며, 그 자체로 DFN 저온 물성의 실측 정확도를 입증하지 않습니다. DFN 자체의 저온 전압·발열 방향은 아래의 고정 전류 216셀 시험에서 따로 확인했습니다.</p>'
            '<p>회생·충전이 제한되면 요청 전력 중 거절된 부분이 남습니다. 요청 전력과의 큰 차이를 곧바로 수치 발산으로 해석하지 않고, 제한 여부와 실제 수락 전력 기준을 구분해야 합니다.</p></section>')
    full_rows=[]
    for case in full["cases"]:
        name=case["case"];endpoint_path=base/"full216"/name/"pack_endpoints.json"
        points=load(endpoint_path);start,discharge=points[:2]
        full_rows.append([fmt(case["initial_temperature_c"],0),fmt(case["simulated_s"],0),
            fmt(start["pack_voltage_v"]-discharge["pack_voltage_v"],3),
            fmt(discharge["cell_temperature_max_c"]-case["initial_temperature_c"],5),
            fmt(case["maximum_group_kcl_error_a"],8),fmt(case["maximum_parallel_voltage_difference_v"]*1e6,3),
            fmt(case["maximum_pack_voltage_sum_error_v"],8)])
    pieces.append('<section><h2>216개 독립 셀의 회로·열 연동</h2>'
        +table(["초기 온도 °C","모의 시간 s","80A·4초 전압 강하 V","최대 온도 상승 °C","KCL 잔차 A","병렬 전압 차 µV","팩 전압합 잔차 V"],full_rows)
        +'<p>216개 셀의 별도 전기화학 상태와 시간 동기, NaN 부재, 충·방전 Ah 적산 방향, 모듈 열수지를 확인했습니다. 저온에서 전압 강하와 발열이 더 크게 나타났습니다. 고정 전류 시험이므로 저온 주행 전비나 차량 회생 허용 정책을 검사한 것은 아닙니다.</p>'
        +'<p class="note">각 조건은 10초뿐입니다. 셀 편차의 전체 주행 정확도·냉각계 성능·노화·RUL을 입증하지 않습니다. 이 시험의 수치 잔차 기준은 계산 일관성 기준이며 실차 정확도 합격 기준이 아닙니다.</p></section>')
    errors=[]
    for path in previous_errors:
        error=load(path);errors.append({"path":str(path.relative_to(base)),"classification":"validation_script_error_not_production_failure",
            "error":error.get("error"),"case":error.get("case",path.parent.name)})
    if errors:
        pieces.append('<section><h2>남겨 둔 초기 시험 도구 오류</h2><p>'
            +f'이전 오류 기록 {len(errors)}건은 검증·내보내기 도구 실행 문제로 따로 보존했습니다. 이후 물리 계산과 최종 산출물이 완료됐는지 위 결과로 구분했습니다. 이 기록을 생산 모델의 실패 건수로 합산하지 않았습니다.</p>'
            +'<ul>'+''.join(f'<li>{local_link(base/e["path"],base,e["case"])} · {escape(str(e["error"]))}</li>' for e in errors)+'</ul></section>')
    pieces.append('<section class="verdict"><h2>현재 판정과 남은 작업</h2>'
        '<p><strong>조건 변경 → 주행·충전 계산 → 셀·팩 출력의 전체 흐름과 기본적인 변화 방향은 확인됐습니다.</strong> 실측 전류를 입력한 배터리 응답과 속도부터 계산한 차량 전체 응답의 오차는 분리해서 보아야 합니다. 첫 구간의 순소비 과대평가와 둘째 구간의 순회수·순소비 부호 불일치는 차량·보조전력·회생 경로의 미해결 문제입니다. 현재 결과를 실차 정확도 합격으로 표시할 수 없습니다.</p>'
        '<p>다음 검증은 독립 실차 구간을 늘리고, 속도→부하·보조전력·회생량의 오차를 나눠 확인하는 것입니다. 저온 HVAC·히터 부하, 고온 냉각·노화, 초기 분극·SOH·냉각수 경계, 긴 운행의 셀 편차는 추가 근거가 필요합니다.</p>'
        '<p>이번 시험에서 수백 사이클, 장기 열화, 리튬 도금·전해질 열화, 실제 RUL 정답은 검증하지 않았습니다. 단기 전류·온도 지표를 수명 정답이나 장기 노화 검증 결과로 사용하면 안 됩니다.</p></section>')
    links={"https://mediatum.ub.tum.de/1656314":"TUM 공개 차량·셀 데이터셋",
           "https://doi.org/10.1016/j.etran.2022.100167":"차량 데이터셋 논문",
           "https://doi.org/10.1149/1945-7111/ac4e11":"E78 셀 구조·분석 근거"}
    for _,review in reviews:
        for url in urls(review):links.setdefault(url,url)
    pieces.append('<section><h2>근거와 원시 결과</h2><ul>'
        +''.join(f'<li><a href="{escape(url,quote=True)}" target="_blank" rel="noopener noreferrer">{escape(label)}</a></li>' for url,label in links.items())
        +f'<li>{local_link(full_path,base,"216셀 수치 검증")}</li>'
        +(f'<li>{local_link(raw_check_path,base,"12개 원시 CSV의 열·시간·유한값·적산 독립 확인")}</li>' if raw_check is not None else '')
        +''.join(f'<li>{local_link(path,base,"독립 검토 기록")}</li>' for path,_ in reviews)
        +'</ul><p>수치의 출처는 각 조건의 summary, 팩 JSON, 셀 CSV 및 원본 해시입니다. 생성 시각(UTC): '+escape(created)+'</p></section>')
    for path,review in reviews:
        pieces.append('<details><summary>독립 검토 내용</summary><pre>'+escape(json.dumps(review,ensure_ascii=False,indent=2))+'</pre></details>')
    css='''*{box-sizing:border-box}body{margin:0;background:#eef2f7;color:#172333;font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Malgun Gothic",sans-serif}main{max-width:1200px;margin:34px auto;padding:0 20px}header,section{background:white;border:1px solid #dde4ed;border-radius:16px;padding:24px;margin-bottom:20px}header{background:#14233b;color:#f4f7ff;padding:32px}h1{font-size:30px;letter-spacing:-1px;margin:4px 0 12px}h2{font-size:20px;letter-spacing:-.5px;margin:0 0 14px}p{margin:12px 0}.eyebrow{font-size:13px;color:#b4c9ee}.lead{font-size:20px;font-weight:600}.tag{display:inline-block;border:1px solid #607998;color:#d5e7ff;padding:4px 12px;border-radius:30px;font-size:13px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:11px 10px;border-bottom:1px solid #e1e7ef;text-align:right;white-space:nowrap}th{color:#4f6076;background:#f4f7fb}th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:0}.note{color:#5c6a7d;font-size:13px}.warning{background:#fff5e8}.scope{border-left:5px solid #4f8cff}.verdict{border-left:5px solid #d78c46}a{color:#245dba;overflow-wrap:anywhere}.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:18px}svg{width:100%;background:#f4f7fc;border-radius:10px}.chart-title{font-size:16px;font-weight:600;fill:#263953}.chart-label,.chart-value{font-size:13px;fill:#42546c}.comparison{display:block;width:100%;height:auto;margin:15px 0}details{padding:12px 0;color:#4b5d74}summary{cursor:pointer}pre{white-space:pre-wrap;word-break:break-word;font-size:12px;background:#f4f7fb;padding:16px;border-radius:10px}@media(max-width:720px){main{padding:0 10px;margin:12px auto}header,section{padding:18px}h1{font-size:25px}.charts{grid-template-columns:1fr}}@media print{body{background:white}main{max-width:none;margin:0;padding:0}header,section{break-inside:avoid;border-radius:0}.charts{display:none}details{display:none}}'''
    html='<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>뽀삐 DFN 주행·충전 검증</title><style>'+css+'</style></head><body><main>'+''.join(pieces)+'</main></body></html>'
    assessment={"collection_status":collected_status,"generated_at_utc":created,"matrix_expected":list(EXPECTED),
        "matrix_received":len(matrix),"matrix_completed":sum(r.get("status")=="completed" for r in matrix.values()),
        "missing":missing,"not_normally_completed":incomplete,
        "realism_pass_band_invented":False,"matched_drive_pair":pair,"measured_replays":measured_summaries,
        "temperature_energy_attribution":temperature_attribution,"raw_matrix_independent_check":raw_check,
        "full216":full,"previous_validation_script_failures":errors,"independent_review_included":bool(reviews),
        "verdict_ko":"기능·단기 변화 방향은 확인. 실측 첫 구간 순소비 오차와 둘째 구간 순회수·순소비 부호 불일치가 있어 실차 정확도 합격으로 판정할 수 없음. 저온 HVAC·고온 노화·장기 운행은 미검증.",
        "long_term_aging_or_RUL_validated":False,"input_sha256":hashes,
        "sources":list(links),"production_coefficients_changed_by_report":False}
    after={str(path.relative_to(base)) if path.is_relative_to(base) else str(path):hashlib.sha256(path.read_bytes()).hexdigest()
           for path in input_paths}
    if after!=hashes:raise RuntimeError("Evidence changed while rendering; rerun after writers finish")
    return html,assessment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=ROOT/"outputs/dfn_vehicle_validation_20261103")
    parser.add_argument("--draft",action="store_true",help="Write explicitly separate draft artifacts; never label them final")
    parser.add_argument("--review",type=Path,action="append",default=[])
    args=parser.parse_args();base=args.base.resolve()
    html,assessment=render(base,args.draft,[p.resolve() for p in args.review])
    stem="_draft" if args.draft else ""
    (base/f"report{stem}.html").write_text(html,encoding="utf-8")
    (base/f"assessment{stem}.json").write_text(json.dumps(assessment,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":assessment["collection_status"],"matrix_received":assessment["matrix_received"],
        "measured_replays":len(assessment["measured_replays"]),"report":str(base/f"report{stem}.html")},ensure_ascii=False))


if __name__=="__main__":main()
