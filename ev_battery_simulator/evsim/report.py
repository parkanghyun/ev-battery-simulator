"""Offline run summary with SVG plots and direct CSV links."""
from html import escape
from pathlib import Path
from .impact import METRICS


def duration_label(seconds):
    minutes=seconds/60
    return f"{minutes/60:.2f}시간" if minutes>=60 else f"{minutes:.2f}분"


def sparkline(rows, key, color):
    values = [r[key] for r in rows]
    low, high = min(values), max(values)
    spread = max(high-low, 1e-6)
    start=rows[0]["timestamp_s"]
    duration = max(rows[-1]["timestamp_s"]-start, 1)
    points = " ".join(f'{20+600*(r["timestamp_s"]-start)/duration:.2f},{130-100*(r[key]-low)/spread:.2f}'
                      for r in rows)
    return (f'<svg viewBox="0 0 640 160" role="img" aria-label="{escape(key)}">'
            '<path d="M20 20V130H625" fill="none" stroke="#d5e3e6"/>'
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>'
            f'<text x="24" y="17">{high:.2f}</text><text x="24" y="155">{low:.2f}</text>'
            f'<text x="480" y="155">{duration/60:.2f} min</text></svg>')


def write_report(path: Path, result, manifest):
    rows = result["observations"]
    last = rows[-1]
    lifetime=bool(result.get("lifetime"))
    soh_notice="BMS SOH는 검증되지 않은 초기 추정값을 유지합니다. 온라인 SOH 추정기를 추가하지 않았으며 내부 용량 보존율을 BMS 값으로 복사하지 않습니다. 공개 출력은 팩 전압·전류·온도 등의 6열 원시 CSV입니다."
    health_html=""
    if lifetime:
        health=result.get("soh_estimation", {})
        life=result["lifetime"]
        reference=manifest.get("aging", {}).get("reference_cell", "Expt4_E")
        aging_note=(f"M50T 실측 용량 경로 {escape(str(reference))}를 원 실험 조건에 종속된 근사로 반영합니다. "
                    "달력 노화나 SEI·리튬도금 손실을 추가로 더하지 않으며, 가변 운전 조건별 노화율과 실차 RUL은 검증되지 않았습니다.")
        prior=last.get("soh_bms_pct", result["config"]["battery"]["initial_soh_estimate_pct"])
        health_html=(f'<section><h2>누적 운행과 노화 반영 범위</h2><p>배터리 {escape(life["battery_id"])} · '
            f'누적 {life["total_age_days"]:.3f}일 · {life["total_efc"]:.4f} EFC</p>'
            f'<p>BMS SOH 초기값 <strong>{prior:.3f}% · 미검증</strong> · '
            '온라인 추정 갱신 없음 · 내부 노화값은 학습 입력이 아닙니다.</p>'
            f'<p>{aging_note}</p>'
            '<div class="downloads"><a href="team_data/model_contract.json">팀 연동 명세</a></div></section>')
    charts = "".join(f'<section><h2>{label}</h2>{sparkline(rows, key, color)}</section>'
                     for key, label, color in [
                         ("pack_voltage_v", "팩 전압 · V", "#158477"),
                         ("pack_current_a", "팩 전류 · A (+방전 / −충전)", "#d17c32"),
                         ("soc_bms_pct", "BMS SOC · %", "#3969a4"),
                         ("battery_temp_max_c", "최고 대표 셀 온도 · °C", "#b95062")])
    status = "완료" if manifest["status"] == "completed" else "제한 조건에서 조기 종료"
    impact=manifest.get("battery_impact",{})
    impact_html=""
    if impact:
        exposure_note=("병렬 대표 상태의 전류를 각 대표가 맡는 물리 셀 수로 가중합니다. 같은 대표 안의 미해상도 전류 차이는 생략됩니다."
            if impact.get("cell_exposure_source")=="weighted_representative_samples" else
            "표본 전류와 메타데이터의 모델 용량을 사용합니다. 계산 출처와 적용 범위를 확인하세요.")
        exposure_note+=" I²t는 셀별 적분값의 평균이며, C-rate는 셀·시간 전체 RMS입니다. 주행 구간 끝 전류와 구간 시간을 이용한 표본 적분입니다."
        entries="".join(f'<tr><td>{label}</td><td>{impact[k]:.4g} {unit}</td><td>{note}</td></tr>'
                        for k,label,unit,note in METRICS)
        detail_rows=result["drive_events"]
        detail_charts="".join(f'<section><h2>{label}</h2>{sparkline(detail_rows,key,color)}</section>'
            for key,label,color in [("speed_kph","주행 속도 · km/h","#3969a4"),
                ("acceleration_mps2","가속·감속 · m/s²","#158477"),
                ("pack_current_a","주행 전류 · A","#d17c32"),
                ("friction_brake_power_kw","마찰제동 · kW","#b95062")])
        impact_html=f'<section><h2>이 주행이 배터리에 준 영향</h2><p>단기 상태와 전류 사용 부담입니다. SOC 소모는 SOH 감소와 다릅니다. 노화·수명 감소율은 이 모델에서 계산하지 않습니다.</p><p>{exposure_note}</p><table>{entries}</table></section><h2>주행 상세 · 주차와 충전 제외</h2><div class="charts">{detail_charts}</div>'
    if lifetime:
        impact_html=impact_html.replace("노화·수명 감소율은 이 모델에서 계산하지 않습니다.",
            "이 표는 단기 부담 지표이며, 별도의 조건부 실측 용량 경로가 내부 배터리 물성에 반영됩니다.")
    guarded=result["config"]["battery"].get("dfn_series_grouping","independent")=="guarded_module3"
    grouping_notice=("108S32P 물리3,456셀을 모듈별3대표 × 9모듈 × 병렬8대표 = 독립216개 DFN 상태로 근사합니다. "
        "각12개 직렬 그룹 중 처음에 선택한 약한 그룹·고저항 그룹은 각각 유지하고 나머지10그룹은 대표 상태 하나를 공유합니다. "
        "가중치는1/1/10이며 나머지 그룹 사이의 이후 편차와 최약 셀 교체는 완전히 재현하지 못하는 실험적 근사입니다. " if guarded else
        "108S32P 물리3,456셀을 직렬108묶음 × 병렬8대표 = 독립864개 DFN 상태로 계산합니다. 직렬 평균화는 적용하지 않습니다. ")
    model_notice=("LG M50T 복합 음극 기반 PyBaMM DFN/P2D 연구용 가상 데이터입니다. "+grouping_notice+
                  "특정 OEM 실차의 냉각·운행·수명 재현은 검증되지 않았습니다.")
    cell_notice=(("직렬 그룹의 명시적 소속표와1/1/10 가중치를 사용하며108개의 독립 직렬 상태로 표시하지 않습니다. " if guarded else
                  "직렬 묶음은 각각 독립 계산하고 병렬 셀은 가중 대표 상태로 계산합니다. ")+
                 "내부 진단 CSV의 independent_engine_id와 multiplicity로 독립 상태·가중치를 확인합니다. "
                 "3,456개의 독립 셀 실측값을 생성한 것은 아닙니다.")
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>EV Battery Simulator · 결과</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f6f5;color:#163333;font:15px/1.65 "Segoe UI","Malgun Gothic",sans-serif}}
main{{max-width:1180px;margin:auto;padding:35px 25px}}h1{{font-size:35px;line-height:1.2}}h2{{font-size:16px;margin:0 0 8px}}
.kicker{{color:#167f70;font-size:12px;letter-spacing:2px;font-weight:800}}.muted{{color:#647877}}
.cards,.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;margin:22px 0}}
.cards article,section{{background:white;padding:22px;border:1px solid #d9e4e1;border-radius:14px}}
.number{{font-size:30px;font-weight:750;color:#087d69}}.notice{{padding:17px 20px;background:#fff1d8;border-radius:10px}}
.downloads{{display:flex;flex-wrap:wrap;gap:10px;margin:24px 0}}a{{color:#087d69}}.downloads a{{padding:11px 16px;background:white;border:1px solid #c9ddd5;border-radius:8px;text-decoration:none}}
svg{{width:100%;font:10px sans-serif;fill:#657875}}code{{overflow-wrap:anywhere}}td{{padding:8px;border-bottom:1px solid #d9e4e1}}table{{width:100%;font-size:13px}}
</style><main><div class="kicker">2026 CAPSTONE · PYBAMM EV PLANT</div>
<h1>EV 배터리 시뮬레이션 결과</h1><p>{escape(result["config"]["scenario_id"])} · {status} · {len(rows)}행 / {len(last)}항목</p>
<div class="notice">{model_notice}<br>
{soh_notice}
{("<br>종료 사유: "+escape(manifest["stop_reason"])) if manifest["stop_reason"] else ""}</div>
<div class="cards">
<article>팩 전압<div class="number">{last["pack_voltage_v"]:.2f} V</div>{manifest["series_voltage_groups"]}S{manifest["parallel_cells"]}P 팩 단자 기준</article>
<article>현재 BMS SOC<div class="number">{last["soc_bms_pct"]:.2f}%</div>표시 SOC {last["soc_display_pct"]:.2f}%</article>
<article>누적 주행거리<div class="number">{last["odometer_km"]:.3f} km</div>경과 시간 {duration_label(manifest["duration_s"])}</article>
<article>충전 / 방전 에너지<div class="number">{last["cumulative_charge_kwh"]:.3f} / {last["cumulative_discharge_kwh"]:.3f}</div>단위 kWh · 회생 충전 포함</article>
</div><div class="downloads">
<a href="team_data/raw_input.csv">팩 원시 입력 CSV · 6열</a><a href="team_data/metadata.json">모델 가정·메타데이터</a>
</div>{health_html}{impact_html}<div class="charts">{charts}</div>
<section><h2>팀원에게 전달할 파일</h2><p><code>team_data/</code> 폴더를 전달하세요.
시뮬레이션의 공개 CSV는 raw_input.csv 하나입니다. vehicle_id, cycle_id, timestamp_s, voltage_v, current_a, temperature_c 순서이며 전압·전류는 팩 전체 값입니다. 온도는 고정된 1번 모듈 센서이고, 방전은 +, 충전·회생은 −입니다.</p>
<p>내부 상태는 <code>private/</code>에 분리했습니다. 학습 입력에 섞지 마세요.
같은 원본 팩에서 나온 대표 셀과 반복 시나리오는 같은 학습·시험 그룹에 두세요.</p>
<p class="muted">독립 계산 모델 {manifest["independent_pybamm_models"]}개 ·
{manifest["series_voltage_groups"]}S{manifest["parallel_cells"]}P ·
{cell_notice}</p></section></main></html>"""
    path.write_text(page, encoding="utf-8")
