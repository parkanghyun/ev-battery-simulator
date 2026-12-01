"""Same route/initial state, gentle baseline versus selected acceleration/braking."""
import argparse
import csv
from copy import deepcopy
from datetime import datetime
from html import escape
from pathlib import Path
import tempfile
from evsim.config import ROOT,ConfigError,read_config
from evsim.route import RouteProfile
from evsim.simulator import run_simulation
from evsim.export import export_run,write_csv,write_json
from evsim.impact import battery_impact,METRICS
from evsim.report import duration_label
from evsim.public_output import RAW_FIELDS, finalize_public_output, public_contract


def _combine_comparison_raw(output, expected_rows):
    """Keep the paired clocks separate through explicit scenario identities."""
    team=output/"team_data"
    team.mkdir(parents=True,exist_ok=True)
    target=team/"raw_input.csv"
    if target.exists():
        raise ValueError("Comparison raw output already exists")
    temporary=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",newline="",dir=team,
                prefix=".comparison_raw.",suffix=".tmp",delete=False) as handle:
            temporary=Path(handle.name)
            writer=csv.DictWriter(handle,fieldnames=RAW_FIELDS)
            writer.writeheader()
            count=0
            for identity in ("baseline","requested"):
                source=output/identity/"team_data/raw_input.csv"
                if source.is_symlink() or not source.resolve().is_relative_to(output.resolve()):
                    raise ValueError("Unexpected comparison export path")
                with source.open(encoding="utf-8-sig",newline="") as rows:
                    reader=csv.DictReader(rows)
                    if tuple(reader.fieldnames or ())!=RAW_FIELDS:
                        raise ValueError("Comparison branch does not have the six-column schema")
                    for row in reader:
                        if row["vehicle_id"]!=identity:
                            raise ValueError("Comparison branch identity differs from its folder")
                        writer.writerow(row)
                        count+=1
        if count!=expected_rows:
            raise ValueError("Comparison raw row count differs from the computed observations")
        temporary.rename(target)
        return count
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def overlay(baseline,selected,key,label):
    groups=[[r for r in result["observations"] if r["mode"]=="drive"] for result in [baseline,selected]]
    values=[r[key] for rows in groups for r in rows]
    lo,hi=min(values),max(values)
    span=max(hi-lo,1e-5)
    origins=[rows[0]["odometer_km"] for rows in groups]
    distance=max(max(r["odometer_km"]-origin for r in rows) for rows,origin in zip(groups,origins))
    curves=""
    for rows,origin,color in zip(groups,origins,["#3975aa","#c66a27"]):
        points=" ".join(f'{35+565*(r["odometer_km"]-origin)/max(distance,.001):.2f},{145-110*(r[key]-lo)/span:.2f}' for r in rows)
        curves+=f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.6"/>'
    return f'<section><h2>{label}</h2><svg viewBox="0 0 640 180"><path d="M35 25V145H610" stroke="#d6e3dc" fill="none"/>{curves}<text x="35" y="19">{hi:.2f}</text><text x="5" y="160">{lo:.2f}</text><text x="450" y="174">distance {distance:.2f} km</text></svg></section>'


def compare(config,output,progress=print):
    if not any("drive_plan" in p for p in config["phases"]):
        raise ConfigError("운전 방식 비교는 맞춤 주행 계획이 필요합니다.")
    if output.exists():
        raise ConfigError("Output already exists")
    selected=deepcopy(config)
    selected["sensors"]["enabled"]=False
    baseline=deepcopy(selected)
    baseline["scenario_id"]+="_gentle_baseline"
    for p in baseline["phases"]:
        if "drive_plan" in p:
            for leg in p["drive_plan"]:
                leg["acceleration_style"]=leg["braking_style"]="gentle"
            p["duration_s"]=RouteProfile(p["drive_plan"],baseline["vehicle"]).duration_s
    output.mkdir(parents=True)
    results=[]
    for label,c in [("baseline",baseline),("requested",selected)]:
        progress("RUN "+label)
        result=run_simulation(c,progress=progress)
        export_run(result,output/label)
        results.append(result)
    a,b=map(battery_impact,results)
    if not a or not b:
        raise ConfigError("주행이 시작되기 전에 한계에 도달했습니다. 초기조건을 조절하세요.")
    comparison=[dict(metric=k,label=label,unit=unit,baseline=a[k],requested=b[k],
                     delta=b[k]-a[k],interpretation=note) for k,label,unit,note in METRICS]
    write_csv(output/"private/diagnostics/comparison.csv",comparison)
    completed=all(r["status"]=="completed" for r in results)
    manifest=dict(kind="driving_comparison",schema_version=1,status="completed" if completed else "stopped_at_limit",
        stop_reason="; ".join(r["stop_reason"] for r in results if r["stop_reason"]),
        duration_s=results[1]["duration_s"],observation_rows=sum(len(r["observations"]) for r in results),
        columns=len(RAW_FIELDS),baseline=a,requested=b,
        comparison=comparison,soh_loss_modelled=False,
        held_constant=["distance","target speed","segment stops","grade","initial SOC","initial temperature","ambient","pack"],
        notes=["Durations vary with acceleration/braking. Noise disabled for paired comparison.",
               "State changes and exposure are not measured aging, damage percentages or RUL.",
               "Compare completed runs only; a stopped route covers less distance."],
        public_export=public_contract(),
        comparison_identity=dict(baseline="gentle_baseline_scenario",requested="selected_driving_scenario",
            note="These are paired scenario labels, not independent real vehicles; each branch keeps its own simulation clock."),
        diagnostic_export=dict(comparison="private/diagnostics/comparison.csv",
            branches="baseline/private/diagnostics and requested/private/diagnostics"))
    entries="".join(f'<tr><td>{r["label"]}</td><td>{r["baseline"]:.4g}</td><td>{r["requested"]:.4g}</td><td>{r["delta"]:+.4g}</td><td>{r["unit"]}</td></tr>' for r in comparison)
    plots="".join(overlay(*results,key,label) for key,label in [
        ("soc_bms_pct","SOC · %"),("battery_temp_max_c","배터리 온도 · °C"),
        ("pack_current_a","팩 전류 · A"),("cell_voltage_min_v","최저 셀 그룹 전압 · V")])
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>운전 방식과 배터리 영향 비교</title><style>
body{{margin:0;background:#f0f5f3;color:#193c36;font:15px/1.7 'Segoe UI','Malgun Gothic',sans-serif}}main{{max-width:1160px;margin:auto;padding:32px 24px}}
h1{{font-size:32px}}h2{{font-size:18px}}section{{background:white;padding:22px;border:1px solid #d3e3da;border-radius:12px}}
.note{{padding:16px;background:#fff0d2;border-radius:10px}}.charts{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:22px 0}}
table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #d6e3dc;text-align:left}}
th{{background:#edf5f0}}.scroll{{overflow:auto;background:white;padding:15px;margin:20px 0;border-radius:12px}}a{{color:#087d69;margin-right:15px}}
svg{{width:100%;font:11px sans-serif;fill:#61766d}}@media(max-width:700px){{.charts{{grid-template-columns:1fr}}}}
</style><main><p>2026 CAPSTONE · SAME ROUTE / INITIAL BATTERY</p><h1>운전 방식이 배터리에 준 영향</h1>
<p>🔵 기준: 부드러운 가속·제동　🟠 선택: 입력한 운전 방식</p>
<div class="note">{"두 주행 모두 완료했습니다." if completed else "한계로 조기 종료한 주행이 있습니다. 거리와 종료 사유를 먼저 확인하세요: "+escape(manifest["stop_reason"])}
거리·목표 속도·정차 구간·초기 배터리 상태를 맞췄습니다. 가감속 때문에 소요 시간은 다릅니다.</div>
<p>주행 소요 시간: 기준 {duration_label(a["drive_minutes"]*60)} / 선택 {duration_label(b["drive_minutes"]*60)}.
온도·SOC·전압은 모델의 단기 상태, RMS C-rate·전류 제곱 적분·통과 Ah는 사용 부담을 보는 지표입니다.</p>
<div class="scroll"><table><tr><th>지표</th><th>부드러운 기준</th><th>선택 운전</th><th>차이</th><th>단위</th></tr>{entries}</table></div>
<p><a href="team_data/raw_input.csv">비교 운전 원시 입력 CSV · 팩 기준 6열</a>
<a href="team_data/metadata.json">데이터 정의와 비교 정보</a></p>
<p>CSV의 vehicle_id는 기준 운전 baseline과 선택 운전 requested를 구분합니다. 두 시나리오의 시간과 사이클 번호를 새로 이어 붙이거나 독립 실차 두 대라고 해석하지 않습니다. 상세 비교표와 셀 진단은 내부 private 폴더에 보관합니다.</p>
<div class="charts">{plots}</div><section><h2>상태 변화와 영구 열화를 구분합니다</h2>
<p>SOC가 줄었다는 것은 충전량을 사용했다는 뜻이며 SOH가 그만큼 줄었다는 뜻은 아닙니다.
높은 전류와 발열을 비교할 수 있지만 이 모델은 용량 감소·저항 증가·실제 RUL을 예측하지 않습니다. SOH 초기값은 유지됩니다.</p>
<p>급제동에서는 회생으로 받은 전류·에너지와 마찰제동으로 소모한 에너지를 구분합니다.
회생제동은 사용 조건에 따라 배터리 노화에 유리할 수도 있어서, 급제동이라는 이유만으로 무조건 손상값을 더하지 않습니다.
<a href="https://portal.fis.tum.de/en/publications/impact-of-dynamic-driving-loads-and-regenerative-braking-on-the-a/">Keil·Jossen 실험 연구(TUM)</a></p>
<p>현재 맞춤 주행은 실차 자료의 가감속 통계를 적용한 합성 시나리오입니다. 반복 사용 후의 SOH·수명 영향을 보려면 같은 화학계의 노화 시험으로 검증한 모델을 추가해야 합니다.</p></section></main></html>"""
    (output/"report.html").write_text(page,encoding="utf-8")
    for identity in ("baseline","requested"):
        finalize_public_output(output/identity,vehicle_id=identity)
    _combine_comparison_raw(output,manifest["observation_rows"])
    write_json(output/"manifest.json",manifest)
    write_json(output/"team_data/metadata.json",manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default=str(ROOT/"configs/m50t_comparison.json"))
    parser.add_argument("--output")
    args=parser.parse_args()
    output=Path(args.output) if args.output else ROOT/"outputs"/datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
    manifest=compare(read_config(args.config),output,progress=lambda x:print(x,flush=True))
    print("RESULT",output,flush=True);print("STATUS",manifest["status"],flush=True)


if __name__=="__main__":
    main()
