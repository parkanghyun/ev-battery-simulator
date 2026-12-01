"""Generate a standalone, inspectable evidence report. Plotting is optional at runtime."""
import base64
import csv
from html import escape
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"calibration"


def load(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def main():
    summary=load("validation_summary.json")
    vehicle=load("id3_vehicle.json")
    quality=json.loads((ROOT/"datasets/tum_uds/prepared/quality.json").read_text())
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.alpha":.2})
    fig,axes=plt.subplots(3,2,figsize=(13,9),layout="constrained")
    for col,(filename,title) in enumerate([
        ("Highway_15deg_1s_comparison.csv","Reference highway (last 40% held out)"),
        ("Fast_charging_40-80_VW_warm_1s_comparison.csv","Separate 40-80% charge (held out)")]):
        with (OUT/filename).open(encoding="utf-8") as handle:
            records=list(csv.DictReader(handle))
        x=[float(r["timestamp_s"])/60 for r in records]
        for row,(measured,pred,label) in enumerate([
            ("measured_pack_voltage_v","predicted_pack_voltage_v","Pack voltage (V)"),
            ("measured_temperature_c","predicted_temperature_c","Mean battery temperature (C)"),
            ("measured_soc_pct","predicted_soc_bms_pct","BMS SOC (%)")]):
            ax=axes[row,col]
            ax.plot(x,[float(r[measured]) for r in records],color="#21638d",lw=1,label="Measured")
            ax.plot(x,[float(r[pred]) for r in records],color="#d27d20",lw=1,label="PyBaMM")
            if col==0:
                ax.axvspan(0,vehicle["highway_train_end_s"]/60,color="#929e9b",alpha=.13,label="Training interval")
            ax.set_ylabel(label);ax.set_xlabel("Elapsed time (min)")
            if row==0:
                ax.set_title(title);ax.legend(fontsize=8)
    fig.savefig(OUT/"reference_comparison.png",dpi=160)
    plt.close(fig)
    image=base64.b64encode((OUT/"reference_comparison.png").read_bytes()).decode()
    id1=summary["id1_holdout"]
    mean_soc=statistics.mean(t["soc_pp"]["mae"] for t in id1)
    mean_v=statistics.mean(t["pack_voltage_v"]["mae"] for t in id1)
    end_soc=statistics.mean(abs(t["endpoint_soc_error_pp"]) for t in id1)
    h=summary["highway"]["holdout"]
    c=summary["charging_holdout"]["holdout"]
    table=""
    for label,m in [("고속도로 후반 40%",h),("별도 40→80% 충전",c)]:
        table+=f'<tr><td>{label}</td><td>{m["pack_voltage_v"]["mae"]:.3f} V</td><td>{m["soc_pp"]["mae"]:.3f} %p</td><td>{m["temperature_c"]["mae"]:.3f} °C</td></tr>'
    table+=f'<tr><td>ID1 이후 주행 {len(id1)}개 (구간별 MAE의 평균)</td><td>{mean_v:.3f} V</td><td>{mean_soc:.3f} %p</td><td>검증하지 않음</td></tr>'
    idrows="".join(f'<tr><td>{t["session"]}</td><td>{t["seconds"]:g}</td><td>{t["pack_voltage_v"]["mae"]:.3f}</td><td>{t["soc_pp"]["mae"]:.3f}</td><td>{t["endpoint_soc_error_pp"]:+.3f}</td></tr>' for t in id1)
    inventory=list(csv.DictReader((ROOT/"datasets/tum_uds/audit/signal_inventory.csv").open(encoding="utf-8-sig")))
    invkeys=list(inventory[0])
    invtable="<tr>"+"".join(f"<th>{escape(k)}</th>" for k in invkeys)+"</tr>"
    invtable+="".join("<tr>"+"".join(f"<td>{escape(str(r[k]))}</td>" for k in invkeys)+"</tr>" for r in inventory)
    manifest=dict(id1_holdout_trip_count=len(id1),id1_mean_trip_voltage_mae_v=mean_v,
        id1_mean_trip_soc_mae_pp=mean_soc,id1_mean_endpoint_soc_absolute_error_pp=end_soc,
        reference_highway=h,reference_charging=c)
    (OUT/"headline_metrics.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ID.3 / ID1 실측 보정 보고서</title><style>
body{{margin:0;background:#f0f5f3;color:#193c36;font:15px/1.7 'Segoe UI','Malgun Gothic',sans-serif}}main{{max-width:1150px;margin:auto;padding:35px 25px}}
h1{{font-size:35px;line-height:1.3}}section{{background:white;padding:24px;border:1px solid #d2e3da;border-radius:12px;margin:22px 0}}
h2{{font-size:21px;margin:0 0 14px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px 11px;border-bottom:1px solid #dce7e2;text-align:left}}th{{background:#eef6f1}}.scroll{{overflow:auto}}
.note{{background:#fff0d2;padding:16px;border-radius:9px}}a{{color:#087d69}}img{{width:100%;height:auto}}code{{overflow-wrap:anywhere}}.muted{{color:#60776e}}
</style><main><p class="muted">2026 CAPSTONE · LOCAL CALIBRATION EVIDENCE</p><h1>ID.3 실측 자료로 맞춘<br>PyBaMM EV 배터리 시뮬레이터</h1>
<p>108S2P · 216개 물리 셀 · 9모듈 · 셀 정격 78Ah · NMC/흑연 · 58kWh급 차량 플랫폼.</p>
<div class="note">보정된 가상 데이터 생성기입니다. OEM BMS·냉각 제어기나 배터리 수명까지 검증한 디지털트윈은 아닙니다.
ID1 원본에는 팩 전류·셀 전압·SOH가 없습니다. 사진의 항목은 모두 출력하지만, 없는 원본 항목은 실측값으로 표시하지 않습니다.</div>
<section><h2>남겨둔 기록에서 확인한 오차</h2><table><tr><th>검증 구간</th><th>팩 전압 MAE</th><th>BMS SOC MAE</th><th>온도 MAE</th></tr>{table}</table>
<p>MAE는 절대오차 평균, %p는 SOC 퍼센트포인트입니다. 서로 다른 행은 입력 조건이 다릅니다.</p>
<p><strong>참조 고속도로·충전:</strong> 실측 전류를 입력해 셀 전압·열 모델을 확인했습니다. 초기 BMS SOC와 온도만 초기조건으로 사용하고 이후 실측 전압·SOC·온도를 되먹임하지 않습니다.</p>
<p><strong>ID1:</strong> 실측 속도·외기온·보조전력만 주행 입력으로 사용하고 전류부터 모델이 계산합니다. 기울기와 바람은 없어 평지로 가정했습니다.
종료 SOC 절대오차는 구간별 평균 {end_soc:.3f}%p입니다. 초기 온도는 유효한 최고온도 기록, 없으면 외기온으로 정했습니다.</p>
<p>48개 선별 구간은 시간순 70/30으로 먼저 나눈 뒤 각 집합 안에서 균등 추출했습니다. 초기 31개는 보정, 이후 17개 중 14개는 평가에 사용했습니다.
나머지 3개는 초기 SOC·외기온이 현재 실행 범위 밖이라 제외했습니다. 짧고 신호가 연속적인 구간의 결과이므로 전체 ID1·모든 차량으로 일반화하지 않습니다.</p>
<img src="data:image/png;base64,{image}" alt="실측과 예측의 전압, 온도, SOC 비교. 회색은 보정 구간.">
</section><section><h2>보정 전후의 차량 전력</h2>
<p>동일 ID.3 제원에서 효율·추가 부하를 맞추기 전과 후를 비교했습니다. 참조 고속도로 후반의 전력 MAE는
{vehicle["metrics"]["holdout"]["before"]["power_mae_kw"]:.3f} → {vehicle["metrics"]["holdout"]["calibrated"]["power_mae_kw"]:.3f} kW입니다.
기존 96S40P 가상 차량과의 정확도 비교 수치는 아닙니다.</p>
<p>질량 1,820kg, 공개 도로저항 계수 f₀=110N, f₁=0.855N/(km/h), f₂=0.02445N/(km/h)²를 사용했습니다.
효율과 약 {vehicle["auxiliary_offset_w"]:.0f}W의 추가 부하는 실효 보정값이며, 부품별 측정 효율·실제 HVAC 전력으로 해석하면 안 됩니다.</p>
</section><section><h2>무엇을 어떻게 맞췄나</h2><ol>
<li>셀 pOCV 충전·방전 곡선을 평균하여 SOC-OCV 표를 생성했습니다. 셀 정격 78Ah와 실측 저율 용량은 구분합니다.</li>
<li>0·20·40°C, SOC 10~90%, ±0.5C HPPC로 빠른 R₀/R₁/C₁을 맞췄습니다. 표 밖은 끝값을 유지하며 검증 범위로 보지 않습니다.</li>
<li>참조 고속도로 앞 60%와 별도 0→100% 충전으로 느린 RC 분극, 초기 SOC 관측 변환, 열 계수를 맞췄습니다.
초기 저전류 전압을 OCV로 근사한 SOC 변환이므로 OEM 알고리즘이 아닙니다.</li>
<li>장시간 충전의 냉각을 근사하도록 25°C 위에서 열을 제거하며 팩 기준 최대 5.4kW로 제한했습니다. 냉각 전력의 별도 전기적 결합과 히터는 없습니다.</li>
<li>10→80% 충전은 개발 진단에 사용했고, 별도 40→80% 기록은 최종 확인용으로 남겼습니다. 파일별 절대 시간이 달라 동일 구간 중복이 아닙니다.</li></ol>
</section><section><h2>ID1 원본을 직접 확인한 결과</h2><p>원본 {quality["source_rows"]:,}행, 실제 신호 ID 15개.
시각은 원본에 시간대가 없는 값이어서 UTC로 단정하지 않았습니다. 원본 파일은 수정하지 않았습니다.</p>
<p>전압 250~470V, 속도 0~170km/h 등 명시한 범위 밖과 1초 안의 전압 폭 40V 초과 구간을 제외했습니다.
속도 807개, 전압 441개, SOC 2개 등의 원본 값을 제외했습니다. 범위 안에 남은 센서 오류까지 모두 해결했다는 의미는 아닙니다.
서로 다른 시각의 신호는 과거 방향으로만 연결하고 허용 간격을 넘으면 결측으로 둡니다.</p>
<div class="scroll"><table>{invtable}</table></div></section>
<section><h2>사진의 출력 항목과 실제 근거</h2><table><tr><th>출력</th><th>구현·한계</th></tr>
<tr><td>팩 V/I, BMS SOC, 누적 Ah/kWh</td><td>PyBaMM 전압·전류와 전류/전력 적분. 누적값은 세션 시작 기준.</td></tr>
<tr><td>표시 SOC</td><td>여유 구간 변환·필터 예제. 실제 ID.3 계기판 알고리즘 검증 없음.</td></tr>
<tr><td>최고·최저 배터리 온도, 9개 모듈 온도</td><td>열 모델 대표값. 기본값에서 모듈들은 동일, 실제 공간 분포 검증 없음.</td></tr>
<tr><td>셀 전압 목록·최고·최저·번호</td><td>108개 직렬 측정 그룹. 모듈 내부 동일 셀·병렬 균등전류 가정. 216개 셀을 따로 푼 것이 아님.</td></tr>
<tr><td>BMS SOH</td><td>초기 추정값 유지. 실차 SOH·노화·RUL 정답을 만들어내지 않음.</td></tr>
<tr><td>충전 상태·AC/DC·속도·주행거리</td><td>조건과 제어기 상태, 속도 적분. 충전기는 CC/CV에 해당하는 제한·테이퍼 근사.</td></tr></table></section>
<section><h2>노션 데이터셋 검토와 출처</h2><p><a href="https://app.notion.com/p/3db8df1f4d7a80ffbb39c8f57ca1696e">사용자 노션 데이터셋 목록</a>의 MATR/Stanford, BMW i3, MIT-BIT, TU Berlin LG HE4, KIT 자료를 검토했습니다.
화학계·셀 형식·차량이 다른 노화 상수를 섞지 않고, 이번에는 같은 ID.3 공개 셀·차량 측정을 추가 사용했습니다.
다른 자료는 향후 별도 화학계나 노화 검증에 사용할 수 있으나 이번 정확도의 근거는 아닙니다.</p>
<ul><li><a href="https://github.com/TUMFTM/electric-vehicle-uds-dataset">Schreiber 등, 실차 UDS ID1 원본</a> — CC BY-NC 4.0. 원본 SHA256은 datasets/tum_uds/raw의 provenance 참조.</li>
<li><a href="https://mediatum.ub.tum.de/1656314">Wassiliadis 등, ID.3 셀·차량 실측 데이터</a> /
<a href="https://doi.org/10.1016/j.etran.2022.100167">eTransportation 12 (2022) 100167</a> — 원본별 URL·SHA256은 .source.json에 저장.</li>
<li><a href="https://github.com/TUMFTM/TruckBatteryDesign">TUM 공개 OCV·RC 식별 방법</a>을 참고하여 Python으로 직접 구현. 내려받은 MATLAB 코드를 실행하지 않았습니다.</li></ul></section>
<section><h2>ID1 평가 구간별 결과</h2><div class="scroll"><table><tr><th>구간</th><th>초</th><th>전압 MAE V</th><th>SOC MAE %p</th><th>종료 SOC 오차 %p</th></tr>{idrows}</table></div>
<p class="muted">계수 JSON, 원본 출처·해시, 비교 CSV와 검증 요약 JSON을 프로젝트에 함께 저장했습니다.
같은 원본 팩·셀에서 나온 데이터는 팀원 모델의 학습/시험에 나눠 섞지 마세요.</p></section></main></html>"""
    (OUT/"report.html").write_text(page,encoding="utf-8")
    print(OUT/"report.html",flush=True)


if __name__=="__main__":
    main()
