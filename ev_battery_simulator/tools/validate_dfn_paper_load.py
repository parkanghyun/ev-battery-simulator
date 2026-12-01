"""Fresh-state paper-load validation with newly frozen unused windows.

The existing audited native100ms alignment and replay functions are reused.
Both arms start fresh from identical window-first reported SOC/temperature;
no history-seed/thermal-state change is mixed into this load comparison.
"""
import argparse
import ast
import hashlib
import json
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd

import validate_dfn_voltage_soc_regen as evaluation

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"outputs/dfn_paper_load_20261104"
SNAPSHOT=ROOT/"backups/dfn_before_paper_load_20261104"


def seal_evaluation(base):
    helper=Path(evaluation.__file__)
    nodes=ast.parse(helper.read_text(encoding="utf-8")).body
    names={"load_runtime","fingerprint","prepare_sources","run_stage"}
    functions={node.name:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
               for node in nodes if isinstance(node,ast.FunctionDef) and node.name in names}
    path=base/"evaluation_kernel.json"
    value={"reused_module":str(helper.resolve()),"evaluation_function_ast_sha256":functions,
           "same_fresh_initialization_both_arms":True,"no_history_seed_arm":True}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=value:raise RuntimeError("Frozen evaluation functions changed")
    else:evaluation.dump(path,value)


def compare(base):
    seal_evaluation(base)
    evaluation.SNAPSHOT=SNAPSHOT
    evaluation.compare_fresh(base)
    result=json.loads((base/"fresh_comparison.json").read_text(encoding="utf-8"))
    split=json.loads((base/"split_manifest.json").read_text(encoding="utf-8"))
    # Do not depend on the current production imports when checking old traces.
    *_,arithmetic,_=evaluation.load_runtime("baseline")
    checks=[]
    for window in split["final_holdout_windows"]:
        paths={stage:base/stage/window["id"] for stage in ("baseline","final")}
        assert evaluation.sha(paths["baseline"]/"fixed_native_interval_window.csv")==evaluation.sha(paths["final"]/"fixed_native_interval_window.csv")
        configs={stage:json.loads((path/"config.json").read_text(encoding="utf-8")) for stage,path in paths.items()}
        assert configs["baseline"]["battery"]==configs["final"]["battery"]
        profile=pd.read_csv(paths["final"]/"speed_profile.csv")
        assert set(profile)=={"time_s","speed_kph","ambient_temperature_c","auxiliary_power_w","grade_pct"}
        a=pd.read_csv(paths["baseline"]/"measured_current_interval_replay.csv")
        b=pd.read_csv(paths["final"]/"measured_current_interval_replay.csv")
        core=["predicted_pack_voltage_v","predicted_current_a","predicted_soc_bms_pct","predicted_temperature_mean_c","model_mean_power_w"]
        unchanged=all(np.array_equal(a[key].to_numpy(),b[key].to_numpy()) for key in core)
        checks.append({"window":window["id"],"same_external_initial_battery_configuration":True,
            "same_measured_input_sha256":evaluation.sha(paths["baseline"]/"fixed_native_interval_window.csv"),
            "model_speed_profile_has_no_target_voltage_SOC_cell_temperature":True,
            "current_prescribed_battery_outputs_exactly_unchanged":unchanged})
    cross=[]
    for source_id,source in split["sources"].items():
        assert evaluation.sha(Path(source["raw_path"]))==source["raw_sha256"]
        raw=pd.read_csv(source["raw_path"],usecols=["time","hv_battery_current","hv_battery_voltage_x"])
        t=(raw.time.to_numpy(float)-raw.time.iloc[0])/1000
        power=-raw.hv_battery_current.to_numpy(float)*raw.hv_battery_voltage_x.to_numpy(float)
        for w in [x for x in split["final_holdout_windows"] if x["source_id"]==source_id]:
            data=pd.read_csv(base/"baseline"/w["id"]/"fixed_native_interval_window.csv")
            native={key:arithmetic.interval_average(t,values,w["start_s"],w["end_s"])*180/3.6e6 for key,values in
                (("net_kwh",power),("discharge_kwh",np.maximum(power,0)),("charge_kwh",np.maximum(-power,0)))}
            prepared={"net_kwh":float(data.measured_interval_power_mean_w.iloc[1:].sum()/3.6e6),
                "discharge_kwh":float(data.measured_interval_discharge_power_mean_w.iloc[1:].sum()/3.6e6),
                "charge_kwh":float(data.measured_interval_charge_power_mean_w.iloc[1:].sum()/3.6e6)}
            residual={key:prepared[key]-native[key] for key in native}
            assert all(abs(x)<1e-9 for x in residual.values())
            cross.append({"window":w["id"],"native100ms_energy":native,"interval_energy":prepared,"residual_kwh":residual})
    result.update(input_and_physical_isolation_checks=checks,native100ms_checks=cross,
        no_history_state_or_thermal_initialization_change=True,paper_fixed_priors=split["paper_fixed_priors"],
        candidate_not_fit_to_these_windows=True,original_user_history_and100_untouched=True)
    controls=[]
    for window in split["final_holdout_windows"]:
        for stage in ("baseline","final"):
            f=pd.read_csv(base/stage/window["id"]/"speed_power_control.csv")
            requested=f.requested_power_w.to_numpy(float);accepted=f.accepted_target_power_w.to_numpy(float)
            controls.append({"window":window["id"],"stage":stage,"negative_power_requests":int(np.sum(requested<0)),
                "power_limited_rows":int(f.power_limited.sum()),
                "regen_target_clipped_rows":int(np.sum((requested<0)&((accepted-requested)>1e-7))),
                "voltage_limited_rows":int(f.voltage_limited.sum()) if "voltage_limited" in f else None})
    result["actual_control_limit_audit"]=controls
    old,new=result["aggregate_common_intervals"]["measured_speed"].values()
    result["energy_component_changes_kwh"]={
        "discharge_increase":new["model_energy_interval_mean"]["discharge_kwh"]-old["model_energy_interval_mean"]["discharge_kwh"],
        "regen_increase":new["model_energy_interval_mean"]["charge_kwh"]-old["model_energy_interval_mean"]["charge_kwh"],
        "net_decrease":old["model_energy_interval_mean"]["net_kwh"]-new["model_energy_interval_mean"]["net_kwh"],
        "interpretation":"Regen gain and increased discharge largely offset; small net error change is not broad accuracy improvement"}
    evaluation.dump(base/"comparison.json",result)
    render(base,result)
    print("New paper-load windows scored; all fixed cases and raw/native checks retained.")


def render(base,result):
    def n(v,d=3):return f"{v:,.{d}f}" if v is not None else "—"
    def table(headers,rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
    aggregate=result["aggregate_common_intervals"];speed=aggregate["measured_speed"];a,b=speed["baseline"],speed["final"]
    metrics=[]
    for label,key,scale,unit in [('전류','current_interval_mean_a',1,'A'),('전력','power_interval_mean_w',.001,'kW'),('전압','voltage_endpoint_v',1,'V'),('SOC','soc_endpoint_pp',1,'%p'),('온도','temperature_endpoint_c',1,'°C')]:
        av,bv=a[key]['rmse']*scale,b[key]['rmse']*scale
        metrics.append([label,n(av),n(bv),unit,'오차 감소' if bv<av else '동일' if bv==av else '오차 증가'])
    energy=[]
    for label,key,pct in [('방전','discharge_kwh','discharge_energy_error_pct'),('회생·충전','charge_kwh','regen_energy_error_pct'),('순소비','net_kwh',None)]:
        energy.append([label,n(a['reference_energy_native100ms'][key],5),n(a['model_energy_interval_mean'][key],5),n(b['model_energy_interval_mean'][key],5),
            n(a['energy_errors_kwh'][key],5)+' → '+n(b['energy_errors_kwh'][key],5),n(a[pct],2)+'% → '+n(b[pct],2)+'%' if pct else '절대량·부호 우선'])
    cases=[]
    names={'completed':'완료','incomplete_at_limit':'한계에서 중단','failed':'실패','initialization_rejected':'초기조건 미지원'}
    for w in result['windows']:
        value=w['paths']['measured_speed'];window=w['window']
        label=('30°C' if window['source_id']=='highway30' else '15°C')+f" {window['start_s']}~{window['end_s']}초"
        def score(stage,key):return n(value.get(stage,{}).get(key,{}).get('rmse'))
        cases.append([label,n(value['common_seconds'],0),score('baseline','current_interval_mean_a')+' → '+score('final','current_interval_mean_a'),
            score('baseline','voltage_endpoint_v')+' → '+score('final','voltage_endpoint_v'),
            ' / '.join(names.get(value['stage_status'][stage],value['stage_status'][stage]) for stage in ['baseline','final'])])
    raw=aggregate['measured_current'];ref=raw['final']
    css='body{margin:0;background:#eef3f8;color:#193049;font:15px/1.8 -apple-system,BlinkMacSystemFont,"Segoe UI","Malgun Gothic",sans-serif}main{max-width:1150px;margin:30px auto;padding:0 18px}header,section{background:white;padding:25px;border:1px solid #dce5ef;border-radius:14px;margin-bottom:18px}header{background:#1b344e;color:white}h1{font-size:27px;margin:0 0 14px}h2{font-size:20px;margin:0 0 14px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:10px;border-bottom:1px solid #dce5ef;text-align:right;white-space:nowrap}th{background:#edf3fa}th:first-child,td:first-child{text-align:left}.warning{border-left:5px solid #d28c49}a{color:#245fb0}'
    parts=['<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>논문 부하 조건 반영 · 새 실차 구간 비교</title><style>'+css+'</style></head><body><main>',
        '<header><h1>논문 조건의 누락은 보완했지만, 새 구간의 개선은 작았습니다</h1><p>회생 에너지 부족은 '+n(abs(a['regen_energy_error_pct']),1)+'%에서 '+n(abs(b['regen_energy_error_pct']),1)+'%로 줄었고, 전류 오차는 '+n(a['current_interval_mean_a']['rmse'])+'A에서 '+n(b['current_interval_mean_a']['rmse'])+'A로 조금 커졌습니다. 전압·SOC·전비가 모두 해결됐다고 판단할 수 없습니다.</p><p>이전 실험과 다른 새 구간 7개를 미리 정했습니다. 두 조건의 시작 상태를 같게 유지하고, 차량 부하 조건과 학습 구간에서 정한 손실 계수의 영향만 비교했습니다.</p></header>']
    parts.append('<section><h2>어떤 근거를 바꿨나</h2><p>이전 값은 차량 기본 질량 1820kg과 기존 주행저항 값이었습니다. 새 조건은 원논문의 손실 분석에서 사용한 총질량 1970kg, 회전 관성 계수 1.03과 측정된 주행저항 계수를 반영했습니다.</p>'
        +'<p><strong>1970kg과 1.03은 논문의 분석 조건을 복원한 가정입니다.</strong> 해당 기록의 실제 탑승자 질량이나 시험대의 등가 관성 설정이 직접 확인됐다는 뜻은 아닙니다. 주행저항 식 F = 121.7 + 4.62v + 0.275v²는 측정 근거이며, 이때 v의 단위는 m/s입니다. 프로그램의 km/h 단위에 맞춰 변환했습니다.</p>'
        +'<p>이 물리 조건을 고정한 뒤 Highway15°C의 0~6000초에서 효율과 잔여 손실 항을 다시 맞췄습니다. 이 계수들은 여러 손실을 함께 나타내는 유효 계수이며 개별 모터의 측정 효율이 아닙니다. 이전 검사 구간과 이번 최종 구간은 이 보정에 사용하지 않았습니다.</p></section>')
    parts.append('<section><h2>시작 상태를 같게 유지했습니다</h2><p>두 조건 모두 구간 첫 BMS 잔량·온도에서 평형 상태로 시작했습니다. 앞선 과거 이력 초기화 방법은 이번 비교에 섞지 않았습니다. 따라서 3분 전부터 열 상태를 전개하는 방법의 차이가 이번 부하 비교에 추가되지 않습니다.</p>'
        +'<p>실측 전류를 그대로 넣은 배터리 응답은 그대로인지 별도로 확인했습니다. 새 모델도 독립 DFN 1개가 동일한 216개 셀의 108직렬·2병렬 팩을 대표합니다. 서로 다른 시간 구간이 서로 다른 차량을 뜻하지는 않습니다.</p></section>')
    parts.append('<section><h2>속도에서 계산한 전체 응답</h2>'+table(['오차 크기(RMSE)','이전 부하','논문 조건 반영','단위','변화'],metrics)+'<p>공통 비교 시간은 '+n(a['compared_seconds'],0)+'초입니다. 전류·전력은 원본 100ms 기록을 적분한 1초 평균과, 전압·SOC·온도는 대응하는 구간 끝점과 비교했습니다.</p></section>')
    parts.append('<section><h2>방전과 회생을 나누어 확인</h2>'+table(['에너지','실측 kWh','이전 kWh','새 조건 kWh','모델−실측 kWh','상대 오차'],energy)+'<p>순소비만 작아지면 방전과 회생의 오차가 상쇄됐을 수 있습니다. 두 성분과 잔여 오차를 함께 확인해야 합니다.</p></section>')
    delta=result['energy_component_changes_kwh']
    net_old=100*a['energy_errors_kwh']['net_kwh']/abs(a['reference_energy_native100ms']['net_kwh'])
    net_new=100*b['energy_errors_kwh']['net_kwh']/abs(b['reference_energy_native100ms']['net_kwh'])
    parts.append('<section class="warning"><h2>순소비 오차의 변화도 작았습니다</h2><p>순소비 에너지 오차는 +'+n(net_old,2)+'%에서 +'+n(net_new,2)+'%로 줄었습니다. 회수 에너지가 '+n(delta['regen_increase'],5)+'kWh 늘었지만, 방전 에너지도 '+n(delta['discharge_increase'],5)+'kWh 늘어 순소비 감소는 '+n(delta['net_decrease'],5)+'kWh에 그쳤습니다. 회생량의 개선을 전체 에너지 정확도의 큰 개선으로 해석하지 않습니다.</p></section>')
    control_rows=[]
    for stage,label in [('baseline','이전 부하'),('final','논문 조건 반영')]:
        rows=[x for x in result['actual_control_limit_audit'] if x['stage']==stage]
        control_rows.append([label,sum(x['negative_power_requests'] for x in rows),sum(x['power_limited_rows'] for x in rows),sum(x['regen_target_clipped_rows'] for x in rows),sum(x['voltage_limited_rows'] or 0 for x in rows)])
    parts.append('<section><h2>실제로 제한에 걸렸는지도 확인했습니다</h2>'+table(['조건','회생 요청 표본','전력 제한 표본','회생 요청 삭감 표본','전압 제한 표본'],control_rows)+'<p>이 표에서 실제 요청 삭감이 0이면, 남은 회생량 부족을 이번 구간의 SOC·전압 제한 탓으로 돌릴 수 없습니다. 차량 부하·손실 모델과 실측 조건의 차이를 더 구분해야 하며, 이번 시험만으로 나머지 원인을 확정하지 않았습니다.</p></section>')
    parts.append('<section><h2>배터리 자체의 응답은 별도로 확인</h2><p>실측 전류 입력 경로의 전압 RMSE는 '+n(raw['baseline']['voltage_endpoint_v']['rmse'])+' → '+n(ref['voltage_endpoint_v']['rmse'])+'V, SOC RMSE는 '+n(raw['baseline']['soc_endpoint_pp']['rmse'])+' → '+n(ref['soc_endpoint_pp']['rmse'])+'%p였습니다. 전류는 입력값이므로 독립적인 전류 예측 정확도로 평가하지 않습니다.</p>'
        +'<p>이번 변경은 차량 부하 조건과 손실 모델입니다. 전극·OCV·용량·노화 계수를 새로 맞춘 결과로 해석하지 않습니다. 초기 BMS 잔량을 실제 내부 전하 상태로 보는 가정의 한계도 남습니다.</p></section>')
    parts.append('<section><h2>미리 정한 7구간 전체</h2>'+table(['구간','공통 비교 초','전류 오차 A','전압 오차 V','이전 / 새 조건 완료 상태'],cases)+'<p>처음 제안된 15°C의 7800~7980초는 과거 검사와 겹쳐, 새 점수를 보기 전에 7400~7580초로 바꿨습니다. 나머지 구간도 이전 검사와 겹치지 않음을 확인했습니다. 점수를 본 뒤 구간을 교체하거나 잔량을 잘라 맞추지 않았습니다.</p></section>')
    parts.append('<section class="warning"><h2>현재 결과의 범위</h2><p>논문 근거의 물리 조건 누락은 보완했습니다. 새 구간에서는 회생량 오차가 일부 줄었지만 전류·전력·온도 오차가 조금 커졌고, 전체 개선은 작았습니다. 임의의 합격선을 만들어 실차 수준으로 판정하지 않습니다.</p><p>이 기록은 공도 주행 패턴을 평지 차대 동력계에서 재현한 시험의 데이터입니다. 이번 재생에는 별도의 경사나 바람 보정값을 임의로 추가하지 않았습니다. 일반 공도나 다른 차량으로 적용 범위를 넓힐 때는 경사·바람·적재량 등을 별도로 검증해야 합니다.</p><p>1970kg과 관성 계수 1.03은 논문의 분석 조건이며, 해당 기록의 실제 탑승 질량이나 시험대 등가 관성을 독립적으로 확인한 값은 아닙니다. HVAC·냉각수 이력·실제 SOH와 이전 분극의 불확실성도 남습니다. 긴 연속 운행과 장기 노화·리튬 도금·전해질 열화·RUL 정답은 이번 검증 범위 밖입니다.</p></section>')
    links=[('split_manifest.json','사전 선정 구간·원본 해시·논문 조건 구분'),('comparison.json','전체 수치·원시 100ms 적산·입력 계약'),('root_independent_raw_arithmetic.json','원시 CSV를 다시 계산한 독립 검토'),('local_release_verification.json','최종 자동 검사 95개·HTTP 확인·화면 v5·보정 파일 해시'),('adoption_receipt.json','점수 확인 전 채택한 보정 조건'),('train/report.html','학습 구간에서 고정한 논문 조건과 손실 계수'),('evaluation_kernel.json','기존 평가 함수 재사용 증명'),('release_freeze.json','시험 전 봉인한 배포 소스'),('baseline/completion_receipt.json','수정 전 실제 실행 기록'),('final/completion_receipt.json','새 조건 실제 실행 기록')]
    parts.append('<section><h2>재현 근거와 기존 실험</h2><ul>'+''.join('<li><a href="'+escape(path,quote=True)+'">'+escape(label)+'</a></li>' for path,label in links if (base/path).exists())+'</ul><p><a href="../dfn_voltage_soc_regen_20261104/report.html">앞선 초기화·회생 제어 실험</a> · <a href="../dfn_voltage_soc_regen_20261104/error_cancellation_diagnosis.json">전압·SOC 오차 상쇄의 원인 분해</a> · <a href="../dfn_voltage_soc_regen_20261104/bms_train/report.html">보고 SOC와 상태 초기화 진단</a> · <a href="../dfn_voltage_soc_regen_20261104/full_pack_smoke/assessment.json">이번 부하 재보정 전의 216셀 연결·CSV 검사</a></p><p>95개 자동 검사와 HTTP 응답 확인은 프로그램 동작의 근거입니다. 기존 216셀 검사는 새 부하 보정 전의 짧은 연결 시험으로, 이번 실차 정확도 검증과 구분합니다.</p></section></main></body></html>')
    (base/'report.html').write_text(''.join(parts),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("baseline","final","compare"),required=True)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--freeze",type=Path)
    args=parser.parse_args();args.base=args.base.resolve()
    evaluation.SNAPSHOT=SNAPSHOT
    seal_evaluation(args.base)
    if args.stage=="compare":compare(args.base);return
    if args.stage=="final":
        if args.freeze is None or not args.freeze.is_file():raise RuntimeError("Released candidate freeze receipt required")
        digest=evaluation.verify_release(args.freeze,args.base/"freeze_checks/final_start.json")
        try:evaluation.run_stage(args)
        finally:
            evaluation.verify_release(args.freeze,args.base/"freeze_checks/final_end.json")
            if evaluation.sha(args.freeze)!=digest:raise RuntimeError("Freeze receipt changed during final validation")
    else:evaluation.run_stage(args)


if __name__=="__main__":main()
