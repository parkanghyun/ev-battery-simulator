"""TRAIN-only BMS capacity diagnosis and causal state-history experiment.

Production code, legacy mappings, physical aging and user histories are never
modified. Two capacity priors are declared before evaluation. Initial low-load
points are not declared relaxed OCV. No voltage offset or per-sample correction
is fitted. Native DFN OCV and the E78 calibration coordinate are audited first.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,sys,time,traceback
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'ev_battery_electrochemical'))
from evsim.battery import create_pack
from evsim.config import read_config
from evsim.signals import ObservationLayer

OUT=ROOT/'outputs/dfn_voltage_soc_regen_20261104/bms_train'

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def error(pred,truth):
    e=np.asarray(pred)-np.asarray(truth)
    return dict(n=len(e),rmse=float(np.sqrt(np.mean(e*e))),bias=float(np.mean(e)),mae=float(np.mean(abs(e))))

def cumah(t,current):
    return np.r_[0.,np.cumsum((current[1:]+current[:-1])/2*np.diff(t)/3600)]

def native_ocv_audit():
    import pybamm
    from echem.e78_parameters import build_e78_candidate,apply_e78_dynamic_fit
    p,identity,meta=build_e78_candidate();p,identity,meta=apply_e78_dynamic_fit(p,identity,meta)
    old=json.loads((ROOT/'calibration/id3_cell.json').read_text(encoding='utf-8'))
    definition=identity['initial_stoichiometry_definition'];rows=[]
    for z in [.05,.1,.2,.4,.6,.8,.95]:
        x,y=pybamm.lithium_ion.get_initial_stoichiometries(z,p);x,y=float(x),float(y)
        expression=p['Positive electrode OCP [V]'](y)-p['Negative electrode OCP [V]'](x)
        u=float(np.asarray(expression.evaluate() if hasattr(expression,'evaluate') else expression).reshape(-1)[0])
        measured=float(np.interp(z,old['soc_nodes'],old['ocv_v']))
        rows.append(dict(input_soc=z,e78_electrode_coordinate_soc=(x-definition['x_0'])/(definition['x_100']-definition['x_0']),
            native_ocv_v=u,measured_curve_ocv_same_soc_v=measured,pack_equivalent_difference_v=108*(u-measured)))
    pd.DataFrame(rows).to_csv(OUT/'native_ocv_coordinate_audit.csv',index=False)
    return rows

def prepare():
    path=ROOT/'datasets/id3_reference/Highway_15deg.csv'
    header=pd.read_csv(path,nrows=0).columns
    columns=['time','hv_battery_current','hv_battery_voltage_x','hv_soc']+[c for c in header if c.startswith('pack_temp_')]
    raw=pd.read_csv(path,nrows=60000,usecols=columns)
    t=(raw.time-raw.time.iloc[0]).to_numpy()/1000;i=-raw.hv_battery_current.to_numpy();soc=raw.hv_soc.to_numpy()
    assert len(raw)==60000 and t[-1]<6000 and np.allclose(np.diff(t),.1)
    temp=raw[[c for c in raw if c.startswith('pack_temp_')]].where(lambda x:(x>=-20)&(x<=70)).mean(axis=1).to_numpy()
    ah=cumah(t,i);sample=np.arange(0,len(raw),10)
    reference=soc[0]-100*ah/148.53082069872406
    jump_index=np.flatnonzero(np.diff(soc)>.2)+1
    jumps=pd.DataFrame(dict(time_s=t[jump_index],soc_before_pct=soc[jump_index-1],soc_after_pct=soc[jump_index],
        soc_step_pp=soc[jump_index]-soc[jump_index-1],current_a=i[jump_index],
        net_signed_ah_since_initial=ah[jump_index],from_initial_coulomb_soc_pct=reference[jump_index],
        pack_voltage_v=raw.hv_battery_voltage_x.to_numpy()[jump_index]))
    jumps.to_csv(OUT/'positive_bms_soc_jumps_train.csv',index=False)
    dump(OUT/'bms_jump_quality_diagnosis.json',dict(scope='TRAIN causal diagnosis, not a SOC/voltage correction',
        initial_soc_pct=float(soc[0]),usable_capacity_ah=148.53082069872406,
        bms_soc_max_minus_coulomb_soc_pp=float(np.max(soc-reference)),
        bms_soc_max_minus_coulomb_time_s=float(t[np.argmax(soc-reference)]),
        positive_steps_ge_0_2_count=len(jumps),positive_steps_with_discharge_count=int(sum(i[jump_index]>0)),
        jump_examples=jumps.sort_values('soc_step_pp',ascending=False).head(5).to_dict('records'),
        from3000to3500=dict(observed_soc_change_pp=float(soc[35000]-soc[30000]),
            net_discharge_ah=float(ah[35000]-ah[30000]),coulomb_soc_change_pp=float(reference[35000]-reference[30000])),
        recalibration_or_signal_behavior='Reported BMS re-estimation/scale change or signal behavior remains unverified; not physical capacity gain during discharge',
        coulomb_basis_not_ground_truth='Initial BMS anchor, current accuracy and assumed capacity remain uncertain; this is a model reference, not measured trueSOC',
        oem_sensor_fault_identified=False,physical_model_values_not_adjusted_to_these_jumps=True))
    unrestricted=least_squares(lambda p:p[0]-100*ah[sample]/p[1]-soc[sample],[96.,148.53],
        bounds=([94.,120.],[98.,180.]),loss='soft_l1',f_scale=.4)
    charge_path=ROOT/'calibration/Fast_charging_0-100_VW_warm_1s.csv'
    charge=pd.read_csv(charge_path,nrows=1201)
    assert charge.timestamp_s.iloc[-1]==1200
    ct=charge.timestamp_s.to_numpy();ci=charge.measured_current_a.to_numpy();cs=charge.measured_soc_pct.to_numpy();cq=cumah(ct,ci)
    # Fixed measured initial SOC; fit one capacity parameter on0..800 only.
    fit=ct<=800
    capacity=least_squares(lambda q:cs[0]-100*cq[fit]/q[0]-cs[fit],[148.53082069872406],
        bounds=([135.],[165.]),loss='soft_l1',f_scale=.4).x[0]
    original=json.loads((ROOT/'calibration/id3_bms.json').read_text(encoding='utf-8'))
    candidates=[dict(id='retain_legacy_usable',usable_capacity_ah=original['usable_capacity_ah']),
                dict(id='charge_prefix_usable',usable_capacity_ah=float(capacity))]
    for candidate in candidates:
        predicted=cs[0]-100*cq/candidate['usable_capacity_ah']
        candidate['segments']={f'{a}_{b}':error(predicted[(ct>=a)&(ct<=b)],cs[(ct>=a)&(ct<=b)])
                              for a,b in [(0,400),(400,800),(800,1200)]}
    def longest_rest(time,current):
        low=abs(current)<.312;positions=np.flatnonzero(np.r_[True,low[1:]!=low[:-1],True])
        return max([float(time[min(b-1,len(time)-1)]-time[a]) for a,b in zip(positions[:-1],positions[1:]) if low[a]] or [0.])
    result=dict(protocol=dict(highway_new_data='raw prefix0<=t<6000 only;60000 rows',
        charge_new_data='existing TRAIN warmcharge0..1200 only; capacityfit0..800 and dev800..1200',
        warmup_seconds=180,driving_windows=[[1800,1980],[4200,4380]],
        candidates_declared=['retain legacy map and148.53082Ah','fixed-initial-SOC charge-prefix capacity only'],
        rejected_method='No per-sample voltage/SOC alignment; no static low/span fit from unrelaxed points'),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        original_mapping=original,capacity_priors=candidates,
        persistent_and_nonpersistent_capacity_equal=abs(156*original['physical_soc_span']-original['usable_capacity_ah'])<1e-10,
        highway_net_discharge_ah=float(ah[-1]),highway_measured_initial_soc=float(soc[0]),highway_measured_end_soc=float(soc[-1]),
        highway_coulomb_end_soc_legacy=float(soc[0]-100*ah[-1]/original['usable_capacity_ah']),
        rejected_free_highway_capacity_fit=dict(initial_soc=float(unrestricted.x[0]),capacity_ah=float(unrestricted.x[1]),
            rmse_pp=float(np.sqrt(np.mean(unrestricted.fun**2))),at180Ah_bound=bool(abs(unrestricted.x[1]-180)<1e-4),
            accepted=False,reason='BMS jumps cannot identify a physical capacity; inflated bound-hitting fit rejected'),
        bms_soc_rise_during_positive_net_1s_ah_count=int(sum((soc[10:]-soc[:-10]>.2)&(ah[10:]-ah[:-10]>.001))),
        maximum_low_current_rest_s=dict(highway=longest_rest(t,i),charge=longest_rest(ct,ci)),
        qualified_relaxed_ocv_anchors=False,
        caveats=['Initial low current is not a30min relaxed OCV measurement',
            'The fitted charge capacity is a BMS observation-scale candidate, not a measured physical SOH or a DFN78Ah change',
            'Changing BMS usable capacity alone does not change DFN voltage and must not silently redefine physical SOC span',
            'No low/span production replacement is identified by this protocol'])
    dump(OUT/'capacity_and_mapping_diagnosis.json',result)
    charge.assign(signed_net_ah=cq,
        predicted_soc_legacy=cs[0]-100*cq/original['usable_capacity_ah'],
        predicted_soc_candidate=cs[0]-100*cq/capacity).to_csv(OUT/'charge_prefix_coulomb_comparison.csv',index=False)
    points=np.arange(0,59991,10)
    f=pd.DataFrame(dict(timestamp_s=t[points],current_endpoint_a=i[points],voltage_endpoint_v=raw.hv_battery_voltage_x.to_numpy()[points],
        soc_bms_pct=soc[points],temperature_c=temp[points]))
    f['interval_current_a']=np.r_[0.,[(ah[b]-ah[a])*3600 for a,b in zip(points[:-1],points[1:])]]
    f.to_csv(OUT/'train_native_interval_inputs.csv',index=False)
    return f,result

def drive_replay(data,start,end,warmup,usable,folder,plant_target_bms_soc=None):
    folder.mkdir(parents=True,exist_ok=False)
    c=read_config(ROOT/'configs/id3_dfn.json');c.pop('lifetime',None);c.pop('cycling',None)
    c['battery']['dfn_resolution']='representative';c['sensors']['enabled']=False
    target=data.iloc[start]; begin=start-(180 if warmup else 0)
    prior_ah=float(data.interval_current_a.iloc[begin+1:start+1].sum()/3600)
    original_mapping=json.loads((ROOT/'calibration/id3_bms.json').read_text(encoding='utf-8'))
    # Reverse only past signed current with the unchanged plant coordinate; the
    # target physical bulk SOC is the same in cold/warm experiments.
    plant_target=(float(target.soc_bms_pct) if plant_target_bms_soc is None else float(plant_target_bms_soc))
    plant_initial_bms=float(plant_target+100*prior_ah/original_mapping['usable_capacity_ah'])
    c['battery'].update(initial_soc_pct=plant_initial_bms,initial_temperature_c=float(data.temperature_c.iloc[begin]))
    pack=create_pack(c,progress=lambda _:None)
    phase=dict(name='TRAIN_current_conditioned',mode='drive',ambient_temperature_c=15)
    pack.set_mode('drive')
    for k in range(begin+1,start+1):pack.step(1,float(data.interval_current_a.iloc[k]),15,mode='drive')
    seed=dict(warmup=warmup,past_input_start_s=begin,eval_start_s=start,
        measured_current_soc_pct=float(target.soc_bms_pct),plant_target_bms_coordinate=plant_target,
        plant_initial_bms_coordinate=plant_initial_bms,
        past_signed_ah=prior_ah,bulk_soc_reference_at_eval=pack.inner.state['cells'][0]['soc_pct'],
        cell_temperature_at_eval=float(np.mean([v['temperature_c'] for v in pack.state['cells']])),
        source_prior_temperature_c=float(data.temperature_c.iloc[begin]),measured_eval_temperature_c=float(target.temperature_c),
        measured_eval_voltage_not_fed_to_model=True,no_state_reset_after_warmup=True)
    observer_c=copy.deepcopy(c);observer_c['battery']['initial_soc_pct']=float(target.soc_bms_pct)
    observer=ObservationLayer(observer_c,pack);observer.pack_capacity_ah=float(usable)
    rows=[]
    for k in range(start+1,end+1):
        pack.step(1,float(data.interval_current_a.iloc[k]),15,mode='drive')
        observed=observer.observe(pack,k-start,phase,1)
        rows.append(dict(source_time_s=k,measured_voltage_v=float(data.voltage_endpoint_v.iloc[k]),predicted_voltage_v=observed['pack_voltage_v'],
            measured_soc_pct=float(data.soc_bms_pct.iloc[k]),predicted_soc_pct=observed['soc_bms_pct'],
            measured_temperature_c=float(data.temperature_c.iloc[k]),predicted_temperature_c=observed['battery_temp_max_c'],
            interval_current_a=float(data.interval_current_a.iloc[k])))
    frame=pd.DataFrame(rows);frame.to_csv(folder/'comparison.csv',index=False)
    dump(folder/'seed.json',seed)
    result=dict(start_s=start,end_s=end,warmup_s=180 if warmup else 0,usable_capacity_ah=usable,
        voltage_v=error(frame.predicted_voltage_v,frame.measured_voltage_v),
        soc_pp=error(frame.predicted_soc_pct,frame.measured_soc_pct),
        temperature_c=error(frame.predicted_temperature_c,frame.measured_temperature_c),seed=seed,
        independent_dfn_states=1,represented_physical_cells=216)
    dump(folder/'assessment.json',result);return result

def render_report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=pd.read_csv(OUT/'train_native_interval_inputs.csv')
    mapping=json.loads((ROOT/'calibration/id3_bms.json').read_text(encoding='utf-8'))
    cc=data.soc_bms_pct.iloc[0]-100*np.cumsum(data.interval_current_a)/3600/mapping['usable_capacity_ah']
    figure,axes=plt.subplots(3,1,figsize=(12,10))
    axes[0].plot(data.timestamp_s,data.soc_bms_pct,label='Reported vehicle BMS SOC',color='black')
    axes[0].plot(data.timestamp_s,cc,label='Initial BMS + causal signed current / unchanged usableAh')
    axes[0].set_ylabel('SOC / %');axes[0].set_xlabel('Source time / s');axes[0].legend()
    table=[]
    for ax,(start,end) in zip(axes[1:],[(1800,1980),(4200,4380)]):
        for suffix,label in [('fresh','Fresh from current BMS'),('past180','180s past current, current BMS bulk'),
                             ('history_cc_past180','All past charge for bulk +180s polarization')]:
            folder=OUT/f'highway_{start}_{end}_{suffix}'
            frame=pd.read_csv(folder/'comparison.csv');a=json.loads((folder/'assessment.json').read_text(encoding='utf-8'))
            if suffix=='fresh':ax.plot(frame.source_time_s,frame.measured_voltage_v,color='black',label='Measured pack voltage')
            ax.plot(frame.source_time_s,frame.predicted_voltage_v,label=label)
            table.append(f"<tr><td>{start}~{end}</td><td>{escape(label)}</td><td>{a['voltage_v']['rmse']:.3f}</td><td>{a['soc_pp']['rmse']:.3f}</td></tr>")
        ax.set_ylabel('Pack voltage / V');ax.set_xlabel('Source time / s');ax.legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.25)
    figure.suptitle('TRAIN-only state initialization diagnosis / 1 DFN represents108S2P identical cells')
    figure.tight_layout();figure.savefig(OUT/'state_initialization_diagnosis.png',dpi=140);plt.close(figure)
    diagnosis=json.loads((OUT/'diagnosis.json').read_text(encoding='utf-8'))
    capacity=diagnosis['capacity_priors'][1]
    html=f'''<!doctype html><meta charset="utf-8"><title>DFN 전압·SOC 상태 정합 진단</title>
<style>body{{max-width:1150px;margin:35px auto;font:16px/1.7 Arial,sans-serif;color:#172432}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border:1px solid #bbc8d6}}img{{width:100%}}</style>
<h1>전압·SOC가 달라진 원인: 보고 SOC와 물리 이력 분리</h1>
<p>사용 자료는 기존 Highway15의0~6000초와 기존 충전학습0~1200초로 한정했습니다. 아래는 원인 확인용 TRAIN 실험입니다. 새 실차 보류 구간의 정확도 검증이 아닙니다.</p>
<p>보존된148.53082Ah와156×SOC변환폭은 일치합니다. DFN의 초기 SOC 좌표와 기존 E78 OCV도 대부분 같아 단순 좌표 구현 오류는 확인되지 않았습니다. 낮은 전류의 첫 표본만으로 휴지 OCV를 측정했다고 판단하지 않았습니다.</p>
<p>원본3000~3500초에서 보고 BMS SOC는5.6%p 증가했지만 전류 적산은9.926Ah 방전입니다. 같은 초기값을 기준으로 한 쿨롱 SOC는6.683%p 감소합니다. 차량 BMS의 재추정·스케일 변화 또는 신호 특성 중 원인은 미확정이며, 물리 용량 증가를 뜻하지 않습니다.</p>
<table><tr><th>학습 구간</th><th>초기화 방법</th><th>전압 RMSE V</th><th>보고 SOC RMSE %p</th></tr>{''.join(table)}</table>
<p>큰 전압 차이가 남던4200초 구간은 최신 보고SOC72.4%를 다시 물리 상태에 넣는 대신, 최초96%와 과거 전류만으로 복원한 상태를 사용하면 전압 오차가 크게 줄었습니다. 측정 전압을 출력에 더하거나 빼지 않았고, 78Ah·OCV·저항·노화 계수도 바꾸지 않았습니다. 보고 SOC 채널은 관측값에서 계속 시작하므로 그 채널의 오차가 함께 사라지지는 않습니다.</p>
<img src="state_initialization_diagnosis.png">
<h2>용량 후보와 적용 판단</h2><p>충전0~800초만으로 맞춘 관측용량 후보는 {capacity['usable_capacity_ah']:.5f}Ah입니다. 보류한800~1200초의SOC RMSE는 기존0.8009에서 {capacity['segments']['800_1200']['rmse']:.4f}%p로 줄었습니다. 그러나 이것을 물리 SOC 변환폭과 연결하려면 추가 식별이 필요합니다. 따라서 물리 low/span 변경이나 SOH 변경으로 채택하지 않았습니다. HighwaySOC에 억지로 맞춘180Ah 상한 후보도 기각했습니다.</p>
<p>권고는 유효한 기존 상태가 있으면 물리 이력을 유지하고, 로그 재생에서는 과거 입력으로만 상태를 준비하는 것입니다. 임의 새 배터리를 시작하는 UI에 실차 전압을 강제로 맞추는 기능은 추가하지 않습니다. 과거 전류로 계산한 SOC도 최초 앵커·전류 정확도·가정한 용량에 의존하는 모델 기준이며, 진짜 물리 SOC의 정답 측정은 아닙니다. 이 자료만으로 OEM 센서 고장을 확정하지 않았습니다.</p>
<p><a href="diagnosis.json">원시 진단</a> · <a href="warmup_train_assessments.json">같은 SOC의 짧은 과거 이력 시험</a> · <a href="history_cc_train_assessments.json">전체 과거 적산 상태 시험</a> · <a href="bms_jump_quality_diagnosis.json">보고 SOC 변화 확인</a> · <a href="bms_alignment_candidate.json">후보·보류 판단</a></p>'''
    (OUT/'report.html').write_text(html,encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--diagnostic-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol_path=OUT/'candidate_protocol.json'
    if not protocol_path.exists():dump(protocol_path,dict(highway_fit_limit_s=6000,charge_fit_end_s=800,charge_dev_end_s=1200,
        train_windows=[[1800,1980],[4200,4380]],past_current_warmup_s=180,
        no_voltage_output_offset=True,low_current_not_rest=True,production_files_modified=False))
    data,diagnosis=prepare();diagnosis['native_ocv_audit']=native_ocv_audit();dump(OUT/'diagnosis.json',diagnosis)
    candidate=dict(schema_version=1,status='diagnostic_candidate_not_adopted',
        legacy_mapping=diagnosis['original_mapping'],capacity_candidate=diagnosis['capacity_priors'][1],
        physical_soc_mapping_replacement=None,physical_nominal_pack_ah=156.,
        recommended_production_usable_capacity_change=False,
        physics_parameters_changed=False,aging_parameters_changed=False,
        decision='Retain physical low/span/156Ah basis; charge observation-scale candidate does not identify physical mapping orSOH',
        recommended_history_initialization=dict(anchor_z='legacy_low+legacy_span*valid_initial_BMS/100',
            target_z='anchor_z-past_signed_pack_Ah/(78*Np)',warmup_start_z='target_z+signed_pack_Ah_during_past180/(78*Np)',
            latest_reported_bms_not_reinjected_as_physical_soc_when_history_exists=True,
            latest_bms_kept_as_separate_observation=True,model_voltage_never_offset_to_measurement=True,
            evidence_scope='TRAIN causal diagnostic only; independent new-file validation required'),
        interpretation='A usableAh observation-scale candidate; not a physicalSOH or a justified staticOCV mapping replacement')
    dump(OUT/'bms_alignment_candidate.json',candidate)
    print(json.dumps(diagnosis,ensure_ascii=True,indent=2),flush=True)
    if args.diagnostic_only:return
    assessments=[]
    usable=diagnosis['original_mapping']['usable_capacity_ah']
    for start,end in [(1800,1980),(4200,4380)]:
        for warm in (False,True):
            folder=OUT/f'highway_{start}_{end}_{"past180" if warm else "fresh"}'
            if (folder/'assessment.json').exists():
                assessments.append(json.loads((folder/'assessment.json').read_text(encoding='utf-8')));continue
            started=time.perf_counter()
            try:
                value=drive_replay(data,start,end,warm,usable,folder);value['wall_s']=time.perf_counter()-started
            except Exception as exc:
                folder.mkdir(parents=True,exist_ok=True);value=dict(start_s=start,end_s=end,warmup=warm,status='failed',error=repr(exc),traceback=traceback.format_exc())
            dump(folder/'assessment.json',value);assessments.append(value);print(json.dumps(value,ensure_ascii=True),flush=True)
    dump(OUT/'warmup_train_assessments.json',assessments)
    history_ah=np.cumsum(data.interval_current_a.to_numpy())/3600
    causal=[]
    for start,end in [(1800,1980),(4200,4380)]:
        plant_target=float(data.soc_bms_pct.iloc[0]-100*history_ah[start]/usable)
        folder=OUT/f'highway_{start}_{end}_history_cc_past180'
        if (folder/'assessment.json').exists():
            value=json.loads((folder/'assessment.json').read_text(encoding='utf-8'))
        else:
            value=drive_replay(data,start,end,True,usable,folder,plant_target_bms_soc=plant_target)
            value['protocol']='TRAIN diagnostic: bulk SOC from sourceinitial BMS and all causal signed current; reported BMS remains observed; no voltage fitting'
            dump(folder/'assessment.json',value)
        causal.append(value)
    dump(OUT/'history_cc_train_assessments.json',causal)
    render_report()

if __name__=='__main__':main()
