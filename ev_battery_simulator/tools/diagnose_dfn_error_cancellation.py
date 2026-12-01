"""Observed error decomposition on previous, already-seen validation data; no fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/dfn_vehicle_recalibration_20261103'
OUT=ROOT/'outputs/dfn_voltage_soc_regen_20261104'

def summarize(base,columns):
    collected={stage:{key:[] for key in columns} for stage in ('baseline','candidate')}
    for window in sorted((base/'candidate').iterdir()):
        if not window.is_dir() or not (window/'measured_speed_interval_replay.csv').exists():continue
        frames={stage:pd.read_csv(base/stage/window.name/'measured_speed_interval_replay.csv') for stage in collected}
        physical=pd.read_csv(base/'baseline'/window.name/'measured_current_interval_replay.csv')
        times=set(physical.timestamp_s[physical.timestamp_s>0])
        for f in frames.values():times&=set(f.timestamp_s[f.timestamp_s>0])
        times=sorted(times);physical=physical.set_index('timestamp_s').loc[times]
        for stage,f in frames.items():
            f=f.set_index('timestamp_s').loc[times]
            for metric,(prediction,measurement) in columns.items():
                ep=(physical[prediction]-physical[measurement]).to_numpy()
                ei=(f[prediction]-physical[prediction]).to_numpy()
                et=(f[prediction]-f[measurement]).to_numpy()
                assert np.max(abs(ep+ei-et))<1e-9
                collected[stage][metric].append(np.column_stack((ep,ei,et)))
    result={}
    for stage,data in collected.items():
        result[stage]={}
        for metric,parts in data.items():
            p,i,t=np.vstack(parts).T
            result[stage][metric]={'n':len(t),'physical_input_reference_bias':float(p.mean()),
               'input_model_induced_bias':float(i.mean()),'total_bias':float(t.mean()),
               'physical_reference_rmse':float(np.sqrt(np.mean(p*p))),
               'total_rmse':float(np.sqrt(np.mean(t*t))),
               'mse_identity':{'physical_mse':float(np.mean(p*p)),'input_mse':float(np.mean(i*i)),
                    'cross_term':float(2*np.mean(p*i)),'sum':float(np.mean(p*p)+np.mean(i*i)+2*np.mean(p*i)),
                    'total_mse':float(np.mean(t*t))}}
    return result
OUT.mkdir(exist_ok=True)
report={'scope':'Previous already-inspected validation only; algebraic diagnosis, never parameter fitting',
'formula':'e_speed = e_measured_current_reference + (prediction_speed - prediction_measured_current)',
'five_windows':summarize(OLD,{'voltage_v':('predicted_pack_voltage_v','measured_pack_voltage_v'),
                            'soc_pp':('predicted_soc_bms_pct','measured_soc_bms_pct')}),
'interpretation_ko':'차량 입력 개선은 배터리 전압/SOC 기준 오차를 자동으로 줄이지 않는다. 두 오차가 반대 방향이면 이전의 큰 입력 오차가 기준 오차를 일부 상쇄할 수 있다. 이는 원인 분해이며 전기화학 정확도 정답이나 보정계수가 아니다.'}
(OUT/'error_cancellation_diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report['five_windows'],ensure_ascii=False,indent=2))
