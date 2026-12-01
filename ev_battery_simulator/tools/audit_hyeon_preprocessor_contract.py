"""Read-only comparison against the supplied preprocessor output, never fabricate inputs."""
import argparse
import csv
import hashlib
import io
import json
from html import escape
from pathlib import Path
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example-zip',type=Path,default=Path('preprocessor_output.zip'))
    parser.add_argument('--team-data',type=Path,default=ROOT/'outputs/dfn_voltage_soc_regen_20261104/full_pack_smoke/run/team_data')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/hyeon_contract_audit_20261104')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    original_hash=digest(args.example_zip)
    with zipfile.ZipFile(args.example_zip) as archive:
        read=lambda name:archive.read('preprocessor_output/'+name)
        manifest=json.loads(read('manifest.json'));names=manifest['feature_names']
        feature_rows=list(csv.DictReader(io.StringIO(read('features_per_cycle.csv').decode('utf-8-sig'))))
        by_cell={}
        for row in feature_rows:by_cell.setdefault(row['cell_id'],[]).append(row)
        for rows in by_cell.values():rows.sort(key=lambda r:int(r['cycle_index']))
        tasks={}
        for window in (5,100):
            scaler=json.loads(read(f'scaler_{window}cycles.json'))
            with np.load(io.BytesIO(read(f'dataset_{window}cycles.npz')),allow_pickle=False) as data:
                raw=data['X_raw'];ids=data['cell_ids'].tolist()
                assert data['feature_names'].tolist()==names==scaler['feature_names']
                assert raw.shape==(len(ids),window,15) and np.isfinite(raw).all()
                expected=np.asarray([[[float(r[k]) for k in names] for r in by_cell[cell][:window]] for cell in ids],dtype=np.float32)
                np.testing.assert_array_equal(raw,expected)
                residual={}
                for split in ('train','val','test'):
                    target=(raw[data['split']==split].astype(float)-np.asarray(scaler['mean']))/np.asarray(scaler['scale'])
                    np.testing.assert_allclose(data['X_'+split],target,rtol=2e-5,atol=2e-4)
                    residual[split]=float(np.max(abs(data['X_'+split]-target)))
                label='y_class' if window==5 else 'y_cycle_life'
                tasks[str(window)]={'X_raw_shape':list(raw.shape),'dtype':str(raw.dtype),'label':label,
                    'label_range':[float(data[label].min()),float(data[label].max())],
                    'target_definition':manifest['tasks'][str(window)]['target_definition'],
                    'feature_order_and_CSV_match':True,'scaled_split_max_absolute_residual':residual}
    with (args.team_data/'cell_vit.csv').open(encoding='utf-8-sig') as handle:
        reader=csv.DictReader(handle);cell_fields=reader.fieldnames;cells=list(reader)
    with (args.team_data/'obd_timeseries.csv').open(encoding='utf-8-sig') as handle:
        reader=csv.DictReader(handle);obd_fields=reader.fieldnames;obd=list(reader)
    selected=[r for r in cells if r['cell_id']=='1']
    features=[]
    for name,unit in zip(names,manifest['feature_units']):
        group='Qdlin' if name.startswith('qdlin') else 'dQ/dV' if name.startswith('dqdv') else 'Qd' if name.startswith('qd_') else 'Tdlin' if name.startswith('tdlin') else 'T'
        korean={'T':'선택 셀 온도로 계산 가능. 주기 전체/방전 구간 및 표본·시간 가중 규칙 확인 필요',
                'Qd':'선택 셀 전류 적분 가능. 방전 시작점·구간·회생 처리 정의 확인 필요',
                'Qdlin':'연속 방전 Q(V)와 공통 전압 격자 필요. 주행 조각을 임의 연결하면 안 됨',
                'dQ/dV':'연속 방전곡선과 미분·평활화 명세 필요. 동적 전압 회복을 노화 특징으로 대체하면 안 됨',
                'Tdlin':'방전 중 T(V) 보간과 공통 격자 필요. 일반 온도 통계와 다름'}[group]
        features.append({'feature':name,'unit':unit,'group':group,'candidate_source':'cell_vit.csv','status':'not_exported_as_feature','condition':korean})
    findings=[
        ('파일 단계','우리 출력은 V/I/T 원시 시계열, ZIP은 전처리 후 15개 특징·모델 입력 배열이다. 전처리 원본 코드/원시 입력 스키마는 ZIP에 없다.'),
        ('전기적 대상','팩 전압·팩 전류 대신 cell_vit.csv의 동일 셀 전압·분담 전류·온도를 함께 사용해야 한다. 팩 전류를 무조건2로 나누지 않는다.'),
        ('단위·부호','우리 시간은 초, 방전 전류 양수. 예시 feature_config는 분, 충전 전류 양수다. 해당 reader 사용 시 t/60, -I 변환이 필요하며 다른 reader도 같은지는 코드 확인이 필요하다.'),
        ('곡선 정의','예시는 source-provided Qdlin/Tdlin/dQdV를 사용한다. 일반 CSV에서 동일 특징을 재구성하는 알고리즘이 검증된 것은 아니다.'),
        ('전압 범위','예시 격자는2.0~3.5V·1000점, 현재 E78 주행 저전압 가드는2.7V다. 예시 격자를 채우려고 외삽하거나 셀 보호 한도를 낮추면 안 된다.'),
        ('사이클','우리 cycle_id는1기반 시도 번호·0은준비 구간, 예시 cycle_index는0기반 측정 주기다. 완료된 주기만 명시적으로 매핑하고 EFC나 행 수를 주기 수로 쓰지 않는다.'),
        ('관측 절차','예시는 생애 시작부터 첫5/100개 측정 주기다. 우리 임의 거리 주행·부분 충방전 주기나 최근100회와 동등하지 않다. 주행·회생의 불연속 조각으로 실험의 일정 방전곡선을 대체하지 않는다.'),
        ('용량·스케일','예시 qd_max는약1Ah 규모, 현재 E78 셀공칭78Ah다. 기존 scaler와학습가중치를 그대로 적용하면 분포가 다르며, 동일15열로 만드는 것만으로 호환이 보장되지 않는다.'),
        ('예측 목표','5주기는총수명700주기초과여부 분류,100주기는총수명 회귀다. 첨부본은 RUL/SOH 정답이 아니다. 총수명에서RUL 변환은 같은 주기정의·관측시점에서만 가능하다.'),
        ('정답 유무','우리 독립확인 EOL 정답은 없다. 학습·정답 평가용 y를 만들 수 없으며, 추론에는 원래 y가 필요 없다는 점과 구분한다.'),
        ('현재 판정','원시 관측 전달은 가능하지만, 즉시 모델 입력 호환은 미완성이다. 전처리 reader·특징 정의·E78 적용 범위 확인 후 연결해야 한다.')]
    result={'verdict':'raw_observations_available_but_not_drop_in_model_input',
        'example_zip':str(args.example_zip),'example_zip_sha256':original_hash,
        'source_code_supplied':False,'manifest_subset':{k:manifest[k] for k in ('feature_set','feature_fidelity','feature_names','feature_units','feature_config','paper_feature_config','protocol')},
        'example_tasks':tasks,'feature_csv_rows':len(feature_rows),'physical_source_batteries':len(by_cell),
        'feature_csv_qd_max_median_ah':float(np.median([float(r['qd_max_ah']) for r in feature_rows])),
        'simulator_sample':{'directory':str(args.team_data),'scope':'5s full216 wiring smoke, not a cycle or100cycle feature extraction test',
            'cell_rows':len(cells),'obd_rows':len(obd),'obd_columns':len(obd_fields),'cell_fields':cell_fields,
            'selected_cell_voltage_range_v':[min(float(r['voltage_v']) for r in selected),max(float(r['voltage_v']) for r in selected)],
            'sample_has_cycle_fields':all(k in cell_fields for k in ('cycle_id','cycle_stage','interval_s')),
            'note':'Noncycling smoke correctly lacks cycle fields; production cycling export adds them, verified separately in existing flow tests.'},
        'findings':[{'topic':k,'assessment':v} for k,v in findings],'features':features,
        'physical_simulation_started':False,'model_weights_run':False,'feature_values_or_RUL_labels_fabricated':False,
        'production_files_or_user_history_changed':False,'archive_unchanged_after_read':digest(args.example_zip)==original_hash}
    (args.output/'assessment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (args.output/'feature_mapping.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(features[0]));w.writeheader();w.writerows(features)
    table=''.join('<tr><td>'+escape(k)+'</td><td>'+escape(v)+'</td></tr>' for k,v in findings)
    ft=''.join('<tr><td>'+escape(x['feature'])+'</td><td>'+escape(x['unit'])+'</td><td>'+escape(x['condition'])+'</td></tr>' for x in features)
    (args.output/'report.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>이현이 전처리 예시 입출력 확인</title><style>body{max-width:1150px;margin:32px auto;padding:0 20px;font:16px/1.7 "Malgun Gothic",sans-serif;color:#183049}table{border-collapse:collapse;width:100%}td,th{border:1px solid #d5dfea;padding:10px;text-align:left}th{background:#eef4fa}code{background:#eef4fa}</style><h1>이현이 전처리 예시와 현재 출력 비교</h1><p><b>관측 데이터는 전달 가능하지만 현재 CNN+LSTM 입력에 바로 넣을 수는 없습니다.</b> 첨부 ZIP 내부 manifest·CSV·두 NPZ·scaler를 실제 읽어 확인했습니다. ZIP·생산 코드·이력은 변경하지 않았습니다.</p><p>예시는124개 배터리,12400개 주기이며 입력 배열은(124,5,15)/(124,100,15),float32입니다. 특징 순서·CSV/NPZ 값·분할별 표준화 산술의 일치를 확인했습니다. 현재 시뮬레이터 비교 샘플은216셀·5초의 연결 검사이며100주기 특징 생성 성공으로 해석하지 않습니다.</p><table><tr><th>항목</th><th>판정</th></tr>'+table+'</table><h2>15개 특징별 연결 조건</h2><table><tr><th>특징</th><th>단위</th><th>필요 작업</th></tr>'+ft+'</table><h2>권장 연결 순서</h2><p>시뮬레이터의 완료 주기별 동일 셀 V/I/T → 명세가 맞는 전처리기 → 검증된 순서의15특징 → 학습 때 고정한 전처리·스케일 → 적용 범위가 검증된 예측 모델. E78에 맞춘 전압 범위·방전 절차·용량 척도를 바꾸면 기존 학습과의 정합 및 재학습 여부를 먼저 확인해야 합니다.</p><p>실제 전처리 코드·모델 가중치를 실행한 종단 연결 검사는 아직 하지 못했습니다. 파일 이름/형식만으로 실행 성공이나 E78 예측 신뢰도를 주장하지 않습니다.</p><p><a href="assessment.json">기계 판정·원본SHA</a> · <a href="feature_mapping.csv">15특징 매핑표</a></p></html>',encoding='utf-8')
    print(json.dumps({'verdict':result['verdict'],'tasks':tasks,'qd_max_median_ah':result['feature_csv_qd_max_median_ah'],'report':str(args.output/'report.html')},ensure_ascii=False))


if __name__=='__main__':main()
