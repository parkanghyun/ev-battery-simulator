# 최종 팩 입력과 내부 관측의 출력 계약

2026-11-04 이현이 제공 `preprocessor_output.zip`을 실제 검사했다. 첨부본은 원시 입력 명세가 아니라 전처리 후15특징·5/100주기 NPZ 예시다. 원시 V/I/T는 제공하지만 해당 NPZ가 바로 생성되거나 기존 학습 모델에 바로 호환되는 상태는 아니다. 시간·전류 부호, 셀 기준 용량, 방전 전압 격자, 주기 절차·관측 시작점, 총수명과 RUL 목표를 구분해야 한다. 실제 원시 CSV reader·15특징 전처리 코드와 확정 설정으로 호환 여부를 확인해야 한다.

현행 기본 기준: **2026-11-04**, ID.3 E78 계열 NMC/흑연78Ah **108S2P·216셀·9모듈, DFN/P2D**다. 정상 시뮬레이터 실행을 마치면 최종 `team_data/raw_input.csv`를 자동 생성한다. 공개 CSV는 일반·사이클·플릿 모두 다음6열이다.

```csv
vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c
```

| 최종 열 | 의미와 원본 |
| --- | --- |
| vehicle_id | 플릿은 지정한 차량 ID. 단일 실행은 저장 배터리 ID를 쓰거나 없으면 파일 범위의 EV-001 |
| cycle_id | 원본 사이클 시도 번호. 준비0·일반 비사이클0·미완료 시도도 보존 |
| timestamp_s | 원본의 배터리 누적 가상 경과 초. 분이나 UTC로 바꾸지 않음 |
| voltage_v | 원본 pack_voltage_v 숫자 유지. 전체 팩 전압이며108로 나누지 않음 |
| current_a | 원본 pack_current_a 숫자·부호 유지. 방전+ / 충전·회생−이며2로 나누지 않음 |
| temperature_c | 원본 module_01_temperature_c. 모든 행에서 같은1번 모듈 센서를 사용하며 센서 잡음 설정 시 그 영향이 포함될 수 있음 |

한 행은 한 시각의 팩 관측이다.216개 셀을 동일 차량 ID 아래216행으로 섞어 내보내는 형식이 아니다. 전압·전류·시간·행 순서는 원본 그대로 유지하고, 온도는 고정1번 모듈 센서 값을 사용한다. `metadata.json`의 `public_export`에 형식·단위·부호·온도 채널 ID·차량 ID 기준을 기록한다. 이 센서는1번 모듈의 계산 셀 평균 온도를 관측하는 채널이다. 매 시각 최고 온도인 모듈을 바꾸어 고르거나 전체9모듈 센서를 평균한 값과 다르다. 과거 센서 평균 출력은 당시 메타데이터로 해석한다.

현행 계약은 `schema='pack_raw_six_v1'`, `revision=2`이며 `temperature='fixed_module_sensor'`, `temperature_channel_id='module_01_temperature_c'`, `csv_encoding='utf-8'`, `byte_order_mark=false`를 명시한다. CSV는 BOM 없는 UTF-8이다. 같은 `metadata.json`의 `acquisition_metadata`에는 새 ZIP의 키 이름으로 측정 범위·고정 채널·단위·시각 기준·사이클 정의·배터리 정보를 기록한다.

같은 시각의 사이클 경계 행과 준비·미완료 관측도 유지한다. `cycle_id`가 양수라고 완료한 회차라는 뜻은 아니며 `metadata.json`의 `cycle_protocol`을 함께 읽는다. 현재6열에 없는 상태·사이클 단계·적분 구간 길이는 내부 진단과 메타데이터에서 정의를 확인한다. 완료한 주기만 필요한 전처리는 이 계약을 확인해 별도로 선택해야 한다.

최종 `team_data/`의 CSV는 `raw_input.csv` 하나다. 플릿은 최상위에 합친6열 CSV와 차량별 하위 결과에 동일6열 CSV를 제공한다. 공개 ZIP에는6열 CSV와 공개 JSON만 포함한다. 별도의 변환 명령을 실행할 필요 없이 화면·기본 CLI·사이클·플릿의 정상 실행에서 자동 정리한다. [실행·전달 안내](HYEON_PACK_RAW.md).

## 내부 상세 관측과 사진 항목 매핑

내부 OBD 관측은 일반149열, 사이클 구분3열을 더하면152열, 사이클 플릿의 차량/배터리 ID2열을 더하면154열이다. 계산·집계를 마친 뒤 이 상세 CSV는 `private/diagnostics/`에 보관한다. 아래 표는 내부 상세 파일의 항목 대응이며 최종6열 CSV의 추가 열이 아니다.

모든 값은 시뮬레이션 출력이다. ID1에 없는 팩 전류·셀 전압·SOH를 실측으로 표시하지 않는다. metadata.json의 출처·보정 해시·가정을 함께 전달한다. 실제 모든 차종이 사진의 항목을 OBD로 제공한다는 뜻은 아니다.

| 사진 항목 | 출력 컬럼 | 단위·의미 |
| --- | --- | --- |
| 팩 전압 | pack_voltage_v | V, 버스 저항 포함 단자 전압 |
| 팩 전류 | pack_current_a | A, 방전+ / 충전·회생− |
| BMS SOC / 표시 SOC | soc_bms_pct, soc_display_pct | %, 서로 다른 정의 |
| 배터리 최고·최저 온도 | battery_temp_max_c, battery_temp_min_c | °C, 현행216개 계산 셀 온도의 극값 |
| 모듈별 온도 | module_01_temperature_c … module_09_temperature_c | °C, 해당 모듈의 계산 셀 온도 평균 |
| 셀 최고·최저 전압 | cell_voltage_max_v, cell_voltage_min_v | V, 아래108개 직렬 그룹 측정 전압의 극값 |
| 해당 셀 번호 | cell_voltage_max_id, cell_voltage_min_id | 1부터 시작하는 **직렬 그룹 번호**; 동률은 첫 번호 |
| 개별 셀 전압 목록 | cell_001_voltage_v … cell_108_voltage_v | V, 각2P 그룹의 공통 단자전압 |
| BMS SOH | soh_bms_pct | %, 이력 기능 사용 시 관측 기반 용량 추정; 품질 상태 별도 |
| 누적 충전·방전 전하량 | cumulative_charge_ah, cumulative_discharge_ah | Ah, 회생은 충전에 포함 |
| 누적 충전·방전 에너지 | cumulative_charge_kwh, cumulative_discharge_kwh | kWh, 팩 단자 에너지 |
| 충전기 연결 / 충전 중 | charger_connected, is_charging | 0/1 |
| 급속·완속 구분 | charge_type, charge_category | AC/DC, slow_ac/fast_dc/none |
| 현재 속도 / 누적 주행거리 | speed_kph, odometer_km | km/h, km |

계산 셀 온도는 물리적 셀 내부 모든 위치의 온도 극값이나 실제 센서 측정값은 아니다. 셀 전압에 센서 잡음을 켜면 내부 상세 관측의 극값은 잡음을 포함한108개 그룹 전압에서 구한다.

## 시간·전류·누적량

timestamp_s는 초 단위다. 이력 기능이 켜진 동일 배터리는 **그 배터리 최초 실행부터 누적된 가상 경과 시간**과 카운터를 복원한다. 이력 기능을 끈 일회성 실행은 세션 시작 기준이다. 서로 다른 배터리의0초는 공통 현실 시각이 아니다. 저장 시각은 이력에 별도 기록한다.

내부 사이클 상세 출력에는 cycle_id, cycle_stage, interval_s가 있다. 최종6열에는 cycle_id만 포함한다. 각 행 전류는 직전 interval_s 동안 유지한 전류다. Σ(I×interval_s)/3600으로 Ah를 적분한다. 각 사이클의 초기 행은 구간0초이며 경계에서 같은 시각의 이전 끝점/다음 시작점이 함께 있을 수 있다. 원시 CSV를 시각만으로 중복 제거하면 안 된다. [사이클 정의](CYCLE_GUIDE.md).

내부 상세 Ah 카운터는 관측 전류를 적분한다. 에너지는 모델의 구간 평균 팩 전압과 관측 전류를 이용하므로 끝점 pack_power_kw만으로 사다리꼴 적분한 값과 완전히 같을 필요는 없다. 정격 팩156Ah, BMS 초기 SOC 환산148.53Ah, 갱신된 SOH 관측 용량은 서로 구분한다.

AC=완속/DC=급속은 이 예제의 분류다. 충전기 입력 kW와 팩 저장 kW는 효율·보조부하·냉각·한계 때문에 다르다. 연결 상태라도 SOC·전압·온도 제한에서 is_charging=0일 수 있다. 주행 중 회생은 is_regenerating=1, charger_connected=0으로 구분한다.

## 108개 전압 채널과216개 셀

2개 병렬 셀은 같은 그룹 단자전압을 공유하지만 SOC·분극·용량·저항·온도 상태는 각각 계산한다. 병렬 셀 전류는 공통 전압과 전류 합 조건으로 풀어 분담한다. 따라서 팩 전류를 무조건2로 나누어 각 셀의 참 전류라고 부르면 안 된다.

내부 `private/diagnostics/cell_vit.csv`는 기본 구성에서 시각당216행의 long 형식이다. cell_id, series_group_id, parallel_branch_id, module_id, origin_cell_id, voltage_v, current_a, temperature_c와 출처를 제공한다. DFN은 independent_engine_id를 추가하며 실제 독립 계산 수는 metadata.json의 independent_pybamm_models를 확인한다. current_source는 해당 실행의 DFN 병렬 연결 방식을 기록한다. 보존한2RC는 coupled_parallel_conductance_solution, 과거9대표셀/범용 모드는 pack_current_div_Np_equal_share이므로 파일의 실제 출처를 확인한다. 최종 raw_input.csv는 이 셀 자료가 아니라 전체 팩 관측에서 만든다.

## SOH·노화·학습 경계

이력 기능의 내부 `private/diagnostics/soh_estimation.csv`는 SOH 값과 status, 유효성·갱신 시각·관측 품질을 제공한다. 충분히 안정된 휴지 OCV 두 지점과 전류 적분으로 용량을 추정한다. 갱신 조건이 부족하면 기존값을 유지하므로100%가 건강 검증을 의미하지 않는다. 이력을 끈 과거 경로는 초기 SOH 추정값을 유지한다.

private/의 셀 SOC·용량/저항·경험적 노화·체크포인트는 내부 상태다. 예측 입력에 포함하지 않는다. `private/diagnostics/lifetime_history.csv`는 과거 세션 요약이며 원시 행 전체를 합친 파일이 아니다. 실행 중 생성된 상세 세션 결과는 해당 실행의 `private/sessions/`에 보관하며 플릿 ZIP에는 공개6열 CSV·JSON만 담는다.

공개 EFC는 누적 관측 방전Ah/고정 신품 팩156Ah다. 절차상 충방전 사이클 수와 다르다. DFN 노화 경로의 내부 사용량은 진단 CU를 제외한 운행 양의 방전Ah/고정78Ah 기준이다. 원본2RC 노화 모델은 총 충방전 처리량/(2×신품 용량)을 사용했으므로 혼동하지 않는다. 검증된 RPT·EOL·완전수명 RUL label은 아직 없고 model_contract.json은 RUL label을 unavailable/right-censored로 표시한다.

## 이현이·로운이와 맞출 항목

공개 team_data/의 `observation_analysis.json`은 계산·집계 단계의 상세 관측에서 만든 품질·사용량·온도/SOC 노출·SOH 상태·입력 조건 요약이다. 특징 준비 CSV는 내부 `private/diagnostics/input_readiness.csv`에 보관한다. 팩 관측 요약과 기본 선택 셀1의 특징 가능성을 구분한다. 이 파일은 학습 특징 배열·실행 가능한 CNN 전처리·RUL 추론 결과가 아니다. paper_ready는 false이며 공통 전압 창·보간·특징 순서·스케일러·라벨 명세를 실제 전처리 코드와 확인해야 한다. [분석 상세](ANALYSIS_GUIDE.md).

1. 사용자가 확정한 최종 입력은 팩 기준6열이다. 새 `battery_plant_raw_input_20261104.zip`과 [모델 Input 및 Output](https://app.notion.com/p/40e8df1f4d7a80b0a4bcf4724e0c41f5)은 초·방전 양수·고정 온도 채널을 명시한다. 현행 기본은1번 모듈 센서이며 개별 셀 온도와 다르다. 실제 전처리 reader가 팩 기준을 어떻게 수용하는지 확인한다. 단일 셀 기준으로 학습한 모델에 팩 전압/전류를 그대로 대입하거나 단순히108·2로 나누어 호환을 주장하지 않는다.
2. 대상 배터리·전류 부호·시간·SOC/SOH·샘플 주기·사이클·특징 추출 정의를 합의한다. 현재 출력은 E78계열 NMC/흑연이다. Stanford LFP나 LG M50 학습 모델을 가져올 수는 있지만 적용 가능성은 전이·재보정·독립 검증으로 확인해야 한다.
3. 같은 origin_pack_id의 여러 시나리오·셀·이어달리기·복제본은 학습/시험에서 같은 그룹에 둔다. 차량 이름5개가 독립 실측 배터리5개를 의미하지 않는다.
4. Fusion에 넣는 예측은 같은 대상 배터리·관측 종료 시점·EOL 기준·RUL 단위·미래 사용 가정을 공유해야 한다. 학습용 원본 데이터셋을 모두 같게 만들라는 뜻은 아니다.
5. DFN은 전극·전해질 상태를 계산하지만 내부 상태를 OBD CSV나 검증된 센서값으로 취급하지 않는다. E78 실측 노화 경로와 SEI·도금 손실을 중복 가산하지 않으며 리튬도금량·실차 수명 검증을 완료한 출력은 아니다. [DFN 범위](DFN_INTEGRATION.md).

새 원시 명세의 `seconds`·`discharge_positive`와 이전 Stanford MAT 예시의 분·충전 양수는 서로 다른 자료 설정이다. 새 CSV에 이전 설정을 자동으로 적용하지 않는다. 새 설정 예시의 `voltage_min_v`, `voltage_max_v`, `dqdv_voltage_step_v`는 `null`이므로 확정 전압 창과 간격을 정하기 전에는 그대로 실행 가능한 설정으로 취급하지 않는다. 실제 reader·15특징 전처리 코드·학습 가중치가 아직 제공되지 않아 형식 검사와 전처리/모델 수용성 검증을 구분한다.

노션의 `cycle_id`는 실제 주행 구간 번호로 설명되어 있고 이후 EFC 환산을 계획한다. 현재 시뮬레이터는 준비0·일반 주행0과 원본 충방전 시도 ID를 보존한다. 두 정의의 대응·완료 조건·관측 시작점을 실제 소비자 코드와 확정해야 한다. 시도 횟수를 곧바로 EFC나 학습용 최초100사이클로 해석하지 않는다.

원본 데이터 재배포 시 각 데이터셋의 출처·라이선스를 확인한다. ID1 원본의 CC BY-NC4.0과 별도 셀 실험/노화 코드의 조건을 혼동하지 않는다.

