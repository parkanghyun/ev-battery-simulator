# 이현이에게 전달할 팩 원시 입력

현행 기준: **2026-11-04**. 시뮬레이션이 끝나면 최종 CSV가 다음6열로 **자동 생성**된다. 일반 사용자는 별도 변환 명령을 실행하지 않는다.

```csv
vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c
```

## 실행하고 받기

1. 프로젝트 폴더에서 `01_CONTROL_PANEL.cmd`를 연다.
2. 단일 주행 또는 사이클·플릿 조건을 정하고 실행한다.
3. 결과의 **팩 원시 데이터 · 6열** 다운로드를 누른다. 플릿은 선택 차량 통합 CSV와 차량별 CSV를 제공한다.
4. `metadata.json`도 함께 전달해 고정 온도 채널·전류 부호·시간·사이클 상태를 확인한다.

`02_RUN_DEFAULT.cmd`와 `05_LONG_TERM.cmd`, 명령줄의 기본 `simulate.py`, `run_cycles.py`, `run_lifetime.py`, `run_fleet.py`도 최종 공개 결과를 같은 형식으로 정리한다. 계산 중간의 상세 관측은 집계에 사용한 뒤 내부 진단 위치로 보관한다.

## 열마다 무엇을 뜻하나

| 열 | 현재 자동 출력 정의 |
| --- | --- |
| vehicle_id | 플릿은 지정한 차량 ID. 단일 실행은 저장 배터리 ID, 그것도 없으면 파일 범위의 EV-001 |
| cycle_id | 원본 사이클 시도 번호 유지. 준비는0, 일반 비사이클 관측도0이며 미완료 시도도 포함 |
| timestamp_s | 원본 배터리 누적 가상시간의 초. 분·UTC·주기별0초로 바꾸지 않음 |
| voltage_v | 원본 팩 전체 pack_voltage_v 숫자 유지.108로 나누지 않음 |
| current_a | 원본 팩 전체 pack_current_a 숫자 유지.2로 나누지 않고 방전+ / 충전·회생− 부호 유지 |
| temperature_c | 원본 module_01_temperature_c. 모든 행에서 같은1번 모듈 센서 채널 사용 |

온도는 전체 팩에 유일한 하나의 실제 온도가 있다는 뜻이 아니라 **같은1번 모듈의 센서 관측값**이다. 출력마다 최고 온도인 모듈을 고르거나9개 센서를 평균하지 않는다. 센서 잡음을 켠 실행에서는 그 영향도 포함될 수 있다. 채널 ID `module_01_temperature_c`와 정의는 `metadata.json`의 `public_export`에 기록한다. 이 채널은1번 모듈에 속한 계산 셀의 평균 온도를 관측하는 채널이며, 개별 셀 온도나 배터리 최고·최저 온도로 읽지 않는다. 이전에 센서 평균으로 만든 파일은 당시 메타데이터를 따르고 새 정의로 소급 해석하지 않는다.

현행 `public_export`는 `schema='pack_raw_six_v1'`, `revision=2`, `temperature='fixed_module_sensor'`, `temperature_channel_id='module_01_temperature_c'`, `csv_encoding='utf-8'`, `byte_order_mark=false`를 기록한다. CSV는 **BOM 없는 UTF-8**이다. 같은 `metadata.json`의 `acquisition_metadata`에 새 ZIP의 측정 기준·채널·단위·시각·사이클 정의를 넣으며 별도 메타데이터 파일을 추가할 필요는 없다.

단일 실행의 EV-001은 해당 파일 안의 기본 식별자다. 서로 다른 배터리·실험에서 EV-001이 반복된다고 같은 물리 배터리라고 합치지 않는다. 저장 이력·플릿 차량 ID·원본 팩 식별자를 메타데이터와 함께 관리한다.

새 `battery_plant_raw_input_20261104.zip`의 명세와 [이현이 모델 Input 및 Output](https://app.notion.com/p/40e8df1f4d7a80b0a4bcf4724e0c41f5)은 원시6열, 초, 방전+ / 충전·회생−, 동일 고정 센서·모듈 사용을 요구한다. 팩 기준은 메타데이터에 명시한다. 이전 Stanford MAT 전처리 예시의 **분·충전 양수 설정은 별도 원본 자료의 설정**이며 `timestamp_s` CSV에 자동으로 이식하지 않는다.

## 사이클과 행을 보존하는 규칙

자동 출력은 실제로 수락된 관측의 순서·시각·팩 전압·팩 전류를 보존한다. 완료한 회차만 필터링하거나 사이클 번호를 다시 매기지 않는다. 준비0, 일반 비사이클0, 미완료 시도도 자료에 남는다. 번호나 행 존재만으로 완료라고 판단하지 말고 `metadata.json`의 `cycle_protocol`을 확인한다.

세부 회차별 완료·미완료 기록은 내부 `private/diagnostics/cycle_summary.csv`에 있다. 같은 시간의 이전 사이클 끝과 다음 사이클 시작이 함께 존재할 수 있으므로 시간 하나만으로 중복 제거하지 않는다. 서로 다른 차량의 누적0초도 같은 현실 시각이 아니다.

노션의 입력 표는 `cycle_id`를 실제 주행 구간 번호라고 설명하고, 입력 후 EFC로 환산할 계획을 적고 있다. 현행 시뮬레이터는 충방전 **시도 번호**를 보존하므로 이것을 학습용 완전등가사이클 번호와 같다고 간주하지 않는다. 일반 주행0·준비0·충방전 시도의 충전/휴지를 어떤 단위로 묶을지는 실제 reader와 합의해야 한다. 현재 CSV 번호를 임의로 EFC라고 바꾸거나 완료 횟수를 늘리지 않는다.

6열에는 `interval_s`와 `cycle_stage`가 없다. 전류는 직전 계산 구간 동안 유지한 값이며 간격은 주행·충전·휴지·종료 조건에 따라 달라질 수 있다. 정밀 적산이나 충전·회생 구분이 필요한 전처리는 메타데이터의 정의와 내부 진단을 확인해 소비 규칙을 정해야 한다. CSV만 보고 고정1초·분 단위·완료 사이클이라고 가정하지 않는다.

## 결과 폴더

프로젝트 폴더를 기준으로 화면 실행은 `runs/실행ID/result/`, 명령 실행은 지정한 `outputs/실행ID/`에 저장한다.

| 위치 | 내용 |
| --- | --- |
| team_data/raw_input.csv | 최종 팩 기준6열 CSV 하나 |
| team_data/metadata.json | 단위·부호·고정 온도 채널·형식·관측 수·사이클 완료·모델·출처 정보 |
| team_data/model_contract.json | 화학계·시각·EFC·라벨·팩 기준 입력 계약. 이력 실행 시 생성 |
| team_data/observation_analysis.json | 관측 요약·품질·SOH와 특징 준비 조건. 실제15특징 입력 배열은 아님 |
| vehicles/차량ID/team_data/raw_input.csv | 플릿의 차량별6열 CSV |
| team_data/fleet_manifest.json | 플릿 차량별 실행 상태와 파일 목록 |
| team_data/fleet_csv.zip | 통합/차량별6열 CSV와 공개 JSON 모음 |
| private/diagnostics/ | 기존 상세 OBD·셀 V/I/T·사이클·SOH·이력·열·전력 CSV 등 내부 진단 |
| private/sessions/ | 사이클·일정의 세션별 상세 결과 |

이력·플릿을 켜지 않으면 해당 JSON이나 하위 폴더가 없을 수 있다. 최종 `team_data/`에는 raw_input.csv 이외의 CSV를 추가하지 않는다. 상세 관측을 생성하고 집계하는 계산 과정, 배터리 DB와 물리 모델은 그대로 사용한다. 과거2RC·100회 실험 파일을 새 형식으로 다시 쓰지 않는다.

## 모델 연결에서 아직 확인할 부분

요청한6열 파일을 만드는 것과 실제 전처리기·CNN+LSTM이 팩 데이터를 수용해 의미 있는 예측을 내는 것은 별도 확인이 필요하다. 이현이의 기존 `preprocessor_output.zip`은 전처리 후15특징·5/100사이클 입력 배열의 예시였다. 새 `battery_plant_raw_input_20261104.zip`은 원시 CSV 전달 명세와 예시이며 두 ZIP 모두 실제 원시 CSV reader·전처리 실행 코드·학습 가중치를 제공한 것은 아니다.

새 설정 예시에서는 시간 `seconds`, 전류 `discharge_positive`를 사용한다. 그러나 `voltage_min_v`, `voltage_max_v`, `dqdv_voltage_step_v`가 `null`로 남아 있다. 팩 기준 공통 전압 창과 dQ/dV 간격을 실제 관측 범위에 맞게 합의하고 채운 뒤, 실제 코드로 실행해야 한다. 열 이름·값의 유한성·채널 정의 검사 통과만으로15특징 추출 또는 예측 성공을 주장하지 않는다.

그 예시의 셀 기준 전압 격자·용량 척도·표준화를 팩 입력에 어떻게 적용하는지는 실제 코드로 확인해야 한다. 기존 예시는5사이클에서700회 초과 여부 분류,100사이클에서총수명 회귀를 목표로 한다. 이를 검증된 RUL/SOH 정답이라고 바꾸지 않는다. 현재 자동6열에는 가짜 특징값이나 미래 수명 라벨을 추가하지 않는다.

[최종 출력 계약](OUTPUT_CONTRACT.md)과 [예시 ZIP의15특징 연결 감사](../outputs/hyeon_contract_audit_20261104/report.html)를 함께 읽는다. 감사 보고서의 예전 셀 원시 출력 비교는 당시의 검토 기록이며, 현재 기본 전달 파일은 이 문서의 팩 기준6열이다.
