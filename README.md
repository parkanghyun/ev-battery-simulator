# EV 배터리 디지털 트윈 시뮬레이터 (LG M50T · DFN)

**[시뮬레이터 웹 체험 열기](https://parkanghyun.github.io/ev-battery-simulator/)**

설치 없이 여름·겨울 주행을 골라 재생해 보세요. 그래프에서 원하는 시점의 팩 전압·전류·잔량·온도를 확인할 수 있습니다. 두 예시는 실도로 속도 기록을 입력해 M50T 배터리 모델로 계산한 결과입니다.

> 국민대 미래자동차 캡스톤 **DEEPFAST (팀 뽀삐)** 에서 딥러닝 열화 진단 모델의 **학습 데이터를 만들기 위해** 직접 설계·구현한 전기차 배터리 팩 시뮬레이터입니다.

## 왜 만들었나

전기차 배터리가 **왜** 닳았는지(리튬 손실인지, 음극·양극 활물질 손실인지)를 딥러닝으로 진단하려면, "주행 기록 → 열화 원인"이 짝지어진 데이터가 대량으로 필요합니다. 그런데 실제 차량에서는 배터리를 뜯어 보지 않는 한 열화 원인을 알 수 없습니다.

그래서 **원인을 알고 있는 데이터**를 만들 수 있는 물리 기반 시뮬레이터를 만들었습니다. 주행·주차·충전 조건을 넣으면, 전기화학 모델(DFN)이 팩 안의 셀 하나하나의 내부 상태를 계산하고, 차량 BMS가 실제로 볼 수 있는 값(팩 전압·전류·온도)만 CSV로 내보냅니다.

## 무엇을 하나

- **셀 모델:** LG M50T(21700) 셀을 PyBaMM 기반 DFN(Doyle-Fuller-Newman) 전기화학 모델로 계산
- **팩 모델:** 108S32P(셀 3,456개) 가상 팩 → 직렬 27구역 × 병렬 8대표 = **216개 독립 DFN 상태**로 축약 계산 (약한 셀·고저항 셀 그룹은 따로 유지)
- **차량 부하:** 주행 속도 프로파일 → 도로 부하·회생제동·보조전력 → 팩 전력 요구, 전압 한계 안에서 전력 제어
- **운용 시나리오:** 일반 주행, 충전·주차, 사이클 반복, 수명(장기), **여러 대 차량(플릿)** 동시 생성
- **출력:** 팀원 딥러닝 모델의 입력 형식에 맞춘 6열 CSV
  `vehicle_id, cycle_id, timestamp_s, voltage_v, current_a, temperature_c`
- **웹 컨트롤 패널:** 조건 입력 → 실행 → 결과 그래프·CSV 다운로드

## 성능 최적화 (직접 수행)

| 단계 | 내용 | 결과 (동일 3초 시험, 8작업자) |
|---|---|---|
| 병렬화 | 상주 작업자 4 → 8 | 전체 61.2 → 44.1초 |
| 네이티브 컴파일 | 같은 수식을 C로 컴파일(GCC 있을 때 자동) | 계산 구간 34.2 → 13.5초 (2.5배) |
| 저장·검사 순회 축소, native batch | 상태 해시·형식은 유지 | 전체 23.1초 |

### 축소 모델(ROM)·셀 그룹화

| 단계 | 방법 | 결과 |
|---|---|---|
| 셀 그룹화 | 864 → 216개 대표 상태, 격자 축소 | 8초 팩 시험 58.48 → 9.68초 (6.04배), 팩 전압 최대 차 0.10% |
| 자체 ROM | DFN 식을 16개 축소 좌표로 근사, 상태를 이어받아 기준점 갱신 | 216셀 일괄 계산에서 원본 DFN 대비 5.94배, 전압 차 약 2.7 μV |

각 배수는 서로 다른 시험 결과라 곱하지 않습니다.
코드: `ev_battery_electrochemical/echem/m50t_rom.py`, `m50t_series_grouping.py`

모든 최적화 단계에서 전체 저장 상태(약 75만 개 수치)와 열량의 차이가 0인지 검사해, **속도를 높여도 결과가 바뀌지 않음**을 확인했습니다.

## 검증과 한계

- 보정에 쓰지 않은 신품 M50T 셀의 저율 방전: 용량 오차 약 −0.08 %, 전압 RMSE 약 48 mV
- 이는 **셀 수준 저율 방전 검증**이며, 실차·저온·수명 전체 정확도를 보증하지 않습니다.
- 팩 구성·냉각·차량 도로 부하는 공개 실차 자료를 옮겨 온 **가정**입니다. 실제 판매 차량의 OEM 팩을 복제한 것이 아닙니다.
- 자세한 근거: `ev_battery_simulator/docs/M50T_전환_설명.md`, `ev_battery_simulator/docs/VALIDATION.md`

## 폴더 구조

```
ev_battery_simulator/        차량·팩 시뮬레이터, 웹 UI, 실행 스크립트
  evsim/                     차량 부하, 전력 제어, 팩 연결, CSV 출력
  ui/                        웹 컨트롤 패널
  configs/                   실행 조건(JSON)
  tests/                     검사
  docs/                      설계·검증 문서
ev_battery_electrochemical/  공유 전기화학 엔진(echem), 보정 도구, 검사
```

> 두 폴더는 **같은 상위 폴더 안에 나란히** 있어야 합니다. 시뮬레이터가 `../ev_battery_electrochemical` 을 상대 경로로 불러옵니다.

## 실행 방법

Python 3.13 기준입니다.

```bash
cd ev_battery_simulator
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python control_panel.py                               # 웹 컨트롤 패널 (http://127.0.0.1:8766)
python simulate.py --config configs/m50t_dfn.json     # 기본 조건 1회 실행
python run_cycles.py --config configs/m50t_cycles.json
python -m unittest discover -s tests -p "test_m50t*.py"   # 검사
```

Windows에서는 `00_SETUP.cmd` → `01_CONTROL_PANEL.cmd` 순서로 더블클릭해도 됩니다.

## 데이터

용량·라이선스 문제로 **원본 데이터셋(약 1.9 GB)과 실행 결과는 저장소에 포함하지 않았습니다.** 보정·검증에 사용한 공개 자료는 각 문서에 출처(DOI)를 적어 두었습니다.

- LG M50T 셀 실측 자료 (TUM mediaTUM, doi:10.14459/2022mp1656314) 등 — `ev_battery_electrochemical/docs/`
- 실차 주행·충전 참고 자료(VW ID.3, TUM 주행 자료, KU Leuven) — `ev_battery_simulator/docs/AGING_SOURCES.md`, `CELL_VARIATION_SOURCES.md`

필요한 파일은 각 출처에서 내려받아 `ev_battery_simulator/datasets/` 아래에 두면 됩니다.

## 기술 스택

Python · PyBaMM(DFN) · CasADi/C 네이티브 컴파일 · multiprocessing · PyArrow · HTML/JS 웹 UI · AWS EC2(c8a.2xlarge) 원격 실행

## 프로젝트

- 캡스톤: 국민대학교 미래자동차 DEEPFAST — 시뮬레이터로 만든 데이터로 딥러닝이 배터리 열화 원인을 진단
- 담당: 박강현 (배터리 시뮬레이터 설계·구현·검증)
