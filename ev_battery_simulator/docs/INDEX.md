# 문서 목차

정리 기준: **2026-11-03**. 기존 화면은 유지하고 새 기본 계산을 DFN으로 전환했다. 사용법과 과거 개발 기록을 구분한다. 과거 기록의 숫자·모델·미구현 항목은 해당 날짜의 상태이며 현행 설명으로 그대로 옮기지 않는다.

## 현재 사용할 문서

| 문서 | 내용 |
| --- | --- |
| [프로젝트 시작점](../README.md) | 실행·VS Code 편집·모델·핵심 한계 |
| [DFN 전환·보존 범위](DFN_INTEGRATION.md) | 기존 UI 유지·E78 보정·DFN/2RC 이력 분리·현행 한계 |
| [사이클 운전](CYCLE_GUIDE.md) | 충방전 조건·완료/미완료·EFC·이력 |
| [통합 화면·플릿](FLEET_GUIDE.md) | 플릿 ON/OFF·+차량 등록·차량별 조건·CSV/ZIP |
| [관측 분석·입력 준비](ANALYSIS_GUIDE.md) | 공개 CSV 품질·운행 요약·SOH 유효성·특징 가능성 |
| [계산 구조](ARCHITECTURE.md) | DFN·팩/열·전력·조건부 노화·관측/저장 |
| [출력 계약](OUTPUT_CONTRACT.md) | 사진 항목·149/152/154열·216셀 VIT·시간/단위 |
| [검증 범위](VALIDATION.md) | 프로그램 검사와 실측 평가의 구분·남은 검증 |
| [프로젝트 연결](PROJECT_ALIGNMENT.md) | 플릿 목표·팀원 입력·정보 경계·Fusion 조건 |
| [팀원 진행 정리](TEAM_PROGRESS_20261101.md) | 이번에 읽은 노션의 상세 진행·중단·남은 일 |
| [파일 정리 기록](MAINTENANCE_20261101.md) | 정리 범위·보존 대상·실제 실행 여부 |
| [편집·보정 안내](CALIBRATION_GUIDE.txt) | 실제 파일·도구·보정 범위 |
| [데이터 기반 주행](data_driving_modes.md) | 합성 도심/고속도로/일반 입력·이벤트 의미 |
| [SOC 정의](SOC_DEFINITIONS.md) | BMS/표시/물리 SOC 구분 |

## 보존한 운용 가정·2RC 검증 근거

- [노화 출처](AGING_SOURCES.md), [실측 셀 편차](CELL_VARIATION_SOURCES.md)
- [216셀 전환 기록](REALISM_UPGRADE.md), [열 재보정](THERMAL_RECALIBRATION.md), [차량 부하 재보정](VEHICLE_RECALIBRATION.md)
- [주차·냉각 운영 정책](OPERATING_POLICIES.md), [주차 근거 조사](parking_evidence_research.md)
- [전력 제어 수정](POWER_CONTROL_CORRECTION.md), [그 검증](POWER_CONTROL_VALIDATION.md), [점진적 회생 정책](PROGRESSIVE_REGEN_POLICY.md)
- [외부 ID.3 근거 조사](id3_external_evidence.md)

이 기록의 검증 수치는 해당 파일의 날짜·모델·입력·해석 범위와 함께 사용한다. 기존2RC 전압·온도 성능을 새 DFN 성능으로 옮기거나 전체 수명·리튬도금 안전 보증으로 확대하지 않는다. 현행 DFN의 근거와 범위는 [DFN 전환 문서](DFN_INTEGRATION.md)를 우선한다.

## 과거 개발·조사 기록

아래는 버리지 않은 근거 자료이며 현재 사용법을 대신하지 않는다.

- [반복 일수 방식](LIFETIME_GUIDE.md): 이전 run_lifetime.py 재현용. 현재 화면은 사이클 수를 사용한다.
- [이전 맞춤 주행 화면](DRIVING_COMPARISON.txt): 구간을 직접 추가하던 이전 UI 안내.
- [수정 전 기본값 감사](ASSUMPTIONS_REVIEW.md), [그 코드 상세](defaults_code_audit.md), assumptions_audit_snapshot.json.
- [전력 수정 전 방향성 결과](DIRECTIONALITY_VALIDATION_RESULT.md), [온도 상세](TEMPERATURE_DIRECTIONAL_FINDINGS.md), [당시 시험 설계 검토](DIRECTIONALITY_TEST_DESIGN_REVIEW.md).
- [영하 회생 조사](COLD_REGEN_EVIDENCE.md), [충전 지도 조사](CHARGE_CURRENT_MAP_SEARCH.md), [ID.3 탐색 상세](ID3_CHARGE_MAP_SEARCH.md), [대안 지도](CHARGE_MAP_ALTERNATIVES.md).
- 기존 화면 PNG는 당시 발표/변경 증빙이다. 현재 UI와 같다고 안내하지 않는다.

예전 결과·스냅샷은 내부 재현 근거로 보존하며, 팀원에게 주는 입력은 해당 실행의 team_data/다. private/와 보정용 실측 정답을 함께 입력 특징으로 넘기지 않는다.
