# ID.3 모델 기본값의 외부 근거 대조

검토일: 2026-10-28. 대상: 현재 UI v3 → ID.3 Thevenin 2RC 108S2P 설정.
이 문서는 웹 1차 자료와 로컬 식별 코드를 대조한 조사 기록이다. 조사 자체로 모델 계수나 실행 코드를 바꾸지는 않았다.

## 판정

현재 값들은 **전기차 전체의 평균값이 아니다.** 특정 2020년형 Volkswagen ID.3 차량·셀의 공개 측정, 그 자료에 대한 우리 모델의 적합 결과, 기능 구현을 위한 가정이 섞여 있다. 논문에 같은 숫자가 있다고 해서 실제 운행 조건에서 일정하게 유지되는 평균으로 해석할 수는 없다.

## 외부에서 확인한 차종·셀 근거

| 현재 항목 | 대조 결과 | 적용 범위 |
| --- | --- | --- |
| 108S2P·9모듈·216셀·58kWh net | TUM UDS 원문 저장소의 Fleet Specifications에 일치 [S1] | 2020 ID.3 Pro Performance와 해당 공개 차량군. 다른 EV 공통값 아님 |
| 차량 질량 1820kg | Wassiliadis et al. 2022 §2.1에 무적재 실측질량으로 명시. 제조사 기재 1891kg와도 구별 [S2] | 특정 실험차 무적재 조건. 사람·짐을 더한 주행질량의 평균 아님 |
| 셀 정격 78Ah | 원 논문에서 제조사 명목 사양으로 구별. 같은 연구의 24셀 측정 평균은 78.96Ah, 중앙값 79.06Ah [S2] | 정격값·실측 평균·가용 용량을 같은 개념으로 쓰면 안 됨 |
| 원 논문의 용량 범위 | C/40 셀 시험의 확장 전압 범위에서는 80.45Ah, 차량 접근 범위에서는 셀당 평균 74.76Ah로 구별 [S2] | 시험 전압·C-rate·SOC 정의를 함께 명시해야 비교 가능 |
| NMC/graphite 대형 pouch | 원 데이터 계열을 사용하는 동료심사 연구의 셀 사양에 78Ah NMC/graphite로 명시 [S3] | 해당 셀 계열의 화학계. NMC 비율까지 현재 모델에서 확인한 것은 아님 |
| 도로저항 f0=110N, f1=0.855N/(km/h), f2=0.02445N/(km/h)^2 | Rosenberger & Lienkamp 2024 Table I에 정확히 일치. 표 주석상 CoC/등록 서류 값 [S4] | 같은 연구계열 ID.3 1st Edition. EV 평균·타이어별 불변값 아님 |
| 열용량 1150.545J/K | Teichert의 TUM 박사학위논문 §3.2.5에서 1.101kg × 1045J/(kg·K)로 계산하는 절차 확인. 1045는 유사 형식·화학계 6셀 비열의 문헌 평균을 채택한 가정 [S5] | 질량은 해당 셀 실측, 비열은 해당 셀 직접 측정으로 검증한 값이 아님 |

2024년 동일 연구차량 분석에는 회전관성 추가질량 78.82kg와 시험질량 1937.5kg, 총 시험질량 2016.3kg도 별도로 나타난다 [S4]. 현재 차량부하 식은 1820kg만 사용하므로, 탑승자·장비·회전관성까지 그 논문의 시험조건 그대로 재현한다고 표현하면 안 된다. 도로저항 계수와 별개로 유효 질량을 검토해야 한다.

## 외부 사양이 아니라 로컬 데이터 적합 또는 구현 가정인 값

다음 판정 근거는 프로젝트의 식별 코드 및 저장된 JSON이다. 이 숫자 자체를 외부 논문의 측정 평균으로 제시할 수 없다.

| 값 | 실제 생성 근거 | 판정·주의 |
| --- | --- | --- |
| 구동 효율 0.8600494856 | tools/calibrate_id3.py의 least_squares. 참조 Highway 앞 60%의 배터리 전력과 ID1 TRAIN SOC 종단 차이를 함께 적합 | 데이터에 맞춘 상수 유효 효율. 속도·토크·온도별 OEM 효율 지도 아님 |
| 회생 효율 0.95 | 위 적합에서 상한을 0.95로 제한했으며 결과가 그 상한에 도달 | 경계에 붙은 식별값. 실제 평균 95%가 입증된 것이 아님. 모델 오차의 보상 가능성 있음 |
| 보조전력 보정 +1267.114W | 같은 최적화가 낸 extra_aux 값 | 냉난방 등의 개별 소비를 계측해 합산한 값 아님 |
| 기본 보조전력 1967.114W | ID1 TRAIN 보조전력 중앙값 700W + 위 보정값 | 원본의 중앙값조차 1967W가 아님. 특정 데이터셋의 보정 포함 기본값 |
| 회생 상한 75kW | fit power_trace와 설정에 고정 상수로 입력 | 이번 조사에서 ID.3 OEM 한계 75kW로 확인한 직접 근거 없음 |
| 주행 계획 전력 상한 109.723kW | calibration/driving_dynamics.json: 참조 주행의 99백분위 기반 | 실차에서 보인 전력 분포의 계획용 통계량. 제조사 최대 출력 사양 아님 |
| 보통/급격 가감속 상수 | TRAIN 속도 변화에서 뽑은 90%, 99.5% 분위수 | 평균값 아님. 1초/5초 원본 샘플 간격 때문에 순간 피크를 완전히 재현하지 못함 |
| BMS SOC 용량척도 148.5308Ah | tools/calibrate_long_dynamics.py에서 두 TRAIN 초기 저전류 표본의 OCV 역산으로 초기 SOC 선형 대응을 구함 | 독립 용량시험 평균 아님. 물리 셀 정격 78Ah×2=156Ah와 별개로 유지 |
| 냉각 개입 25°C, 셀당 최대 열제거 25W | tools/calibrate_long_dynamics.py에서 구조를 먼저 정한 뒤 열 계수 적합 | 제조사 냉각 제어 설정값 아님. 열제거율과 전기 소비전력은 다른 양이며 별도 전기 소비 연결 없음 |

추가 경계 도달: 냉각 열전달 계수 약 30W/K는 상한 30W/K, Jig 열용량 약 100J/K는 하한 100J/K에 붙었다. 유일하게 식별된 실차 물성으로 간주하면 안 된다. 전용 주차 열관리·절전 제어에 대한 검증은 별개다.

VW 공식 2020 ID.3 자료는 전기 모터를 통한 회생이 대략 0.3g 감속까지 개입한다고 설명한다 [S6]. 이것은 **75kW 고정 상한** 또는 **효율 95%**를 증명하는 자료가 아니다. 속도에 따라 같은 감속도의 기계 출력은 달라지고, 배터리 수용한계도 별도로 작용한다. 다른 ID.4/4MOTION 등의 수치를 현재 ID.3 설정으로 옮기지 않았다.

## 검증 숫자의 범위

calibration/headline_metrics.json 및 id3_vehicle.json에서 현재 저장된 결과:

- 참조 Highway 뒤 40%: 차량부하 전력 MAE 3.8289kW, RMSE 5.5764kW. 같은 한 주행 기록을 시간으로 나눈 평가이며 다른 차량에 대한 검증이 아니다.
- 참조 전류 재생 기반 배터리 평가의 Highway 뒤 40%: 팩 전압 MAE 1.4940V, 온도 MAE 2.3098°C, SOC MAE 1.2647%p.
- 마지막 별도 40→80 충전 확인: 전압 MAE 1.1464V, 온도 MAE 0.6548°C, SOC MAE 0.3158%p.
- ID1 최종 적격 holdout 14개 주행 평균: 전압 MAE 2.7650V, SOC MAE 0.3212%p, 종단 SOC 절대오차 0.6083%p. 최초 분할의 전체 holdout 수와 최종 적격 평가 수는 다르다.

참조 전류를 입력한 배터리 전압/온도 평가는 속도→전류 생성 오차를 포함하는 전체 차량 시뮬레이터 검증과 구별해야 한다. ID1에는 팩 전류가 없으므로 ID1에 대한 전류 시계열 정확도는 위 결과로 검증되지 않았다. 주차 20W·절전 동작·셀 간 편차·극저온·혹서·다른 차종에 대한 타당성을 위 수치로 주장할 수 없다.

## 외부 출처

- [S1] TUMFTM, Electric Vehicle Usage Data Set, Fleet Specifications: https://github.com/TUMFTM/electric-vehicle-uds-dataset
- [S2] Wassiliadis et al., Quantifying the state of the art of electric powertrains in battery electric vehicles: Range, efficiency, and lifetime from component to system level of the Volkswagen ID.3, eTransportation 12 (2022) 100167. DOI: https://doi.org/10.1016/j.etran.2022.100167 ; TUM 원문: https://mediatum.ub.tum.de/doc/1765531/document.pdf ; 연구기관 공개 미러: https://www.hub-edrive.de/fileadmin/media/Publikation/Quantifying_the_state_of_the_art_of_electric_powertrains_in_battery_electric_vehicles__Range__efficiency__and_lifetime_from_component_to_system_level_of_the_Volkswagen_ID.3.pdf
- [S3] Co-estimation of state of charge and capacity for battery packs in real electric vehicles with few representative cells and physics-informed machine learning, Energy (2024), Dataset 절: https://www.sciencedirect.com/science/article/pii/S0360544224022941
- [S4] Rosenberger & Lienkamp, Vehicle Parameter and Electric Powertrain Efficiency Analysis Using Real-Driving Data, IJEETC 13(6), 494–502 (2024), Table I / p.495. DOI: https://doi.org/10.18178/ijeetc.13.6.494-502 ; 발행사 원문: https://www.ijeetc.com/vol13/IJEETC-V13N6-494.pdf ; 기사 페이지: https://www.ijeetc.com/show-245-1865-1.html
- [S5] Olaf Teichert, Battery Design for Battery-electric Long-Haul Trucks, TUM dissertation, §3.2.5: https://mediatum.ub.tum.de/doc/1705700/1705700.pdf
- [S6] Volkswagen, The new ID.3, International driving event / July 2020, p.22, Recuperation up to 0.3g: https://www.volkswagen-newsroom.com/en/the-new-id3-6240/download

접근 범위: 일부 PDF 직접 열기는 서버 429/타임아웃으로 실패했다. 위 표의 해당 내용은 검색 도구가 반환한 원문 색인 단락·표를 직접 대조했으며 PDF 전체 다운로드·전체 페이지 시각 검토를 완료했다고 주장하지 않는다. 파일명·DOI·표 번호를 명시해 후속 확인이 가능하도록 했다. 로컬 원자료 URL·해시는 datasets/id3_reference/*.source.json에 보존되어 있다.
