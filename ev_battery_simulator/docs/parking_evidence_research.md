# 주차 전력 20 W 근거 조사

조사일: 2026-10-28. 범위: 제조사 설명서·제조사 기술 자료·차량 부품사 원문·OEM 저자 학술 논문 초록. 시뮬레이터 코드는 변경하지 않았다.

## 판정

현재의 `park_power_w=20`은 **ID.3 실측 평균으로 검증되지 않은 시나리오 가정값**이다. 확인한 자료로는 모든 EV에 공통인 주차 평균 전력을 제시할 수 없다. 차량이 잠든 상태, 깨어 있는 상태, 감시·공조·배터리 열관리 상태를 구분해야 한다.

20 W는 하루 0.48 kWh이다. 예시 배터리 에너지를 60 kWh로 가정하면 하루 0.8%, 58 kWh를 가정하면 약0.83%에 해당한다. 이 계산이 특정 차량의 실제 평균 소비를 입증하지는 않는다.

## 1차 출처 6개

| 출처 | 확인한 내용·위치 | 시뮬레이터에 적용 가능한 결론 | 적용하면 안 되는 해석 |
| --- | --- | --- | --- |
| [Tesla Model 3 공식 설명서 — High Voltage Battery Information](https://www.tesla.com/ownersmanual/2017_2023_model3/en_il/GUID-7FE78D73-0A17-47C4-B21B-54F641FFAEF4.html) | Battery Care: 주행하지 않을 때 전장품을 위해 배터리가 소모되며 약1%/day, 환경·차량 구성·설정에 따라 달라짐. 앞부분 Note: 미연결 유휴 상태에서 시스템 시험과 저전압 배터리 재충전을 위해 주기적으로 HV 에너지를 사용함. | 장기 주차의 HV 소비는 연속 일정 전류보다 간헐적인 기동·보충 충전을 포함할 수 있다. | 약1%/day는 Tesla 사용자 안내이며 ID.3·전체 EV의 실측 통계 평균이 아니다. |
| [Tesla 공식 Range Tips](https://www.tesla.com/en_ie/support/range) | Non-Driving Energy Consumption, FAQ: 감시·공조·과열방지·예열·인포테인먼트가 주차 소비에 기여. 외기온 FAQ: 주행하지 않아도 HV 배터리 온도를 감시·조절해 압축기가 작동할 수 있음. | 주차 시 열관리·편의 기능을 별도 상태로 다루는 것이 타당하다. | 해당 기능들의 W 값이나 ID.3 열관리 작동 기준을 이 문서에서 얻을 수는 없다. |
| [Dutta·Overs(Jaguar Land Rover), SAE 2025-01-8192 — 공식 학회 배포 초록](https://tech.jsae.or.jp/paperinfo/en/content/sae2025-01.155/) · [출판사 DOI](https://doi.org/10.4271/2025-01-8192) | 2025-04 논문 초록: 저전압 전원 저장장치가 sleep/standby에서 최대0.4 W를 담당하는 사례. 시리즈 생산 EV의 관리 전략을 다루나 전체 실험 조건은 유료 원문에 있어 확인하지 못함. | 매우 낮은 LV sleep 전력 사례가 있으므로 20 W를 보편적 deep-sleep 전력으로 주장하기 어렵다. | 0.4 W는 LV 계통 문맥이며 HV 팩 전체의 24시간 평균이나 전체 EV 평균으로 대체할 수 없다. |
| [Vitesco Technologies, Rösel 외 — GaN DC/DC 및 OBC 기술 논문 PDF](https://www.vitesco-technologies.com/getmedia/4b6b2f25-43d9-45c8-9c60-dd250fc6cd1b/220425_Paper-Gerd-Rosel_WMS22.pdf#page=15) | PDF15쪽, §3.2 Micro DC/DC requirements: LV deep-sleep 설계 사례는 20 mA 제한과 평균300 mW 미만. wake-up/full system check는 짧은 시간250 W 미만의 전력 대응을 설명. 그림에 initial shutdown/light sleep/system check/recharge/deep sleep 단계가 나타남. | sleep와 wake-up을 구분해야 한다는 직접적인 부품사 기술 근거다. | 300 mW와250 W를 합치거나 시간 비중 없이 평균내면 안 된다. 이는 특정 LV 설계 설명이고 ID.3 전체 차량의 측정 평균이 아니다. |
| [Volkswagen 공식 — Cold weather care for your EV](https://www.vw.com/en/newsroom/everything-electric/cold-weather-care-for-ev.html) | 2025-10 글, myVW 구역: 12 V 배터리가 필수 기능과 기동을 지원하며 Energy Management 기능이 필요시 HV 에너지를 활용해 원격 명령 응답을 지원함. 문맥은 주로 미국 ID.4 등 해당 VW EV다. | VW에서도 LV/HV 전력 전달과 원격 기능 설정이 소비에 영향을 준다. | 미국 차종의 기능 설명을 현재 시뮬레이터 대상 ID.3 모든 연식에 동일하게 적용하거나 정량 W 근거로 삼을 수 없다. |
| [Volkswagen UK 공식 — ID. software 2.4](https://www.volkswagen.co.uk/en/owners-and-services/my-car/software-update/software-update-2-4.html) | Optimised thermal management 구역: 낮은 외기온의 열관리 개선으로 부가 소비를 줄일 수 있다고 명시. 새로운12 V 배터리도 포함. | 같은 ID 계열도 소프트웨어/열관리 버전에 따라 소비 특성이 달라질 수 있다. | 소프트웨어 구분 없이 일정한 평균 주차 W 또는 고정 냉각 작동점을 실제 OEM 제어값이라고 부를 수 없다. |

위 Vitesco URL은 파일명의 대문자/소문자가 중요하다. 소문자 `paper-gerd-rosel_wms22.pdf`는 검색에 잡히지만 직접 열면404였고, 표에 넣은 `Paper-Gerd-Rosel_WMS22.pdf` 원문은 정상 열람했다.

## 단위와 측정 경계

- **HV 배터리 DC 전력**: 현재 모델이 20 W를 차감하는 경계. 팩전류와 팩전압으로 계산한다.
- **12 V 배터리/전장품 전력**: HV와 분리되어 LV 배터리에서 일시 공급될 수 있다. DC/DC 재충전과 변환 손실·기동 주기를 알기 전에는 HV 전력과 동일시할 수 없다.
- **충전기/벽전원 전력**: EVSE 자체 대기전력과 충전 손실이 섞일 수 있어 차량 배터리의 주차 방전 전력과 동일하지 않다.
- **SOC 감소율**: 차종별 SOC 계산·해상도·가용 용량·온도 영향을 받는다. 단일 짧은 구간 SOC 변화만으로 정확한 W를 식별하기 어렵다.
- **셀 자가방전**: 주차 중 전장품 소비와 별개 현상이다. 모델의20 W에 전장품과 자가방전이 모두 실측으로 반영되었다고 표현하면 안 된다.

## Tesla 1%/day를 전력으로 바꾸는 예시의 한계

가용 에너지 `E=60 kWh`를 별도로 가정하고 SOC1%를 에너지1%로 근사할 때만 `0.01×60/24=0.025 kW=25 W`이다. 60 kWh는 이 계산의 예시일 뿐, 해당 설명서가 지정한 단일 배터리 용량이 아니다. 모델의156 Ah 정격과 셀전압을 임의로 곱해 Tesla에 적용하거나 이 결과를 ID.3 평균으로 부르는 것도 타당하지 않다.

## 현재 구현에서 공개해야 할 한계

현재 구현은 주차 전력20 W를 HV 팩에서 계속 차감하고 같은 열 모델을 계속 구동한다. 12 V 배터리의 별도 저장 상태, contactor 열림, 잠들기까지의 과도 구간, 주기적인12 V 재충전, 원격 접속/감시, 주차 전용 열관리 제어를 재현한 모델은 아니다. 특히 열배출 근사는 전기소비와 별도 결합되지 않아20 W가 냉각·공조 에너지까지 설명한다고 주장할 수 없다.

현재 적합한 표기는 **주차 대기전력 가정20 W — 실차 평균 미검증 / HV 등가의 일정 부하 근사**다. 근거 없이0.3 W·0.4 W·25 W 중 하나를 새 보편값으로 교체하는 것도 정당화되지 않는다.

## 검증에 필요한 추가 측정

대상 ID.3의 연식·배터리·소프트웨어, 주차 전 주행과 배터리 온도, 외기온, HVAC/원격/감시 설정, 충전 연결 상태를 고정한다. HV 전압/전류와 LV 배터리 전압/전류·SOC, 접촉기 및DC/DC 작동 여부를 함께 기록해 차량 종료 과도기와 장시간 sleep/wake 구간을 분리하고 일일 HV 에너지 적분을 검증해야 한다. 이 조건별 반복 표본이 있어야 해당 조건의 평균·분산을 추정할 수 있다.
