# 온도 × SOC별 허용 충전전류 지도 조사

2026-10-29 후속 변경: 아래 내용은 조사 당시의 기록입니다. 이후 사용자 요청으로 ID.3 주행 회생에 임시 온도·SOC 근사 지도를 적용했습니다. [현재 정책과 검증](PROGRESSIVE_REGEN_POLICY.md)을 참고하세요. 외부 충전 정책은 유지합니다.

조사일: 2026-10-29. 대상: 현재 프로젝트의 2020 VW ID.3 Pro Performance 58 kWh 참조 모델. 이번 작업은 근거 조사이며 시뮬레이터의 계수와 0°C 회생 정책을 변경하지 않았다.

## 결론

실차 회생 시험으로 만든 온도 × SOC 최대 충전전류 지도는 공개돼 있다. 하지만 이번 검색에서는 현재 ID.3 연식·배터리·소프트웨어에 대응하는 검증된 전체 수치표를 확보하지 못했다. 다른 차종 지도의 전류를 그대로 옮기면 새로운 가정이 된다.

| 자료 | 실제 확보한 내용 | 현재 모델에서의 의미 |
| --- | --- | --- |
| BMW i3, Steinstraeter et al. 2020, Figure 5 | 282개 회생 시험점과 회귀 표면. 배터리 온도 -10~18°C, SOC 16.5~87.1%에서 측정. 단위 팩 A | 공개 실차 지도 사례. ID.3용 정답 표는 아님 |
| Audi A3 e-tron, Burgert et al. 2019, Figure 4 | 기후 챔버에서 온도·SOC를 바꾼 제어기 충·방전 제한 지도 | NMC PHEV 96S·25Ah·8.8kWh로 현재 팩과 다름 |
| VW ID.3 공식 겨울 충전 안내 | 배터리 20°C·SOC 10%에서 100kW 가능; 0°C에서는 초기 전력이 감소한다는 설명 | 외부 DC 충전 예시이며 회생 허용전류 지도가 아님 |
| 공개 MEB UDS/CAN 수신 코드 | BMS의 동적 허용 충전전류·전력 읽기 | 같은 차량에서 온도·SOC와 함께 기록하면 실측 지도 작성 가능. 커뮤니티 해석의 차량별 검증 필요 |
| LG Energy Solution E78 공식 2022 사양 | SOC 50%·25°C·수명 초기·10초 펄스에서 최대 충전전류 참고값 184A | 단일 조건 참고점이며 전체 지도가 아님. 특정 OEM 시스템 기준이라는 각주가 있어 ID.3 팩 한계로 직접 환산 불가 |

## 가장 구체적인 공개 지도: BMW i3

논문: [Range Extension via Electrothermal Recuperation](https://www.mdpi.com/2032-6653/11/2/41), DOI 10.3390/wevj11020041. [TUM 원문](https://mediatum.ub.tum.de/doc/1595496/document.pdf), PDF 8쪽 Figure 5.

검은 점은 시험점이고 색 표면은 적합 결과다. 사설 도로·기후 제어 섀시 시험기·실제 운행을 이용했다. 기록 전류와 차량 모델이 요구한 전류를 비교해 제한 여부를 식별했으므로, BMS 허용값을 직접 읽은 전체 원본 표와는 구분한다. 그래프 축이 30°C까지 보여도 실제 회생 측정 범위는 18°C까지다. 관측 범위 전체가 조밀한 격자라는 뜻도 아니다.

원문 Equation (1)은 계수의 온도·SOC 곱셈항 표기가 빠져 있고 제곱항 단위도 불명확하다. HTML 텍스트뿐 아니라 내려받은 PDF를 직접 렌더링해 확인했다. 다항식 형태를 추정할 수는 있지만 저자 확인 없이 정확한 수식으로 확정하거나 CSV 수치 지도를 생성하지 않았다. 논문의 98.54% 적합도 표현은 ID.3의 예측 정확도가 아니다.

## ID.3에 맞는 자료를 확보하는 경로

[공개 MEB UDS PID 목록](https://raw.githubusercontent.com/raimuucka/OBD2-Volkswagen-MEB-EV-CAN-parameters/main/VW%20MEB%20UDS%20PIDs%20list.csv)의 `Dynamic limit for charging`은 DID `0x1E1B`, 단위 A, 원시 2바이트 / 5로 설명한다. [독립 MEB 수신 구현](https://raw.githubusercontent.com/dalathegreat/Battery-Emulator/main/Software/src/battery/MEB-BATTERY.cpp)도 `BMS_21`에서 허용 충전전류와 전력을 실제 수신한다. 이는 VW 승인 문서가 아닌 공개 역공학 구현이다. 완성된 온도 × SOC 숫자 표는 포함하지 않는다.

동시 기록 권장 항목: 시각, BMS SOC, 계기판 SOC, 배터리 최소·최대·평균 온도, 실제 팩 전류·전압, BMS 허용 충전전류·전력, 셀 전압 극값, 운행/충전 모드, 예열 상태, 배터리 사양과 소프트웨어 버전. 회생과 외부 충전은 별도로 분석한다. 전류 지속시간과 직전 이력도 보존한다. 실제 충전전류가 작다는 이유만으로 허용 한계가 작았다고 판정하면 안 된다.

## 전용 지도로 오인하지 않은 자료

- [VW 공식 안내](https://www.volkswagen.ie/en/electric-cars/software-and-technology/battery-technology/charging-an-electric-car-in-winter.html): 외부 충전 전력 예시. 전압 없는 kW 수치를 특정 A로 확정하지 않는다.
- [LG 공식 E78 참고 사양](https://www.lgensol.com/assets/file/LGES_spec_sheet_cells_2022.pdf): 단일 펄스 조건. 특정 OEM 시스템 기준 각주를 유지한다. 프로젝트의 실제 2020 셀과 제조 사양 개정의 일치 여부도 미확인이다.
- [About:Energy E78 소개](https://www.aboutenergy.io/voltt-battery-library/lg-e78): 공개 페이지의 그래프에는 E78 실측이 아닌 예시 그림이라는 표시가 있다. 공개 지도 근거로 사용하지 않았다. 상세 서비스 데이터는 확보하지 않았다.
- 기존 TUM ID1 및 로컬 ID.3 참조 CSV 헤더에는 회생 허용전류라는 의미가 검증된 전체 지도 신호가 없다. 이 결과는 모든 TUM 원본을 전수 검토했다는 뜻은 아니다.

다른 차종의 팩 A를 용량 비례로 확대하는 것만으로 ID.3 제한이 되지는 않는다. 셀 설계·병렬 연결·전압·제어·지속시간이 다르다. 공통적인 정성 경향과 차종별 정량 한계를 구별한다. 배터리 온도와 외기온도 구별한다.

## 저장 위치와 확인 범위

원문·그림·출처 해시는 `datasets/charge_map_research/`에 저장했다. 세부 ID.3 검색은 `docs/ID3_CHARGE_MAP_SEARCH.md`, 대체 실차 지도 조사 내용은 `docs/CHARGE_MAP_ALTERNATIVES.md`에 있다.

영문·독문 ID.3/MEB 제한 지도 검색, VW 제조사 안내, MEB 공개 디코더, 로컬 TUM 헤더, BMW 원문 지도 및 수식, LG 제조사 사양을 확인했다. 찾지 못한 자료의 비공개·부재 자체를 단정하지 않는다. 이번 조사에 따른 코드 변경과 모델 재시험은 없다.
