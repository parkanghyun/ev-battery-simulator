# 실측 기반 회생 충전전류 지도 후보

2026-10-29 후속 변경: 아래 내용은 조사 당시의 기록입니다. 이후 사용자 요청으로 ID.3 주행 회생에 임시 온도·SOC 근사 지도를 적용했습니다. [현재 정책과 검증](PROGRESSIVE_REGEN_POLICY.md)을 참고하세요. 외부 충전 정책은 유지합니다.

조사일: 2026-10-29. 생산 코드와 기존 저온 정책은 변경하지 않았다.

## 1. BMW i3: 공개된 실제 지도, 가장 유용한 대안

Steinstraeter, Lewke, Buberger, Hentrich, Lienkamp (2020), *Range Extension via Electrothermal Recuperation*, World Electric Vehicle Journal 11(2),41. [원문](https://www.mdpi.com/2032-6653/11/2/41), [저자 기관 PDF](https://mediatum.ub.tum.de/doc/1595496/document.pdf), §3.2, Figure5, PDF8쪽.

282개의 제동 측정점을 사용해 **배터리 온도 × SOC → 팩 최대 회생 전류(A)** 지도를 회귀했다. 전용 도로, 온도 제어 섀시 다이나모미터, 도심·교외·고속도로 주행을 함께 사용했다. 회생 제한 여부는 실제 전류와 차량 모델의 요구 전류 차이로 판별했다. ECU의 허용 전류 신호를 직접 읽은 지도라고 단정하지 않는다.

측정 범위는 배터리 -10~18°C, SOC16.5~87.1%다. 그림 축은30°C까지 표시하지만 측정 범위와 다르다. 색 면은 회귀, 검은 점은 측정이다. 논문 SOC는 계기판100%와 동일하다고 볼 수 없다. 외부 급속충전 연속 허용값으로도 이전할 수 없다. 특정 고정 길이 펄스 사양은 제공하지 않는다.

원본 PDF의 식(1)은 온도·SOC 곱셈 인자가 생략되고 단위 표기도 부정확해 보인다. **자동 추출 문제로 오인하지 않도록 실제 페이지를 렌더링해 확인했다.** 계수만 보고 다항식을 복원하거나 수치CSV를 생성하지 않았다. 논문의98.54%는 원문이 “quadratic error”라고 표현하므로 독립 실차 예측 정확도나 R²로 재명명하지 않는다.

보관: datasets/charge_map_research/BMW_i3_1595496.pdf, BMW_i3_map-08.png, BMW_i3_regen_map.png. 그림만 자른 파일의 출처·좌표·원본 해시는 .source.json에 있다. ID.3 제어 지도로 직접 사용할 근거는 없다.

## 2. Audi A3 e-tron: 차량 제어기가 내보내는 제한 지도

Burgert, Dollinger, Fischer (2019), *Methodology for Modeling a Plugin Hybrid Electric Vehicle Based on Data Logging*. [EVS32 원문](https://www.citelec.org/EVS32/download.php?f=papers/evs32-7400481.pdf), **§3.2**, Figure4, PDF7쪽.

96S·25Ah·8.8kWh NMC PHEV를 온도 챔버에서 냉각하고 온도와SOC를 바꾸어 제어기 충·방전 전류 제한 지도를 얻었다. 회생과 직접 연결되는 충전 한계라는 설명이 있다. 셀 온도0°C 아래와SOC55% 위에서 전류 제한이 시작되며 점진적으로 감소한다. 원문은 -15°C와SOC90%를 회생 차단 경계로 언급하지만, 문장만으로 AND/OR 규칙을 만들지 않는다. 해당 값은 ID.3 값이 아니다.

이번에는 원문 전체 텍스트를 확인했다. 웹 스크린샷은 실제 이미지 블록을 반환하지 않았고 원본 사이트 직접 다운로드는 연결 거부로 실패해 Figure4의 정밀 수치 독취를 완료하지 못했다. 공개된 원시 수치 표·CSV도 확보하지 못했다. 펄스 길이·BMS 버전은 해당 설명에서 확인되지 않았다. 기존 COLD_REGEN_EVIDENCE.md의 절 번호를 §3.1에서 §3.2로 정정했다.

## 3. 셀 실험: 회생 펄스 길이/충전량을 무시할 수 없다는 근거

Grimsmann et al. (2017), *Determining the maximum charging currents of lithium-ion cells for small charge quantities*, J.Power Sources365,12–16. [출판사](https://www.sciencedirect.com/science/article/pii/S0378775317310686), [DOI](https://doi.org/10.1016/j.jpowsour.2017.08.044).

20Ah NMC/graphite pouch 셀의 작은 회생 충전량을 고해상도 두께 변화로 조사한다. 석출 없는 최대 전류가 온도·SOC·통과 충전량에 의존한다. 이번 검색에서는 공개 저자 원고/원시 지도 전체를 확보하지 못했고, 출판사 초록·방법·결론의 접근 범위만 확인했다. 따라서78Ah ID.3 셀의 정량 허용표로 사용하지 않는다.

## 판단

실측 기반 온도×SOC 회생 전류 지도 자체는 공개돼 있다. BMW Figure5는 구체적인 긍정 사례다. 다만 다른 차종 지도와 식의 오류를 ID.3의 공식 수치로 숨겨 이전하면 안 된다. ID.3 제한 신호를 얻을 수 있다면 배터리 온도, 내부SOC, 전압, 동적 충전 한계, 실제 전류, 제동 지속시간, 펌웨어를 함께 기록해 해당 차량의 지도를 만드는 쪽이 우선이다.
