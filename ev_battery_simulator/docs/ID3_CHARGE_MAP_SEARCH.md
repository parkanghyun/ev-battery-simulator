# ID.3 temperature × SOC charge-current search

2026-10-29 후속 변경: 아래 내용은 조사 당시의 기록입니다. 이후 사용자 요청으로 ID.3 주행 회생에 임시 온도·SOC 근사 지도를 적용했습니다. [현재 정책과 검증](PROGRESSIVE_REGEN_POLICY.md)을 참고하세요. 외부 충전 정책은 유지합니다.

Research date: 2026-10-29. Scope: the project's 2020 ID.3 Pro Performance 58 kWh reference, 108S2P with 78 Ah cells. This memo changes no simulator parameters.

## Finding

In the VW public guidance and public MEB decoding implementations checked in this search, I did not obtain a validated, complete numerical temperature × SOC table for this exact vehicle's regenerative-charge acceptance. This is a bounded search result, not a claim that the map is unavailable everywhere.

A useful positive result is that public MEB implementations expose **BMS-reported dynamic charge limits**, so an empirical map could be collected without inferring the limit from actual current alone. Neither implementation supplies the corresponding full static table or establishes its pulse-duration meaning for our exact 2020 battery/software.

## 1. VW manufacturer evidence: real ID.3 anchors, external DC charging

[VW Ireland winter charging guide](https://www.volkswagen.ie/en/electric-cars/software-and-technology/battery-technology/charging-an-electric-car-in-winter.html), sections “The impact of battery temperature” and “The impact of the charging level,” web lines 23–29:

| Battery condition stated by VW | Charging information |
|---|---|
| ID.3 Pro, 58 kWh net, battery 20 °C, SOC 10% | Can reach 100 kW |
| Same model, battery 0 °C, SOC 10% | Initially significantly lower charging power; it rises while the battery warms; no numerical value supplied |
| Optimal temperature, SOC 5% | 100 kW |
| Optimal temperature, SOC 50% | 70 kW |

This supports temperature/SOC-dependent limitation. It is **external charging power**, not a regenerative pulse-current table. Pack voltage at each point is missing, so conversion to a specific amperage would add an assumption. No universal 0 °C complete-disable rule follows from these examples.

## 2. Public ID.3 UDS decoding artifact: the actual limit can be requested

[raimuucka MEB UDS PID list](https://github.com/raimuucka/OBD2-Volkswagen-MEB-EV-CAN-parameters/blob/main/VW%20MEB%20UDS%20PIDs%20list.csv), entries “Dynamic limit for charging,” “SOC (BMS),” and “Dynamic limit for discharge,” web lines 807–812.

- Charging-limit request uses diagnostic identifier **0x1E1B**, on request address **0x17FC007B**.
- Listed conversion: unsigned two-byte value / 5, in **A**.
- The example 0x04C7 corresponds to **244.6 A**, with a note of 400 V. Its temperature, SOC, pack variant, firmware and duration are unspecified; it cannot populate a map cell.
- BMS SOC uses DID 0x028C, distinct from dashboard SOC.

This is a community reverse-engineering record, not VW-approved calibration data. Its discharge entry appears to repeat the charging response DID; this warns against treating every row as independently validated.

## 3. Independent MEB receive implementation: BMS limits separate from measured current

[Battery-Emulator MEB receiver source](https://raw.githubusercontent.com/dalathegreat/Battery-Emulator/main/Software/src/battery/MEB-BATTERY.cpp), handle_incoming_can_frame, BMS_21 case, raw lines 349–357:

- Receives the BMS limit message at a documented 100 ms cadence.
- Decodes both maximum charging current (0.2 A/raw count) and maximum charging power (100 W/raw count).
- Adjacent BMS_22 code decodes BMS SOC; BMS_25 includes battery temperature; BMS_31 includes a charge peak-temperature performance index.

These are **received BMS values**, not an invented emulator charge map. The code is supporting implementation evidence, not proof of exact 2020 ID.3 application or a particular allowed pulse length. A 100 ms message period is not the permitted charging duration.

## 4. Existing TUM material checked locally

[Original reference catalogue](https://mediatum.ub.tum.de/1656314); associated [2022 paper DOI](https://doi.org/10.1016/j.etran.2022.100167).

Local Highway_15deg.csv headers include actual hv_battery_current and hv_soc, but no header named dynamic/maximum current limit. Fast_charging_0-100_VW_warm.csv includes actual hv_battery_current and charger_target_current. The target signal's name alone does not establish a regenerative BMS acceptance limit.

The local ID1 signal_inventory.json has the already-audited 15 signals. It does not by itself supply this map.

The article was located at the author's institutional [full-text mirror](https://www.hub-edrive.de/fileadmin/media/Publikation/Quantifying_the_state_of_the_art_of_electric_powertrains_in_battery_electric_vehicles__Range__efficiency__and_lifetime_from_component_to_system_level_of_the_Volkswagen_ID.3.pdf), but full-PDF fetch timed out and the catalogue returned HTTP 429 during this search. Do not describe that paper as exhaustively reviewed here.

## Practical next step

For an ID.3-specific map, prioritize synchronized logs of **BMS allowed charge current/power**, measured pack current/voltage, BMS SOC plus dashboard SOC, battery min/max/mean temperatures, cell-voltage extremes, BMS mode, vehicle/battery variant and software version.

Analyze separate driving/regen and external-charge modes; keep transient history and duration. Actual current below a limit does not prove that larger current was prohibited. In 2P, pack current is not per-cell current; divide only under a stated equal-current-sharing assumption. Retain sparse/uncovered regions as unknown rather than filling them with undocumented values.

Search coverage included ID.3/MEB charge-limit map queries in English/German, Volkswagen public winter guidance, public UDS and CAN decoding source, and the TUM reference catalogue/header material. No production cold-regeneration rule was changed.

