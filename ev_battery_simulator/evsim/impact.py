"""Short-term battery state and exposure measures; deliberately no invented SOH loss."""
import math
import numpy as np

METRICS=[
    ("drive_minutes","주행·구간 정차 시간","min","시간이 다르므로 함께 비교"),
    ("distance_km","실제 주행거리","km","가감속 거리 포함"),
    ("soc_used_pp","주행 SOC 소모","%p","일시적인 충전량 변화; SOH 감소 아님"),
    ("net_energy_kwh","주행 순 에너지 소비","kWh","방전 에너지에서 회생 에너지를 뺀 값"),
    ("peak_temperature_c","최고 배터리 온도","°C","계산된 대표 상태 기준; 미해상도 셀 편차 제외"),
    ("temperature_rise_c","초기 대비 최대 온도 상승","°C","냉각·운행 시간의 영향 포함"),
    ("minimum_cell_voltage_v","최저 셀 그룹 전압","V","순간 전압 강하 포함; 영구 손상 판단값 아님"),
    ("peak_discharge_a","최대 방전 전류","A","팩 기준"),
    ("peak_regen_a","최대 회생 충전 전류 크기","A","팩 기준; 마찰제동 제외"),
    ("cell_rms_c_rate","셀 RMS C-rate","C","셀·시간 전체 RMS, 셀 용량 기준; 계산 출처는 메타데이터 참고"),
    ("cell_i2t_a2s","셀 평균 전류 제곱 시간 적분","A²s","셀별 I²t의 평균; 전류 부담 지표이며 손상·SOH 감소율 아님"),
    ("throughput_ah","주행 충·방전 전하 통과량","Ah","팩 기준 절대 전류 적분"),
    ("equivalent_full_cycles","등가 완전 사이클 사용량","EFC","통과 Ah/(2×정격 팩 Ah); 수명 소진율 아님"),
    ("regen_energy_kwh","회생으로 받은 에너지","kWh","실제로 팩으로 들어온 양"),
    ("friction_energy_kwh","마찰제동으로 소모한 에너지","kWh","배터리에 들어가지 않은 기계적 에너지"),
]


def _cell_exposure(result, events, seconds):
    """Drive-only exposure from interval-end samples, weighted by interval time.

    Physical-cell I2t is averaged over cells. C-rate RMS is calculated over
    cells and time, normalizing each current by that cell's model capacity.
    These are sampled integrals, not additional battery solver states.
    """
    samples = result.get("cell_samples", [])
    if samples:
        observations = result["observations"]
        parameters = result.get("cell_parameters", [])
        if len(samples) != len(observations) or not parameters:
            raise ValueError("Physical-cell exposure requires aligned samples and cell capacities")
        capacities = np.asarray([p["capacity_ah"] for p in parameters], dtype=float)
        if not np.all(np.isfinite(capacities) & (capacities > 0)):
            raise ValueError("Physical-cell capacities must be finite and positive")
        from .backend import is_m50t
        grouped=is_m50t(result["config"])
        if grouped and any("represented_physical_cells" not in p for p in parameters):
            raise ValueError("M50T exposure requires representative physical-cell multiplicities")
        weights=np.asarray([p.get("represented_physical_cells",1) for p in parameters],dtype=float)
        if not np.all(np.isfinite(weights) & (weights>0)):
            raise ValueError("Representative physical-cell multiplicities must be finite and positive")
        by_time = {row["timestamp_s"]: sample
                   for row, sample in zip(observations, samples)}
        i2t = np.zeros(len(capacities))
        c2t = np.zeros(len(capacities))
        for event in events:
            sample = by_time.get(event["timestamp_s"])
            if sample is None:
                raise ValueError("Driving interval has no matching physical-cell sample")
            values = np.asarray(sample, dtype=float)
            if values.shape != (len(capacities), 4):
                raise ValueError("Physical-cell V/I/T/SOC sample does not match cell capacities")
            currents = values[:, 1]
            dt = event["interval_s"]
            if not np.all(np.isfinite(currents)) or not math.isfinite(dt) or dt <= 0:
                raise ValueError("Cell currents and driving interval must be finite; interval must be positive")
            i2t += currents ** 2 * dt
            c2t += (currents / capacities) ** 2 * dt
        return (float(np.average(i2t,weights=weights)), math.sqrt(float(np.average(c2t,weights=weights)) / seconds),
                "weighted_representative_samples" if grouped else "physical_cell_samples",
                "Drive interval-end currents; physical-cell-multiplicity-weighted mean I2t and "
                "cell/time RMS C-rate normalized by each representative's fixed model capacity; "
                "unresolved within-representative current variation is excluded")
    if result["config"]["battery"].get("cell_variation_enabled", False):
        raise ValueError("Cell-resolved exposure cannot fall back to pack-current equal sharing")
    # Archived representative-cell presets have no individual branch states.
    nparallel = result["config"]["battery"]["parallel_cells"]
    i2t = sum((e["pack_current_a"] / nparallel) ** 2 * e["interval_s"]
              for e in events)
    return (i2t, math.sqrt(i2t / seconds) / result["nominal_cell_capacity_ah"],
            "pack_current_div_Np_equal_share",
            "Legacy representative-cell equal sharing; interval-end current, "
            "time weighting and nominal cell capacity")


def battery_impact(result):
    rows=[r for r in result["observations"] if r["mode"]=="drive"]
    events=result.get("drive_events",[])
    if not rows or not events:
        return {}
    first=result["observations"][0]
    last=rows[-1]
    seconds=sum(e["interval_s"] for e in events)
    i2t,rms_c_rate,exposure_source,exposure_method=_cell_exposure(result,events,seconds)
    ah=sum(abs(e["pack_current_a"])*e["interval_s"]/3600 for e in events)
    temp=max(r["battery_temp_max_c"] for r in rows)
    return dict(drive_minutes=seconds/60,distance_km=last["odometer_km"]-first["odometer_km"],
        soc_used_pp=first["soc_bms_pct"]-last["soc_bms_pct"],
        net_energy_kwh=(last["cumulative_discharge_kwh"]-first["cumulative_discharge_kwh"]-
                        last["cumulative_charge_kwh"]+first["cumulative_charge_kwh"]),
        peak_temperature_c=temp,temperature_rise_c=temp-first["battery_temp_max_c"],
        minimum_cell_voltage_v=min(r["cell_voltage_min_v"] for r in rows),
        peak_discharge_a=max(0,max(e["pack_current_a"] for e in events)),
        peak_regen_a=max(0,-min(e["pack_current_a"] for e in events)),
        cell_rms_c_rate=rms_c_rate,
        cell_i2t_a2s=i2t,throughput_ah=ah,
        cell_exposure_source=exposure_source,cell_exposure_method=exposure_method,
        equivalent_full_cycles=ah/(2*result["nominal_pack_capacity_ah"]),
        regen_energy_kwh=last["cumulative_charge_kwh"]-first["cumulative_charge_kwh"],
        friction_energy_kwh=sum(e["friction_brake_power_kw"]*e["interval_s"]/3600 for e in events))
