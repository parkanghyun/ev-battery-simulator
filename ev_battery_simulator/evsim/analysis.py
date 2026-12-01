"""Observation summaries and input screening from public CSVs only.

This module does not load plant checkpoints, aging truth, future labels or model
weights. A readable V/I/T record is not proof that a laboratory-trained model
accepts it. In particular, screening never fabricates the paper's 15 features.
"""
import csv
import json
import math
from pathlib import Path
from statistics import median

PUBLIC_INPUTS = frozenset({
    "obd_timeseries.csv", "cell_vit.csv", "soh_estimation.csv",
    "cycle_summary.csv", "model_contract.json",
})
DEFAULT_THRESHOLDS = {
    "high_soc_pct": 80.0,
    "high_temperature_c": 35.0,
    "low_temperature_c": 0.0,
    "soh_stale_after_s": 30.0 * 86400,
    "minimum_discharge_current_a": 0.1,
    "screening_minimum_points": 5,
    "screening_minimum_voltage_span_v": 0.05,
}
READINESS_FIELDS = (
    "feature_group", "feature_count", "status", "reason",
    "target_basis", "target_cell_id", "paper_ready",
)


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _boolean(value):
    return str(value).strip().lower() in ("true", "1")


def _public_path(team, name):
    if name not in PUBLIC_INPUTS:
        raise ValueError("Analysis input is not public")
    team = Path(team).resolve()
    path = team / name
    if path.is_symlink() or not path.resolve().is_relative_to(team):
        raise ValueError("Analysis refuses linked input files")
    return path


def _rows(team, name):
    path = _public_path(team, name)
    if not path.is_file():
        return [], iter(())
    handle = path.open(encoding="utf-8-sig", newline="")
    try:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
    except BaseException:
        handle.close()
        raise

    def stream():
        try:
            yield from reader
        finally:
            handle.close()
    return fields, stream()


def _read_json(team, name):
    path = _public_path(team, name)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _above_fraction(first, last, threshold):
    """Piecewise-linear exposure fraction; current integration is separate."""
    if first is None or last is None:
        return 0.0
    if first >= threshold and last >= threshold:
        return 1.0
    if first < threshold and last < threshold:
        return 0.0
    crossing = (threshold - first) / (last - first)
    return 1.0 - crossing if last > first else crossing


def _below_fraction(first, last, threshold):
    if first is None or last is None:
        return 0.0
    return 1.0 - _above_fraction(first, last, threshold)


def _issue(issues, code, message, level="warning"):
    if not any(item["code"] == code for item in issues):
        issues.append(dict(code=code, level=level, message=message))


def _interval(row, previous_time, has_intervals, counters):
    time = _number(row.get("timestamp_s"))
    if time is None or time < 0:
        counters["invalid_timestamps"] += 1
        return time, 0.0, False
    difference = 0.0 if previous_time is None else time - previous_time
    if difference < -1e-6:
        counters["backward_timestamps"] += 1
        return time, 0.0, False
    if has_intervals:
        dt = _number(row.get("interval_s"))
        if dt is None or dt < 0:
            counters["invalid_intervals"] += 1
            return time, 0.0, False
        if (previous_time is None and dt > 1e-6) or (
                previous_time is not None and abs(dt - difference) > max(1e-6, abs(difference)*1e-7)):
            counters["interval_time_mismatches"] += 1
            return time, 0.0, False
    else:
        dt = max(0.0, difference)
    if previous_time is not None and abs(difference) <= 1e-6:
        counters["equal_time_rows"] += 1
        # Zero-length boundary states are retained, not deduplicated.
        if dt > 1e-6:
            counters["invalid_intervals"] += 1
            return time, 0.0, False
    return time, dt, True


def _new_time_counters():
    return dict(invalid_timestamps=0, backward_timestamps=0, invalid_intervals=0,
                interval_time_mismatches=0, equal_time_rows=0)


def _finite_range(values):
    values = [value for value in values if value is not None]
    return (min(values), max(values)) if values else (None, None)


def _observation_key(row, has_intervals):
    return (_number(row.get("timestamp_s")), row.get("cycle_id"), row.get("cycle_stage"),
            _number(row.get("interval_s")) if has_intervals else None)


def _counter_delta(first, last, field, issues):
    if any(item["code"] == "counter_reset_" + field for item in issues):
        return None
    start, end = _number(first.get(field)), _number(last.get(field))
    if start is None or end is None:
        return None
    if end < start - 1e-8:
        _issue(issues, "counter_reset_" + field,
               field + " 값이 감소해 이번 실행의 증가량을 계산하지 않았습니다.")
        return None
    return max(0.0, end-start)


def _pack_summary(team, thresholds, issues):
    fields, source = _rows(team, "obd_timeseries.csv")
    required = {"timestamp_s", "pack_voltage_v", "pack_current_a", "soc_bms_pct",
                "battery_temp_min_c", "battery_temp_max_c"}
    missing = sorted(required-set(fields))
    if missing:
        _issue(issues, "missing_observation_columns",
               "운행 CSV 필수 항목이 없습니다: " + ", ".join(missing), "error")
    counters = _new_time_counters()
    counters.update(rows=0, invalid_vit_rows=0, invalid_state_rows=0,
                    suspected_gap_intervals=0, counter_resets=0)
    bad_columns = {}
    first = last = previous = None
    previous_time = None
    intervals = []
    observation_keys = []
    soc_values, minimum_t, maximum_t = [], [], []
    elapsed = charge = discharge = regeneration = 0.0
    high_soc = high_temperature = cold_temperature = 0.0
    positive_energy = negative_energy = 0.0
    numeric_fields = (
        "pack_voltage_v", "pack_current_a", "soc_bms_pct",
        "battery_temp_min_c", "battery_temp_max_c", "odometer_km",
        "cumulative_charge_ah", "cumulative_discharge_ah",
        "cumulative_charge_kwh", "cumulative_discharge_kwh",
    )
    for raw in source:
        counters["rows"] += 1
        observation_keys.append(_observation_key(raw, "interval_s" in fields))
        if first is None:
            first = raw
        last = raw
        row = {key: _number(raw.get(key)) for key in numeric_fields}
        for key in numeric_fields:
            if key in fields and row[key] is None:
                bad_columns[key] = bad_columns.get(key, 0) + 1
        time, dt, valid_time = _interval(raw, previous_time, "interval_s" in fields, counters)
        valid_vit = row["pack_voltage_v"] is not None and row["pack_current_a"] is not None
        valid_vit = valid_vit and row["pack_voltage_v"] > 0
        if not valid_vit:
            counters["invalid_vit_rows"] += 1
        soc = row["soc_bms_pct"]
        if soc is not None and not 0 <= soc <= 100:
            counters["invalid_state_rows"] += 1
            soc = row["soc_bms_pct"] = None
        tmin, tmax = row["battery_temp_min_c"], row["battery_temp_max_c"]
        if tmin is not None and tmax is not None and tmin > tmax:
            counters["invalid_state_rows"] += 1
        if previous:
            for field in ("odometer_km","cumulative_charge_ah","cumulative_discharge_ah",
                          "cumulative_charge_kwh","cumulative_discharge_kwh"):
                if row[field] is not None and previous[field] is not None and row[field] < previous[field]-1e-8:
                    counters["counter_resets"] += 1
                    _issue(issues, "counter_reset_"+field,
                           field+" 값이 구간 중 감소했습니다. 해당 증가량은 요약하지 않습니다.")
        soc_values.append(soc); minimum_t.append(tmin); maximum_t.append(tmax)
        if valid_time and dt > 0:
            intervals.append(dt)
            elapsed += dt
            if valid_vit:
                current = row["pack_current_a"]
                charge += max(-current, 0.0)*dt/3600
                discharge += max(current, 0.0)*dt/3600
                if raw.get("mode") == "drive":
                    regeneration += max(-current, 0.0)*dt/3600
                # Only a labelled fallback diagnostic; exported counter deltas
                # below remain the energy summary because they use mean voltage.
                energy = row["pack_voltage_v"]*current*dt/3.6e6
                positive_energy += max(energy, 0.0)
                negative_energy += max(-energy, 0.0)
            if previous:
                high_soc += dt*_above_fraction(previous["soc_bms_pct"], soc, thresholds["high_soc_pct"])
                high_temperature += dt*_above_fraction(previous["battery_temp_max_c"], tmax, thresholds["high_temperature_c"])
                cold_temperature += dt*_below_fraction(previous["battery_temp_min_c"], tmin, thresholds["low_temperature_c"])
        previous = row
        previous_time = time
    if not counters["rows"]:
        _issue(issues, "empty_observations", "운행 CSV에 관측 행이 없습니다.", "error")
    if bad_columns:
        _issue(issues, "non_finite_values", "운행 CSV에 결측 또는 유한하지 않은 숫자가 있습니다.",
               "error" if any(key in bad_columns for key in ("pack_voltage_v", "pack_current_a")) else "warning")
    if counters["invalid_vit_rows"]:
        _issue(issues, "invalid_voltage_current", "전압·전류가 없는 구간은 적분에서 제외했습니다.", "error")
    if any(counters[key] for key in ("invalid_timestamps", "backward_timestamps", "invalid_intervals", "interval_time_mismatches")):
        _issue(issues, "invalid_time_axis", "시각 또는 interval_s가 맞지 않아 일부 구간을 적분하지 않았습니다.", "error")
    if counters["invalid_state_rows"]:
        _issue(issues, "invalid_observed_state", "SOC 범위 또는 최고·최저 온도 순서가 맞지 않습니다.", "error")
    typical = median(intervals) if intervals else None
    if typical:
        counters["suspected_gap_intervals"] = sum(dt > max(30.0, 5*typical)+1e-6 for dt in intervals)
        if counters["suspected_gap_intervals"]:
            _issue(issues, "suspected_collection_gaps",
                   "평소보다 긴 관측 간격이 있습니다. 실제 수집 공백인지 확인하세요.")
    first, last = first or {}, last or {}
    distance = _counter_delta(first, last, "odometer_km", issues)
    energy_charge = _counter_delta(first, last, "cumulative_charge_kwh", issues)
    energy_discharge = _counter_delta(first, last, "cumulative_discharge_kwh", issues)
    reported_charge = _counter_delta(first, last, "cumulative_charge_ah", issues)
    reported_discharge = _counter_delta(first, last, "cumulative_discharge_ah", issues)
    for label, actual, reported in (("charge", charge, reported_charge), ("discharge", discharge, reported_discharge)):
        if reported is not None and abs(actual-reported) > max(1e-6, abs(reported)*1e-5):
            _issue(issues, label+"_integral_counter_mismatch",
                   "전류 적분과 누적 Ah 증가량이 다릅니다. 구간·부호·자료 누락을 확인하세요.")
    soc_min, soc_max = _finite_range(soc_values)
    start = _number(first.get("timestamp_s")); finish = _number(last.get("timestamp_s"))
    summary = dict(
        duration_s=elapsed, start_timestamp_s=start, end_timestamp_s=finish,
        distance_km=distance, charge_ah=charge, discharge_ah=discharge,
        regenerative_charge_ah=regeneration,
        charge_kwh=energy_charge, discharge_kwh=energy_discharge,
        soc_min_pct=soc_min, soc_max_pct=soc_max,
        initial_soc_pct=_number(first.get("soc_bms_pct")),
        final_soc_pct=_number(last.get("soc_bms_pct")),
        battery_temp_min_c=_finite_range(minimum_t)[0],
        battery_temp_max_c=_finite_range(maximum_t)[1],
        high_soc_time_s=high_soc, high_temperature_time_s=high_temperature,
        low_temperature_time_s=cold_temperature,
        current_integration="held right-endpoint current * interval_s; zero-time boundaries retained",
        current_sign="positive discharge; negative charge or regeneration",
        interval_basis="interval_s" if "interval_s" in fields else "successive timestamp differences",
        exposure_integration="linear interpolation of observed SOC / cell-temperature extrema between samples",
        energy_basis="difference of public cumulative terminal-energy counters; unavailable counters stay null",
        energy_endpoint_diagnostic_kwh=dict(charge=negative_energy, discharge=positive_energy),
        typical_interval_s=typical,
    )
    counters["non_finite_by_column"] = bad_columns
    return summary, counters, fields, last, observation_keys


def _cell_screening(team, target_cell_id, thresholds, issues, observation_keys):
    fields, source = _rows(team, "cell_vit.csv")
    physical = "cell_id" in fields
    selected = []
    for row in source:
        key = _number(row.get("cell_id" if physical else "module_id"))
        if key == target_cell_id:
            selected.append(row)
    if not selected:
        _issue(issues, "missing_selected_cell",
               "선택 셀 V/I/T가 없어 셀 기준 특징 가능성을 확인할 수 없습니다.")
    counters = _new_time_counters()
    previous_time = None
    segments = []
    current_segment = []
    prior_context = None
    good_temperature = True
    positive_ah = 0.0
    invalid_cell_values = 0
    for raw in selected:
        time, dt, valid_time = _interval(raw, previous_time, "interval_s" in fields, counters)
        voltage, current, temperature = (_number(raw.get(key)) for key in ("voltage_v", "current_a", "temperature_c"))
        good_temperature = good_temperature and temperature is not None
        values_valid = voltage is not None and voltage > 0 and current is not None
        invalid_cell_values += not values_valid
        context = (raw.get("cycle_id"), raw.get("cycle_stage"))
        if current_segment and (context != prior_context or not valid_time or not values_valid or
                                current <= thresholds["minimum_discharge_current_a"]):
            segments.append(current_segment); current_segment = []
        if valid_time and values_valid and current > thresholds["minimum_discharge_current_a"]:
            positive_ah += current*dt/3600
            current_segment.append(dict(time_s=time, voltage_v=voltage, current_a=current,
                                        temperature_c=temperature, interval_s=dt))
        previous_time = time; prior_context = context
    if current_segment:
        segments.append(current_segment)
    bad_time = any(counters[key] for key in (
        "invalid_timestamps", "backward_timestamps", "invalid_intervals", "interval_time_mismatches"))
    coverage_matches = ([_observation_key(row, "interval_s" in fields) for row in selected]
                        == observation_keys)
    if selected and not coverage_matches:
        _issue(issues, "cell_observation_coverage",
               "선택 셀과 팩 CSV의 시각·사이클·구간 키가 다릅니다. 특징 추출 전 정렬을 확인하세요.")
    if invalid_cell_values or bad_time:
        _issue(issues, "invalid_cell_record",
               "선택 셀 V/I/T의 전압·전류 또는 시각을 확인해야 합니다.")
    best = max(segments, key=lambda group: (
        max(p["voltage_v"] for p in group)-min(p["voltage_v"] for p in group), len(group)), default=[])
    span = max(p["voltage_v"] for p in best)-min(p["voltage_v"] for p in best) if best else 0.0
    monotone = bool(best) and all(
        b["voltage_v"] < a["voltage_v"]-1e-9 for a,b in zip(best,best[1:]))
    eligible_curve = bool(best) and len(best) >= thresholds["screening_minimum_points"] and span >= thresholds["screening_minimum_voltage_span_v"]
    complete_vit = bool(selected) and not invalid_cell_values and not bad_time and coverage_matches
    target = dict(cell_id=target_cell_id, basis="physical_cell" if physical else "module_representative",
                  rows=len(selected), current_source=selected[0].get("current_source") if selected else None,
                  temperature_basis="selected cell temperature" if physical else "module representative temperature")
    segments_summary = dict(
        continuous_discharge_segments=len(segments), observed_discharge_ah=positive_ah,
        best_segment_points=len(best), best_segment_voltage_span_v=span,
        best_segment_strictly_decreasing=monotone,
        best_segment_duration_s=(best[-1]["time_s"]-best[0]["time_s"]) if best else 0.0,
        screening_heuristics_not_model_spec=True,
    )
    groups = []
    def group(name, count, status, reason):
        groups.append(dict(name=name, count=count, status=status, reason=reason))
    group("T", 4, "ready_for_summary" if complete_vit and good_temperature else "blocked",
          "선택 셀 온도의 관측 통계는 계산 가능합니다. 논문의 온도 측정 대상·표본 규칙은 별도 합의가 필요합니다."
          if complete_vit and good_temperature else "선택 셀의 정렬된 온도 기록이 부족합니다.")
    group("Qd", 2, "ready_for_summary" if complete_vit and positive_ah > 0 else "blocked",
          "선택 셀의 연속 방전 구간별 Ah 적분은 가능합니다. 논문과 같은 방전 범위·주기 정의는 확인되지 않았습니다."
          if complete_vit and positive_ah > 0 else "유효한 선택 셀 방전 구간이 없습니다.")
    curve_status = "conditional" if complete_vit and eligible_curve else "blocked"
    curve_reason = ("방전곡선 후보가 있지만 공통 전압 창·보간 격자·원본 기준을 먼저 정해야 합니다."
                    if curve_status == "conditional" else
                    "충분한 연속 방전곡선 후보가 없습니다. 짧은 주행·회생 조각을 임의로 이어 붙이지 않습니다.")
    group("Qdlin", 3, curve_status, curve_reason)
    group("Tdlin", 4, curve_status if good_temperature else "blocked",
          curve_reason if good_temperature else "선택 셀 온도가 없어 전압 기준 온도 보간을 만들 수 없습니다.")
    derivative = "conditional" if curve_status == "conditional" and monotone else "blocked"
    group("dQ/dV", 2, derivative,
          "단조 방전곡선 후보가 있습니다. 미분 전 해상도·잡음·평활화·전압 격자를 합의해야 합니다."
          if derivative == "conditional" else
          "단조성과 전압 범위가 확보되지 않아 dQ/dV를 생성하지 않습니다. 부하 변화의 전압 회복을 노화로 해석하면 안 됩니다.")
    return dict(
        overall="needs_model_spec" if complete_vit else "blocked",
        paper_ready=False, feature_count=15, target=target, groups=groups,
        discharge_screening=segments_summary,
        required_model_spec=[
            "target cell/pack, chemistry and temperature measurement basis",
            "continuous discharge selection and common voltage window",
            "interpolation grid, derivative smoothing and feature order",
            "cycle versus EFC and observation cutoff",
            "training scaler, label definition and independent applicability validation",
        ],
        note="ready_for_summary means observable statistics/integration only; no 15-feature tensor or RUL prediction is generated",
    )


def _soh_status(team, cutoff, thresholds):
    _, source = _rows(team, "soh_estimation.csv")
    last = None
    for row in source:
        last = row
    if not last:
        return dict(status="unavailable", label="SOH 관측 정보 없음", value_pct=None,
                    estimate_valid=False, last_update_s=None, age_since_update_s=None,
                    reason="초기 SOH 숫자만으로 건강 상태를 확인할 수 없습니다.")
    update = _number(last.get("soh_last_update_s"))
    value = _number(last.get("soh_bms_pct"))
    updates = _number(last.get("soh_capacity_updates"))
    qualified = (_boolean(last.get("soh_estimate_valid")) and value is not None
                 and 0 <= value <= 100 and update is not None
                 and updates is not None and updates > 0)
    age = cutoff-update if cutoff is not None and update is not None else None
    if age is not None and age < -1e-6:
        qualified = False
    status = "valid" if qualified else "waiting"
    if qualified and age is not None and age > thresholds["soh_stale_after_s"]:
        status = "stale"
    return dict(status=status,
                label={"valid":"관측 기반 SOH 추정", "waiting":"SOH 추정 대기", "stale":"이전 SOH 추정 · 갱신 필요"}[status],
                value_pct=value if qualified else None,
                estimate_valid=qualified, last_update_s=update,
                age_since_update_s=max(0.0, age) if age is not None else None,
                observer_status=last.get("soh_estimation_status", "unavailable"),
                capacity_updates=updates,
                reason=("휴지 OCV와 전류 적분에서 갱신된 추정치입니다. 실차 정확도나 현재 최신성을 보증하지 않습니다."
                        if qualified else "충분한 휴지·SOC 변화 등 관측 조건이 부족합니다. 초기값 100%를 건강 확인으로 표시하지 않습니다."))


def _guidance(summary, soh, quality, thresholds):
    result = []
    if quality["status"] != "ok":
        result.append(dict(code="review_data_quality", level="warning", title="입력 데이터 확인",
                           evidence="관측 품질 검사에서 확인할 항목이 발견됐습니다.",
                           action="누락·시각·구간 정보를 확인한 뒤 예측 입력을 만드세요."))
    if summary["high_soc_time_s"] > 0:
        result.append(dict(code="high_soc_exposure", level="info", title="높은 SOC 체류 기록",
                           evidence=f'SOC {thresholds["high_soc_pct"]:g}% 이상으로 약 {summary["high_soc_time_s"]/60:.1f}분 관측됐습니다.',
                           action="다음 운행에 필요한 충전량과 출발 시각을 함께 확인하세요. 이 시간은 수명 감소량이 아닙니다."))
    if summary["high_temperature_time_s"] > 0:
        result.append(dict(code="warm_exposure", level="info", title="높은 배터리 온도 기록",
                           evidence=f'계산 셀 최고 온도 {thresholds["high_temperature_c"]:g}°C 이상으로 약 {summary["high_temperature_time_s"]/60:.1f}분 관측됐습니다.',
                           action="지속 시간과 사용 조건을 확인하세요. 집계 기준은 OEM 고장·안전 임계값이 아닙니다."))
    if summary["low_temperature_time_s"] > 0:
        result.append(dict(code="cold_exposure", level="info", title="낮은 배터리 온도 기록",
                           evidence=f'계산 셀 최저 온도 {thresholds["low_temperature_c"]:g}°C 미만 구간이 있습니다.',
                           action="충전·회생 제한의 적용 범위를 확인하세요. 현재 모델은 도금 발생 여부를 판정하지 않습니다."))
    if soh["status"] != "valid":
        result.append(dict(code="soh_evidence_needed", level="info", title=soh["label"],
                           evidence=soh["reason"],
                           action="추정 상태와 마지막 갱신 시점을 함께 보세요. SOH 숫자로 차량 건강 순위를 확정하지 마세요."))
    if not result:
        result.append(dict(code="observed_scope", level="info", title="관측 이력 요약 준비",
                           evidence="현재 관측에서 시간·전류·단위의 기본 검사를 통과했습니다.",
                           action="학습 입력으로 사용하기 전에 대상 셀과 특징 명세를 합의하세요."))
    return result


def _analyze_public_csv(team, *, target_cell_id=1, thresholds=None):
    """Screen one public run; malformed observations return an explicit report."""
    settings = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        if set(thresholds)-set(settings):
            raise ValueError("Unknown analysis threshold")
        settings.update(thresholds)
    if any(_number(value) is None for value in settings.values()):
        raise ValueError("Analysis thresholds must be finite numbers")
    if type(target_cell_id) is not int or target_cell_id < 1:
        raise ValueError("target_cell_id must be positive")
    issues = []
    summary, counters, fields, last, observation_keys = _pack_summary(team, settings, issues)
    features = _cell_screening(team, target_cell_id, settings, issues, observation_keys)
    soh = _soh_status(team, summary["end_timestamp_s"], settings)
    try:
        contract = _read_json(team, "model_contract.json")
    except (ValueError, OSError):
        contract = {}
        _issue(issues, "unreadable_model_contract", "모델 연결 명세를 읽지 못했습니다.")
    _, cycles = _rows(team, "cycle_summary.csv")
    completed_cycles = sum(row.get("status") == "completed" for row in cycles)
    quality = dict(
        status="invalid" if any(item["level"] == "error" for item in issues) else "warning" if issues else "ok",
        usable_for_observation_summary=not any(item["level"] == "error" for item in issues),
        issues=issues, counters=counters,
    )
    return dict(
        kind="observation_analysis", schema_version=1,
        role="public_observation_summary_and_model_input_screening",
        quality=quality, summary=summary, soh=soh, feature_readiness=features,
        guidance=_guidance(summary, soh, quality, settings),
        thresholds=dict(values=settings,
            classification="declared engineering screening/counting defaults, not validated OEM safety limits or paper preprocessing rules"),
        identity={key:last.get(key) for key in ("vehicle_id", "battery_id", "origin_pack_id") if last.get(key)},
        protocol=dict(completed_protocol_cycles=completed_cycles,
                      note="Protocol completion count is not EFC and is not equivalent to Stanford laboratory cycles."),
        model_scope=dict(chemistry=contract.get("chemistry"),
                         rul_prediction_available=False, rul_label_available=False,
                         internal_plating_or_electrolyte_analysis=False),
        source_files=[name for name in sorted(PUBLIC_INPUTS) if _public_path(team,name).is_file()],
        limitations=[
            "All values describe a simulated observation record, not independent real-vehicle validation.",
            "Observation exposure is not a damage percentage, fault diagnosis, life loss or optimal charging recommendation.",
            "No future EOL labels, plant truth, hidden aging parameters or checkpoints are read.",
            "The 15 feature types are screened for input availability; numerical paper features and model weights are not supplied.",
            "Pack summaries and selected-cell feature screening use different electrical/temperature bases and must not be mixed.",
            "Declared gap and freshness thresholds are screening assumptions; current telemetry age is measured on this battery's simulation clock.",
        ],
    )


def analyze_public_csv(team, *, target_cell_id=1, thresholds=None):
    """Unusable public files produce an explicit diagnostic, not lost physics."""
    if type(target_cell_id) is not int or target_cell_id < 1:
        raise ValueError("target_cell_id must be positive")
    settings = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        if set(thresholds)-set(settings):
            raise ValueError("Unknown analysis threshold")
        settings.update(thresholds)
    if any(_number(value) is None for value in settings.values()):
        raise ValueError("Analysis thresholds must be finite numbers")
    try:
        return _analyze_public_csv(team, target_cell_id=target_cell_id, thresholds=settings)
    except (OSError, UnicodeError, csv.Error, ValueError):
        # No private path or file content is included in the diagnostic.
        message = "공개 CSV 또는 연결 명세를 읽지 못했습니다. 원본 계산 결과를 보존하고 입력 파일을 확인하세요."
        summary = dict.fromkeys((
            "duration_s","start_timestamp_s","end_timestamp_s","distance_km",
            "charge_ah","discharge_ah","charge_kwh","discharge_kwh",
            "soc_min_pct","soc_max_pct","battery_temp_min_c","battery_temp_max_c",
            "high_soc_time_s","high_temperature_time_s","low_temperature_time_s",
        ))
        return dict(
            kind="observation_analysis", schema_version=1,
            role="public_observation_summary_and_model_input_screening",
            quality=dict(status="invalid", usable_for_observation_summary=False,
                         issues=[dict(code="public_input_unreadable",level="error",message=message)],
                         counters=dict(rows=0)),
            summary=summary,
            soh=dict(status="unavailable", label="SOH 관측 정보 확인 필요", value_pct=None,
                     estimate_valid=False,last_update_s=None,reason=message),
            feature_readiness=dict(
                overall="blocked", paper_ready=False, feature_count=15,
                target=dict(cell_id=target_cell_id,basis="unconfirmed"),
                groups=[dict(name=name,count=count,status="blocked",reason=message)
                        for name,count in (("T",4),("Qd",2),("Qdlin",3),("Tdlin",4),("dQ/dV",2))]),
            guidance=[dict(code="review_public_input",level="warning",title="입력 데이터 확인",
                           evidence=message,action="파일 인코딩·항목·시각 정렬을 확인한 뒤 분석을 다시 실행하세요.")],
            thresholds=dict(values=settings,classification="engineering screening defaults"),
            identity={},protocol=dict(completed_protocol_cycles=None),
            model_scope=dict(rul_prediction_available=False,rul_label_available=False,
                             internal_plating_or_electrolyte_analysis=False),
            source_files=[],limitations=[message,"No private or future-label input is read."],
        )


def write_observation_analysis(team, *, target_cell_id=1):
    """Write two small public artifacts, leaving all source CSV values intact."""
    team = Path(team)
    report = analyze_public_csv(team, target_cell_id=target_cell_id)
    target = team / "observation_analysis.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    identity = {key:report["identity"][key] for key in ("vehicle_id","battery_id")
                if key in report["identity"]}
    with (team/"input_readiness.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(READINESS_FIELDS)+list(identity))
        writer.writeheader()
        for item in report["feature_readiness"]["groups"]:
            writer.writerow(dict(
                feature_group=item["name"], feature_count=item["count"],
                status=item["status"], reason=item["reason"],
                target_basis=report["feature_readiness"]["target"]["basis"],
                target_cell_id=target_cell_id, paper_ready=False, **identity,
            ))
    return report
