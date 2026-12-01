"""Assess accepted archives from validate_100_cycles.py without running a plant.

Public input screening receives only public OBD, observed cell 1 and BMS CSVs.
Private aging parameters are read later into a separately labelled diagnostic;
they are never supplied to evsim.analysis or made into model input features.
The tool is safe to rerun after more segment.json completion markers appear.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evsim.analysis import DEFAULT_THRESHOLDS, write_observation_analysis

MILESTONES = (1, 25, 50, 75, 100)
# Numerical consistency tolerances, not vehicle safety or aging thresholds.
TOLERANCES = dict(time_s=1e-6, current_a=1e-6, voltage_v=1e-6,
                  counter_ah=1e-6, efc=1e-8, boundary_soc_pct=1e-6)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def boolean(value):
    return value is True or str(value).lower() in ("1", "true", "yes")


def experiment_index(segment):
    """Keep physical cycle ids intact; legacy studies use the same ordinal."""
    return int(segment.get("experiment_cycle_index", segment["cycle_id"]))


def csv_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def last_csv_row(path):
    last = None
    for row in csv_rows(path):
        last = row
    return last


def copy_public(source_dir, name, destination):
    """Copy/decompress one allowlisted public artifact, never a private path."""
    if name not in {"obd_timeseries.csv", "soh_estimation.csv", "model_contract.json"}:
        raise ValueError("Unexpected public input")
    plain, compressed = source_dir / name, source_dir / (name + ".gz")
    if plain.is_file():
        shutil.copyfile(plain, destination)
    elif compressed.is_file():
        with gzip.open(compressed, "rb") as source, open(destination, "wb") as target:
            shutil.copyfileobj(source, target)
    else:
        raise FileNotFoundError(plain)


def sample_analysis(output, folder, segment):
    """Use the unchanged analyzer on an explicitly selected-cell public subset."""
    cycle = segment["cycle_id"]
    source = folder / "team_data"
    team = output / "analysis_samples" / f"cycle_{cycle:06d}" / "team_data"
    team.mkdir(parents=True, exist_ok=True)
    copy_public(source, "obd_timeseries.csv", team / "obd_timeseries.csv")
    copy_public(source, "soh_estimation.csv", team / "soh_estimation.csv")
    copy_public(source, "model_contract.json", team / "model_contract.json")
    # This rename is just the analyzer's input contract: no other cell is implied.
    selected = source / "selected_cell_001.csv"
    if selected.is_file():
        shutil.copyfile(selected, team / "cell_vit.csv")
    else:
        with gzip.open(source / "selected_cell_001.csv.gz", "rb") as original:
            with open(team / "cell_vit.csv", "wb") as target:
                shutil.copyfileobj(original, target)
    flat = {key: value for key, value in segment.items()
            if not isinstance(value, (dict, list))}
    with (team / "cycle_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat))
        writer.writeheader()
        writer.writerow(flat)
    subset = dict(
        scope="public observed physical cell 1 only; not the full 216-cell table",
        source=str((source / "selected_cell_001.csv").relative_to(output)),
        full_cell_archive=str((source / "cell_vit.csv.gz").relative_to(output)),
        original_full_216_cell_archive_preserved=True,
        private_files_copied_or_read_by_analyzer=False,
        note="cell_vit.csv in this sample contains cell_id=1 only; pack OBD remains pack-level.")
    write_json(team.parent / "subset_scope.json", subset)
    analysis = write_observation_analysis(team, target_cell_id=1)
    return dict(cycle_id=cycle, experiment_cycle_index=experiment_index(segment),
                path=str(team.relative_to(output)), subset=subset,
                quality=analysis["quality"], summary=analysis["summary"],
                soh=analysis["soh"], feature_readiness=analysis["feature_readiness"],
                thresholds=analysis["thresholds"], model_scope=analysis["model_scope"])


def load_segments(output):
    records = []
    for path in sorted((output / "segments").glob("cycle_*/segment.json")):
        segment = read_json(path)
        cycle = int(segment["cycle_id"])
        if path.parent.name != f"cycle_{cycle:06d}":
            raise ValueError(f"Cycle id/folder mismatch: {path}")
        records.append((path.parent, segment))
    if len({s["cycle_id"] for _, s in records}) != len(records):
        raise ValueError("Duplicate cycle completion markers")
    return records


def public_assessment(records, manifest):
    """Only summaries calculated from archived public observations are read here."""
    errors = []
    series = []
    boundaries = []
    count_fields = ("numeric_nonfinite_count", "cell_nonfinite_count", "timestamp_backwards_count")
    max_fields = ("interval_mismatch_max_s", "kcl_max_abs_a", "pack_voltage_sum_max_abs_v",
                  "reported_group_voltage_max_abs_v", "charge_ah_counter_error",
                  "discharge_ah_counter_error")
    totals = {key: 0 for key in count_fields}
    maxima = {key: 0.0 for key in max_fields}
    origins = set()
    previous = None
    baseline_efc = (number(records[0][1].get("baseline_efc", 0.0)) if records else 0.0)
    previous_efc = baseline_efc
    previous_updates = (number(records[0][1].get("baseline_soh_capacity_updates", 0)) if records else 0) or 0
    if baseline_efc is None:
        errors.append(dict(code="invalid_baseline_efc"))
    fixed_ah = None
    for folder, s in records:
        q = s["public_quality"]
        contract = read_json(folder / "team_data/model_contract.json")
        capacity = number(contract.get("public_efc", {}).get("fixed_new_pack_ah"))
        if fixed_ah is None:
            fixed_ah = capacity
        elif capacity != fixed_ah:
            errors.append(dict(code="changed_efc_denominator", cycle_id=s["cycle_id"]))
        for key in count_fields:
            value = number(q.get(key))
            if value is None:
                errors.append(dict(code="missing_quality_metric", field=key, cycle_id=s["cycle_id"]))
            else:
                totals[key] += int(value)
        for key in max_fields:
            value = number(q.get(key))
            if value is None:
                errors.append(dict(code="missing_quality_metric", field=key, cycle_id=s["cycle_id"]))
            else:
                maxima[key] = max(maxima[key], abs(value))
        origins.update(q.get("origins", []))
        if q.get("physical_cells") != 216:
            errors.append(dict(code="unexpected_physical_cell_count", cycle_id=s["cycle_id"]))
        if contract.get("rul_label", {}).get("available") is not False:
            errors.append(dict(code="unexpected_rul_label", cycle_id=s["cycle_id"]))
        efc = number(s.get("total_efc"))
        efc_delta = efc - previous_efc if efc is not None and previous_efc is not None else None
        ah = number(s.get("discharge_ah"))
        efc_error = efc_delta - ah / fixed_ah if (
            efc_delta is not None and ah is not None and fixed_ah and fixed_ah > 0) else None
        if efc_error is None or abs(efc_error) > TOLERANCES["efc"]:
            errors.append(dict(code="efc_increment_mismatch", cycle_id=s["cycle_id"], error=efc_error))
        if previous is not None:
            time_gap = s["start_timestamp_s"] - previous["end_timestamp_s"]
            soc_gap = s["initial_soc_bms_pct"] - previous["final_soc_bms_pct"]
            entry = dict(from_cycle_id=previous["cycle_id"], to_cycle_id=s["cycle_id"],
                         time_gap_s=time_gap, bms_soc_gap_pct=soc_gap)
            boundaries.append(entry)
            if abs(time_gap) > TOLERANCES["time_s"] or abs(soc_gap) > TOLERANCES["boundary_soc_pct"]:
                errors.append(dict(code="public_boundary_discontinuity", **entry))
        soh = q.get("final_soh_estimation") or {}
        updates = number(soh.get("soh_capacity_updates"))
        if updates is not None and updates < previous_updates:
            errors.append(dict(code="soh_update_counter_reset", cycle_id=s["cycle_id"]))
        last_update = number(soh.get("soh_last_update_s"))
        freshness = s["end_timestamp_s"] - last_update if last_update is not None else None
        if freshness is not None and freshness < -TOLERANCES["time_s"]:
            errors.append(dict(code="future_soh_update", cycle_id=s["cycle_id"]))
        capacity_estimate = number(soh.get("capacity_estimate_ah"))
        series.append(dict(
            cycle_id=s["cycle_id"], experiment_cycle_index=experiment_index(s), status=s["status"],
            start_timestamp_s=s["start_timestamp_s"], end_timestamp_s=s["end_timestamp_s"],
            duration_s=s["duration_s"], drive_duration_s=s["drive_duration_s"],
            charge_duration_s=s["charge_duration_s"], rest_duration_s=s["rest_duration_s"],
            distance_km=s["distance_km"], discharge_ah=s["discharge_ah"], charge_ah=s["charge_ah"],
            total_efc=efc, efc_increment=efc_delta, efc_increment_error=efc_error,
            experiment_total_efc=(efc-baseline_efc if efc is not None and baseline_efc is not None else None),
            initial_soc_bms_pct=s["initial_soc_bms_pct"], final_soc_bms_pct=s["final_soc_bms_pct"],
            observation_rows=q["observation_rows"], full_cell_vit_rows=q["cell_vit_rows"],
            temperature_min_c=q["temperature_min_c"], temperature_max_c=q["temperature_max_c"],
            cell_voltage_min_v=q["voltage_min_v"], cell_voltage_max_v=q["voltage_max_v"],
            power_limited_rows=q["power_limited_rows"],
            soh_output_pct=number(soh.get("soh_bms_pct")),
            soh_capacity_estimate_ah=capacity_estimate,
            soh_raw_capacity_ratio_pct=(100 * capacity_estimate / fixed_ah
                if capacity_estimate is not None and fixed_ah else None),
            soh_valid=boolean(soh.get("soh_estimate_valid")),
            soh_observer_status=soh.get("soh_estimation_status", "unavailable"),
            soh_capacity_updates=updates,
            soh_new_updates_this_segment=(updates - previous_updates if updates is not None else None),
            soh_last_update_s=last_update, soh_age_since_update_s=freshness,
            soh_stale=(freshness > DEFAULT_THRESHOLDS["soh_stale_after_s"] if freshness is not None else None),
            wall_compute_s=s.get("wall_compute_s"),
            aging_extrapolation_flags=s.get("aging_extrapolation_flags", [])))
        previous, previous_efc = s, efc if efc is not None else previous_efc
        previous_updates = updates if updates is not None else previous_updates
    limits = dict(interval_mismatch_max_s=TOLERANCES["time_s"], kcl_max_abs_a=TOLERANCES["current_a"],
                  pack_voltage_sum_max_abs_v=TOLERANCES["voltage_v"],
                  reported_group_voltage_max_abs_v=TOLERANCES["voltage_v"],
                  charge_ah_counter_error=TOLERANCES["counter_ah"],
                  discharge_ah_counter_error=TOLERANCES["counter_ah"])
    for key, count in totals.items():
        if count:
            errors.append(dict(code=key, count=count))
    for key, maximum in maxima.items():
        if maximum > limits[key]:
            errors.append(dict(code="numerical_consistency_tolerance", field=key,
                               maximum=maximum, tolerance=limits[key]))
    if records and len(origins) != 1:
        errors.append(dict(code="origin_group_count", count=len(origins)))
    positive_ids = [s["cycle_id"] for _, s in records if experiment_index(s) > 0]
    expected_ids = list(range(min(positive_ids), max(positive_ids) + 1)) if positive_ids else []
    if positive_ids != expected_ids:
        errors.append(dict(code="missing_cycle_id", actual=positive_ids, expected=expected_ids))
    positive_ordinals = [experiment_index(s) for _, s in records if experiment_index(s) > 0]
    expected_ordinals = list(range(1, max(positive_ordinals, default=0) + 1))
    if positive_ordinals != expected_ordinals:
        errors.append(dict(code="missing_experiment_cycle_index", actual=positive_ordinals, expected=expected_ordinals))
    return dict(
        source="segment.json public_quality and public model_contract.json only; no private states",
        consistency_status="pass" if records and not errors else "fail" if errors else "no_data",
        numerical_tolerances=TOLERANCES, numerical_tolerance_scope="numerical checks, not OEM safety limits",
        accepted_segment_count=len(records), attempted_positive_cycles=len(positive_ids),
        completed_cycles=sum(experiment_index(s) > 0 and s["status"] == "completed" for _, s in records),
        last_archived_cycle_id=max((s["cycle_id"] for _, s in records), default=None),
        last_archived_experiment_cycle_index=max((experiment_index(s) for _, s in records), default=None),
        physical_cycle_ids=positive_ids, experiment_cycle_indices=positive_ordinals,
        baseline_efc=baseline_efc,
        experiment_total_efc=(previous_efc-baseline_efc
            if previous_efc is not None and baseline_efc is not None else None),
        baseline_timestamp_s=(records[0][1]["start_timestamp_s"] if records else None),
        baseline_scope="Lifetime counters and physical IDs are preserved; pre-study partial history is excluded from experiment completion count and segment sums.",
        manifest_completed_cycles=manifest.get("completed_cycles"),
        fixed_new_pack_capacity_ah=fixed_ah, origin_pack_ids=sorted(origins),
        one_independent_origin_only=len(origins) == 1,
        count_totals=totals, max_abs_consistency_errors=maxima,
        observation_rows=sum(s["public_quality"]["observation_rows"] for _, s in records),
        full_cell_vit_rows=sum(s["public_quality"]["cell_vit_rows"] for _, s in records),
        total_distance_km=sum(s["distance_km"] for _, s in records),
        total_discharge_ah=sum(s["discharge_ah"] for _, s in records),
        total_charge_ah=sum(s["charge_ah"] for _, s in records),
        total_simulation_s=sum(s["duration_s"] for _, s in records),
        boundaries=boundaries, series=series, issues=errors)


def internal_diagnostic(records):
    """Separate synthetic parameter diagnostic; never an RPT or training label."""
    series = []
    for folder, s in records:
        truth = read_json(folder / "private/aging_truth.json") or {}
        series.append(dict(cycle_id=s["cycle_id"], experiment_cycle_index=experiment_index(s),
            synthetic_capacity_parameter_retention_pct=number(truth.get("capacity_parameter_retention_pct")),
            synthetic_resistance_multiplier=number(truth.get("resistance_multiplier_mean")),
            source=truth.get("source"), rpt_validated=truth.get("rpt_validated") is True))
    return dict(role="private synthetic internal parameter diagnostic; excluded from public analyzer and model inputs",
        real_rpt_capacity_truth=False, real_vehicle_soh_truth=False, real_rul_label=False,
        note="Kokam75Ah NMC/graphite model transferred to E78; numerical trend is not ID.3 lifetime validation.",
        series=series)


def usage_verdicts(public, samples, internal, manifest, incomplete):
    """Conclusions depend on actual archived evidence, not the requested count."""
    completed_ids = [row["cycle_id"] for row in public["series"]
                     if row["experiment_cycle_index"] > 0 and row["status"] == "completed"]
    completed_ordinals = [row["experiment_cycle_index"] for row in public["series"]
                          if row["experiment_cycle_index"] > 0 and row["status"] == "completed"]
    hundred_archived = completed_ordinals == list(range(1, 101))
    invalid_samples = [sample["cycle_id"] for sample in samples
                       if sample["quality"]["status"] == "invalid"]
    warning_samples = [sample["cycle_id"] for sample in samples
                       if sample["quality"]["status"] == "warning"]
    numerically_usable = public["consistency_status"] == "pass"
    sampled = bool(samples)
    integration_usable = bool(numerically_usable and completed_ids and sampled and not invalid_samples)
    hundred_verified = bool(hundred_archived and manifest.get("status") == "completed"
        and manifest.get("target_cycles") == 100 and manifest.get("completed_cycles") == 100
        and not incomplete and numerically_usable and not invalid_samples
        and {sample["experiment_cycle_index"] for sample in samples} == set(MILESTONES))
    if not numerically_usable or invalid_samples:
        integration_status = "review_required"
        integration_reason = "수치 일관성 실패 또는 표본 관측 품질 오류가 있어 입력 연동에 사용하기 전에 확인해야 합니다."
    elif not completed_ids or not sampled:
        integration_status = "not_yet_assessed"
        integration_reason = "양수 완료 사이클과 공개 입력 표본 검사가 아직 없어 사이클 입력 연동의 사용 가능성을 판단하지 않습니다."
    else:
        integration_status = "usable_for_observation_integration"
        integration_reason = "완료된 기록의 수치 일관성이 통과했고 공개 입력 표본에 invalid가 없어 합성 관측 연동 시험에 사용할 수 있습니다."
    feature_groups = {str(sample["experiment_cycle_index"]): {
        group["name"]: group["status"] for group in sample["feature_readiness"]["groups"]}
        for sample in samples}
    feature_status = ("not_yet_assessed" if not samples else "blocked_by_invalid_observation"
                      if invalid_samples else "requires_model_preprocessing_spec")
    latest = public["series"][-1] if public["series"] else {}
    updates = latest.get("soh_capacity_updates")
    qualified = bool(latest.get("soh_valid") and updates is not None and updates > 0)
    soh_status = ("waiting_for_qualified_update" if not qualified else
                  "stale_estimate" if latest.get("soh_stale") else "qualified_synthetic_estimate")
    raw_ratio = latest.get("soh_raw_capacity_ratio_pct")
    clipping_visible = bool(raw_ratio is not None and raw_ratio > 100
                            and latest.get("soh_output_pct") == 100)
    private = internal["series"]
    complete_parameters = bool(private) and all(
        row["synthetic_capacity_parameter_retention_pct"] is not None
        and row["synthetic_resistance_multiplier"] is not None for row in private)
    q_nondecreasing_events = sum(
        second["synthetic_capacity_parameter_retention_pct"] > first["synthetic_capacity_parameter_retention_pct"] + 1e-8
        for first, second in zip(private, private[1:])) if complete_parameters else None
    r_decreasing_events = sum(
        second["synthetic_resistance_multiplier"] < first["synthetic_resistance_multiplier"] - 1e-8
        for first, second in zip(private, private[1:])) if complete_parameters else None
    return dict(
        hundred_cycles_archived=hundred_archived,
        completed_physical_cycle_ids=completed_ids, completed_experiment_cycle_indices=completed_ordinals,
        hundred_cycle_claim_verified=hundred_verified,
        observation_integration=dict(status=integration_status, usable=integration_usable,
            reason=integration_reason, numerical_consistency_pass=numerically_usable,
            sample_cycles=[sample["cycle_id"] for sample in samples],
            sample_experiment_cycle_indices=[sample["experiment_cycle_index"] for sample in samples],
            invalid_sample_cycles=invalid_samples, warning_sample_cycles=warning_samples,
            scope="accepted synthetic observations only; not model accuracy or real-vehicle validation"),
        cnn_feature_input=dict(status=feature_status, actual_sample_group_statuses=feature_groups,
            paper_ready=False, fifteen_feature_tensor_generated=False,
            reason="실제 표본의 준비 상태만 기록합니다. 공통 전압 창·보간·특징 순서·스케일러·학습 명세가 없으므로 학습 입력 완성을 주장하지 않습니다."),
        bms_soh=dict(status=soh_status, qualified_update_available=qualified,
            total_capacity_updates=updates, raw_capacity_ratio_pct=raw_ratio,
            clipped_soh_output_pct=latest.get("soh_output_pct"), upper_clipping_visible=clipping_visible,
            no_update_means_waiting_not_confirmed_healthy=True,
            independent_real_soh_accuracy_validated=False,
            reason=("유효 용량 갱신이 없어 초기값/이전값을 건강 확인으로 해석할 수 없습니다."
                    if not qualified else "관측 조건을 충족한 합성 추정치이며 실제 SOH 정확도를 검증하지 않았습니다.")),
        internal_synthetic_trend=dict(
            status="insufficient_segments" if len(private) < 2 else "parameters_available" if complete_parameters else "incomplete_parameters",
            capacity_increase_events=q_nondecreasing_events, resistance_decrease_events=r_decreasing_events,
            usable_as_real_pack_rpt_truth=False, usable_as_predictor_input=False,
            scope="transferred-model internal parameters only, conditional on the synthetic aging model"),
        real_rul_training=dict(validated=False, rul_label_available=False,
            reason="독립 실차/RPT 검증·EOL 라벨·독립된 여러 팩이 없어 실차 RUL 학습의 유효성을 검증하지 못했습니다."))


def drive_policy_evidence(manifest, experiment):
    """Record the actual study sampling policy and its short numerical evidence."""
    policy = manifest.get("drive_policy") or experiment.get("drive_policy")
    declared = bool(policy)
    if not policy:
        policy = dict(steady_step_max_s=manifest.get("drive_interval_s"),
                      output_sampling="legacy drive policy; intervals remain authoritative")
    config = experiment.get("config", {})
    base_step = config.get("sample_period_s")
    phase_steps = {
        mode: sorted({phase.get("sample_period_s", base_step)
                      for phase in config.get("phases", []) if phase.get("mode") == mode
                      and phase.get("sample_period_s", base_step) is not None})
        for mode in ("charge", "rest")}
    proof = dict(actual_policy=policy, declared_in_study_metadata=declared,
        phase_sample_periods_s=phase_steps,
        variable_interval_observations=True,
        interval_s_is_authoritative=True,
        regular_1hz_cnn_input_equivalence_claimed=False,
        feature_preprocessing_limitation="Variable-interval rows require explicit time weighting or agreed resampling; equal-row statistics and 1Hz CNN inputs are not implicitly equivalent.",
        short_benchmark=None)
    benchmark_meta = policy.get("benchmark") or {}
    if not isinstance(benchmark_meta, dict) or not benchmark_meta.get("path"):
        return proof
    path = Path(benchmark_meta["path"])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    proof["declared_benchmark"] = benchmark_meta
    if not path.is_relative_to(ROOT / "outputs") or not path.is_file():
        proof["benchmark_read_status"] = "not_available_in_project_outputs"
        return proof
    report = read_json(path)
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    window = policy.get("transition_window_s")
    accepted = next((item for item in report.get("attempts", [])
                     if item.get("accepted") and item.get("transition_window_s") == window), None)
    declared_policy = report.get("declared_policy", {})
    source_hashes = declared_policy.get("source_sha256", {})
    study_hashes = {key.replace("\\", "/"): value
                    for key, value in experiment.get("source_sha256", {}).items()}
    source_matches = {key: study_hashes.get(key.replace("\\", "/")) == value
                      for key, value in source_hashes.items()
                      if key.replace("\\", "/") in study_hashes}
    reference_wall = None
    reference_path = declared_policy.get("original_reference_path")
    if reference_path:
        reference = (Path(reference_path) / "benchmark.json").resolve()
        if reference.is_relative_to(ROOT / "outputs") and reference.is_file():
            reference_report = read_json(reference)
            reference_wall = number(reference_report.get("branch_summaries", {}).get("reference_1s", {}).get("wall_s"))
    resampled = (accepted or {}).get("full_reference_grid_resampling", {})
    proof["benchmark_read_status"] = "accepted_short_test_found" if accepted else "no_matching_accepted_short_test"
    proof["short_benchmark"] = dict(
        path=str(path), actual_sha256=actual_hash,
        declared_sha256=benchmark_meta.get("sha256"),
        declared_hash_matches=(actual_hash == benchmark_meta.get("sha256")),
        benchmark_source_sha256=source_hashes, study_source_hash_matches=source_matches,
        transition_window_s=window, reference_wall_s=reference_wall,
        candidate_wall_s=number((accepted or {}).get("wall_s")),
        measured_speedup=number((accepted or {}).get("speedup")),
        shared_endpoint_criteria_passed=(accepted or {}).get("numerical_comparison", {}).get("all_criteria_passed"),
        reference_grid_resampling=resampled,
        predeclared_resampled_voltage_limit_v=declared_policy.get("additional_criteria", {}).get("all_reference_timepoints_resampled_voltage_max_abs_v"),
        earlier_naive_variant_failure=declared_policy.get("naive_v1_failure"),
        timing_caveat=declared_policy.get("timing_caveat"),
        scope="Short numerical/sampling comparison only; not real-vehicle accuracy, long-term lifetime validity or 1Hz CNN feature equivalence.")
    return proof


def storage_and_runtime(output, records, experiment, manifest):
    storage = Counter()
    own_names = {"assessment.json", "report.html", "trends.png"}
    for path in output.rglob("*"):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        relative = path.relative_to(output)
        if relative.parts[0] == "analysis_samples" or path.name in own_names:
            category = "assessment_artifacts"
        elif "private" in relative.parts:
            category = "private_archives_and_history"
        elif path.suffix == ".gz":
            category = "public_lossless_compressed"
        else:
            category = "public_plain_and_experiment_metadata"
        storage[category] += path.stat().st_size
    created, updated = experiment.get("created_at"), manifest.get("updated_at")
    elapsed = None
    try:
        elapsed = (datetime.fromisoformat(updated) - datetime.fromisoformat(created)).total_seconds()
    except (TypeError, ValueError):
        pass
    return dict(compute_wall_s=sum(s.get("wall_compute_s", 0) for _, s in records),
                compute_wall_scope="measured run_simulation calls only; excludes export/compression, pauses and assessment",
                experiment_timestamp_span_s=elapsed,
                experiment_timestamp_span_scope="created_at to manifest updated_at; may include pauses, not pure execution time",
                source_experiment_bytes=sum(value for key, value in storage.items() if key != "assessment_artifacts"),
                storage_bytes_by_category=dict(storage), free_disk_bytes=shutil.disk_usage(output).free,
                assessment_storage_snapshot="measured before writing this run's final assessment/report/plot")


def plot_trends(assessment, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    public = assessment["public_observations"]["series"]
    private = assessment["internal_diagnostic"]["series"]
    x = [row["experiment_cycle_index"] for row in public]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    def plot(ax, rows, key, label, color="#285c83"):
        ys = [float("nan") if row.get(key) is None else row[key] for row in rows]
        ax.plot([row["experiment_cycle_index"] for row in rows], ys, marker="o" if len(rows) < 8 else None,
                markersize=3, linewidth=1.6, color=color, label=label)
        ax.set_xlabel("Experiment cycle index (0 = preparation)")
        ax.grid(alpha=.22)
    plot(axes[0, 0], public, "experiment_total_efc", "Observed EFC since study baseline")
    axes[0, 0].set(title="Public observation: use since study baseline", ylabel="EFC (fixed-new-Ah basis)")
    plot(axes[0, 1], public, "distance_km", "Distance per segment")
    axes[0, 1].set(title="Public observation: segment distance", ylabel="km")
    for key, label, color in (("drive_duration_s", "Drive", "#285c83"),
                              ("charge_duration_s", "Charge", "#699d78"),
                              ("rest_duration_s", "Rest", "#a6a6a6")):
        values = [dict(experiment_cycle_index=row["experiment_cycle_index"], hours=row[key]/3600) for row in public]
        plot(axes[1, 0], values, "hours", label, color)
    axes[1, 0].set(title="Public observation: duration per segment", ylabel="hours")
    axes[1, 0].legend(fontsize=8)
    valid = [dict(row, qualified_output=(row["soh_output_pct"] if row["soh_valid"] else None)) for row in public]
    plot(axes[1, 1], valid, "qualified_output", "BMS SOH (qualified updates only)")
    plot(axes[1, 1], public, "soh_raw_capacity_ratio_pct", "Raw capacity estimate / reference", "#bf7f36")
    axes[1, 1].set(title="Public BMS estimate (not measured SOH truth)", ylabel="%")
    axes[1, 1].legend(fontsize=8)
    plot(axes[2, 0], private, "synthetic_capacity_parameter_retention_pct", "Synthetic capacity parameter", "#805a73")
    axes[2, 0].set(title="PRIVATE diagnostic only: synthetic capacity", ylabel="parameter retention (%)")
    plot(axes[2, 1], private, "synthetic_resistance_multiplier", "Synthetic resistance multiplier", "#805a73")
    axes[2, 1].set(title="PRIVATE diagnostic only: synthetic resistance", ylabel="resistance multiplier")
    for ax in axes[2]:
        ax.set_facecolor("#faf7fa")
    if not x:
        for ax in axes.flat:
            ax.text(.5, .5, "No accepted segment archive", ha="center", va="center", transform=ax.transAxes)
    fig.suptitle(f'Accepted cycles: {assessment["public_observations"]["completed_cycles"]} '
                 f'| Synthetic one-pack validation | No real RUL labels', fontsize=13)
    fig.savefig(output / "trends.png", dpi=150)
    plt.close(fig)


def format_number(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def render_report(a):
    p, r = a["public_observations"], a["resources"]
    verdict = a["usage_verdicts"]
    series = p["series"]
    latest = series[-1] if series else {}
    esc = lambda value: html.escape(str(value))
    complete = a["hundred_cycle_claim_verified"]
    if complete:
        title = "100사이클 관측 검증 완료"
    elif verdict["hundred_cycles_archived"]:
        title = ("100사이클 계산 완료 · 관측 일관성 검토 필요"
                 if p["consistency_status"] != "pass" else "100사이클 계산 완료 · 최종 검증 대기")
    else:
        title = f'{p["completed_cycles"]}사이클까지의 중간 관측 검토'
    rows = []
    wanted = {0, *MILESTONES, p["last_archived_experiment_cycle_index"]}
    for row in series:
        if row["experiment_cycle_index"] not in wanted:
            continue
        rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in (
            row["experiment_cycle_index"], row["cycle_id"], esc(row["status"]), format_number(row["total_efc"]),
            format_number(row["distance_km"], 1), format_number(row["duration_s"]/3600, 2),
            format_number(row["soh_capacity_estimate_ah"]), format_number(row["soh_output_pct"]),
            esc(row["soh_observer_status"]), format_number(row["soh_capacity_updates"], 0),
            format_number(row["soh_age_since_update_s"]/3600 if row["soh_age_since_update_s"] is not None else None, 2))) + "</tr>")
    feature_rows = []
    for sample in a["selected_public_input_analysis"]:
        groups = sample["feature_readiness"]["groups"]
        feature_rows.append("<tr>" + f'<td>{sample["experiment_cycle_index"]}</td><td>{sample["cycle_id"]}</td><td>{esc(sample["quality"]["status"])}</td>' +
            "".join(f'<td>{esc(group["status"])}</td>' for group in groups) +
            f'<td><a href="{esc(sample["path"])}/observation_analysis.json">근거 JSON</a></td></tr>')
    issues = "".join(f"<li>{esc(json.dumps(item, ensure_ascii=False))}</li>" for item in p["issues"])
    if not issues:
        issues = "<li>설정한 수치 일관성 허용 오차 내에서 이상이 확인되지 않았습니다.</li>" if series else "<li>완료된 아카이브가 없습니다.</li>"
    private = a["internal_diagnostic"]["series"]
    first_private, last_private = (private[0], private[-1]) if private else ({}, {})
    request = a["conditions"]["request"]
    metric = lambda label, value: f'<div><span>{esc(label)}</span><strong>{esc(value)}</strong></div>'
    metrics = "".join((metric("완료 절차 사이클", str(p["completed_cycles"])),
        metric("이번 실험 EFC", format_number(p.get("experiment_total_efc"))),
        metric("누적 시뮬레이션 일", format_number(p["total_simulation_s"]/86400, 2)),
        metric("물리 계산 시간", format_number(r["compute_wall_s"]/60, 1) + "분"),
        metric("원 실험 파일", format_number(r["source_experiment_bytes"]/1024**3, 3) + " GiB"),
        metric("공개 관측 행", f'{p["observation_rows"]:,}')))
    if complete:
        status_text = "전체 100회 완료, 최종 실행 상태와 공개 관측 일관성을 확인했습니다."
    elif verdict["hundred_cycles_archived"]:
        status_text = "100회 계산 완료 기록은 있으나 수치·표본 품질 또는 최종 실행 상태 확인이 끝나지 않아 100회 관측 검증 통과로 표시하지 않습니다."
    else:
        status_text = f'현재 실제 완료 기록은 {p["completed_cycles"]}회입니다. 100회 결과로 해석할 수 없습니다.'
    integration = verdict["observation_integration"]
    integration_text = ("플릿 이력 저장, 사이클 구분, CSV 전달·분석 연결을 확인하는 합성 입력 시험에 사용할 수 있습니다."
                        if integration["usable"] else "현재 기록을 사이클 기반 합성 입력 연동에 사용 가능하다고 판정하지 않습니다.")
    soh_text = verdict["bms_soh"]["reason"]
    clipping_text = ("현재 원 용량 추정비는 100%를 초과하지만 공개 SOH 출력은 100%에서 잘립니다. 이 100%를 건강 상태 확인으로 읽지 않습니다."
                     if verdict["bms_soh"]["upper_clipping_visible"] else "공개 SOH는 100%에서 상한 처리되므로 원 용량 추정치와 별도로 확인합니다.")
    recovery = a["recovery_provenance"]
    if recovery["has_prior_physical_history"]:
        recovery_text = (f'이 실험은 사전 시험을 백업한 뒤 계획적으로 중단하고, 저장된 같은 origin 배터리 상태를 '
            f'별도 검증 DB로 이어받아 수행합니다. 원 사전 시험 기록은 보존하며 중단된 부분 주행은 완료 100회에 포함하지 않습니다. '
            f'기준 시점은 누적 {format_number(p["baseline_efc"],6)} EFC, 절대 시각 '
            f'{format_number(p["baseline_timestamp_s"],1)}초입니다. 준비 충전과 휴지는 실험 순번 0으로 분리합니다.')
    else:
        recovery_text = "신규 배터리 상태에서 시작하며 초기 준비 구간은 실험 순번 0으로 분리합니다."
    sampling = a["drive_sampling_evidence"]
    policy = sampling["actual_policy"]
    if (number(policy.get("steady_step_max_s")) or 0) > 1:
        sampling_text = (f'가감속 구간의 최대 간격 {format_number(number(policy.get("ramps_max_s")),0)}초, '
            f'정속 진입 후 전환 구간 {format_number(number(policy.get("transition_window_s")),0)}초를 촘촘히 계산하고, '
            f'이후 정속 구간은 최대 {format_number(number(policy.get("steady_step_max_s")),0)}초 간격을 사용합니다.')
    else:
        sampling_text = f'기록된 주행 정책의 최대 정속 간격은 {format_number(number(policy.get("steady_step_max_s")),0)}초입니다.'
    phase_steps = sampling["phase_sample_periods_s"]
    sampling_text += (f' 충전 출력 간격 기록: {phase_steps["charge"]}, 휴지 출력 간격 기록: {phase_steps["rest"]}초. '
        '실제 구간 길이는 각 행의 interval_s가 기준이며, 균일 1Hz 시계열로 간주하지 않습니다.')
    bench = sampling.get("short_benchmark")
    if bench:
        voltage_error = bench.get("reference_grid_resampling", {}).get("errors", {}).get("pack_voltage_v", {}).get("max_abs")
        earlier = bench.get("earlier_naive_variant_failure") or {}
        earlier_error = earlier.get("errors", {}).get("pack_voltage_v", {}).get("max_abs")
        benchmark_text = (f'짧은 수치 대조에서 기준 계산 {format_number(bench.get("reference_wall_s"),3)}초, '
            f'후보 계산 {format_number(bench.get("candidate_wall_s"),3)}초, 측정 속도비 '
            f'{format_number(bench.get("measured_speedup"),4)}배였습니다. 후보 출력의 선형 보간값을 모든 기준 시각에 대조한 '
            f'팩 전압 최대 차이는 {format_number(number(voltage_error),5)}V이며 사전 기준은 '
            f'{format_number(number(bench.get("predeclared_resampled_voltage_limit_v")),2)}V입니다. '
            f'이전 단순 정속 간격 변경안은 같은 대조에서 {format_number(number(earlier_error),3)}V 차이로 실패했고 그 기록도 보존했습니다.')
    else:
        benchmark_text = "이 연구 정책에 연결된 짧은 속도·출력 대조 기록이 없어 해당 정확도나 속도비를 주장하지 않습니다."
    return f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>
body{{font-family:system-ui,"Malgun Gothic",sans-serif;color:#203040;background:#f5f7f9;margin:0;line-height:1.65}}
main{{max-width:1140px;margin:32px auto;padding:0 24px 48px}}h1{{font-size:30px;line-height:1.3}}h2{{font-size:21px;margin-top:34px}}
section,.intro{{background:white;border:1px solid #dce2e8;border-radius:10px;padding:22px;margin:18px 0}}
.meta{{color:#596d7f;font-size:13px}}.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.metrics div{{border-top:2px solid #6e8ba0;padding:12px}}
.metrics span,.metrics strong{{display:block}}.metrics span{{font-size:13px;color:#627285}}.metrics strong{{font-size:24px}}
.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}th,td{{padding:9px;border-bottom:1px solid #e2e8ed;text-align:left}}th{{background:#f3f6f8}}
img{{width:100%;height:auto}}a{{color:#245c86}}code{{word-break:break-all}}.private{{border-left:4px solid #8b6c83}}@media(max-width:650px){{.metrics{{grid-template-columns:repeat(2,1fr)}}main{{padding:0 12px}}}}
</style></head><body><main>
<p class="meta">2026 캡스톤 · 실제 저장된 시뮬레이션 아카이브 평가 · {esc(a["generated_at"])}</p>
<h1>{esc(title)}</h1><div class="intro"><p><strong>{esc(status_text)}</strong> 이 보고서는 합성 EV 팩의 누적 계산과 입력 데이터 준비 상태를 확인합니다. 실차 수명 정확도나 CNN/RUL 예측 성능을 검증한 보고서가 아닙니다.</p>
<div class="metrics">{metrics}</div></div>
<section><h2>실험 조건과 해석 범위</h2><p>216셀 108S2P, E78계열 NMC/흑연, 2RC 전기·열 모델. BMS SOC {esc(request.get("upper_soc_pct"))}→{esc(request.get("lower_soc_pct"))}% 방전 후 {esc(request.get("upper_soc_pct"))}% 충전, 외기 {esc(request.get("temperature_c"))}°C, AC {esc(request.get("charge_kw"))}kW입니다. {esc(request.get("distance_km"))}km 주행 패턴을 하한 SOC까지 반복하며 최고 속도는 {esc(request.get("speed_kph"))}km/h, 패턴당 급가속·급제동은 각각 {esc(request.get("hard_acceleration_count"))}회·{esc(request.get("hard_braking_count"))}회입니다.</p>
<p>준비 구간의 3시간 휴지, 방전 후·충전 후 각 3시간 휴지는 <strong>OCV 관측을 확보하려고 정한 진단 조건</strong>이며 평균 택시 운행 조건이 아닙니다. 센서 잡음은 OFF, seed=42, 동일 명령 패턴, 독립 origin 팩은 {len(p["origin_pack_ids"])}개입니다. 사이클 수는 독립 차량 수나 EFC가 아닙니다.</p>
<p>{esc(recovery_text)}</p><p>실험 순번 <code>experiment_cycle_index</code>는 이번 실험의 완료 절차를 셉니다. 물리 <code>cycle_id</code>와 이전 SOC·누적 전하·노화 상태는 초기화하거나 다시 번호 붙이지 않습니다. 표와 원본에 두 번호를 함께 보존합니다.</p>
<details><summary>사전 시험·복구 출처 기록</summary><pre>{esc(json.dumps(recovery,ensure_ascii=False,indent=2))}</pre></details>
<p>물리 계산은 매 회 수행하며 모델·노화 계수는 이 실험 결과에 맞춰 조정하지 않았습니다. {esc(sampling_text)} 실행 상태: <code>{esc(a["runner_status"])}</code>.</p></section>
<section><h2>주행 간격 변경의 근거와 입력 제한</h2><p>{esc(benchmark_text)}</p>
<p>이 비교는 짧은 동일 조건의 수치·출력 표본화 점검입니다. 실차 정확도나 100회 수명 정확도를 보증하지 않습니다. 기준 계산을 재사용했기 때문에 동시 작업 부하가 측정 속도비에 영향을 줄 수 있습니다. 모든 216셀 상태를 유지하더라도, 가변 간격 출력이 원래의 1Hz CNN 입력과 동등하다는 뜻은 아닙니다.</p>
<p>전류 적분은 interval_s를 사용합니다. 온도·전압의 단순 행 평균과 시간 가중 평균은 다를 수 있으며, 정규 간격 재표본화·시간 가중 규칙·보간 방식은 팀 전처리 명세에서 합의해야 합니다. 보간 대조를 통과했다고 논문 특징이나 학습 성능이 유지된다고 판단하지 않습니다.</p>
<details><summary>정책·벤치마크·출처 해시</summary><pre>{esc(json.dumps(sampling,ensure_ascii=False,indent=2))}</pre></details></section>
<section><h2>공개 관측의 연속성과 수치 일관성</h2><p>판정: <strong>{esc(p["consistency_status"])}</strong>. 전체 {p["accepted_segment_count"]}개 완료 아카이브에 기록된 전류 합, 팩 전압 합, 시간·적산량 검사를 집계했습니다. 내부 SOC·노화 정답을 이 검사에 입력하지 않았습니다.</p><ul>{issues}</ul>
<p class="meta">허용 오차는 시간 {TOLERANCES["time_s"]}초, 전류 {TOLERANCES["current_a"]}A, 전압 {TOLERANCES["voltage_v"]}V, 적산량 {TOLERANCES["counter_ah"]}Ah, EFC {TOLERANCES["efc"]}입니다. 제조사 안전 한계가 아닌 수치 일관성 기준입니다.</p>
<details><summary>최대 오차와 집계 보기</summary><pre>{esc(json.dumps(dict(counts=p["count_totals"],maximum_errors=p["max_abs_consistency_errors"]),ensure_ascii=False,indent=2))}</pre></details></section>
<section><h2>사이클별 공개 이력과 BMS 추정</h2><p><strong>{esc(soh_text)}</strong> 아래 SOH 열은 BMS 출력이며 실제 용량 정답이 아닙니다. 원 용량 추정치와 갱신 횟수·마지막 갱신 후 시간을 함께 봅니다. {esc(clipping_text)}</p>
<div class="table"><table><thead><tr><th>실험 순번</th><th>물리 cycle_id</th><th>상태</th><th>절대 누적 EFC</th><th>거리 km</th><th>시간 h</th><th>원 용량 Ah</th><th>BMS SOH %</th><th>추정 상태</th><th>누적 갱신</th><th>갱신 후 h</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>전체 수치는 <a href="assessment.json">assessment.json</a>의 public_observations.series 및 <a href="team_data/cycle_summary.csv">원 사이클 요약 CSV</a>에서 확인할 수 있습니다. 추정값은 실제 신품/노후 팩 검증 정확도를 보증하지 않습니다.</p>
<p>모델이 생성한 전압과 BMS 관측기의 OCV 관계가 같은 보정 체계를 공유하고, 센서 잡음을 끈 폐루프 시험입니다. 실제 OCV 불일치·센서 오차가 있는 차량보다 추정이 낙관적으로 보일 수 있습니다. 갱신 횟수가 많아도 독립 실차 SOH 정확도 검증을 대신하지 않습니다.</p></section>
<section><h2>팀 모델 입력 준비 상태</h2><p>완료된 실험 순번 1·25·50·75·100회만 표본 검사합니다. 물리 cycle_id는 오른쪽 별도 열에 표시합니다. 각 표본은 팩 OBD와 <strong>관측된 물리 셀 1만 포함한 V/I/T 부분집합</strong>이며, 원 216셀 전체 파일은 손실 없는 gzip 아카이브로 보존합니다. 변경하지 않은 기존 분석기를 사용했고, 내부 노화 상태를 전달하지 않았습니다.</p>
<div class="table"><table><thead><tr><th>실험 순번</th><th>물리 cycle_id</th><th>관측 품질</th><th>T</th><th>Qd</th><th>Qdlin</th><th>Tdlin</th><th>dQ/dV</th><th>상세</th></tr></thead><tbody>{''.join(feature_rows) or '<tr><td colspan="9">해당 완료 사이클 없음</td></tr>'}</tbody></table></div>
<p>ready_for_summary는 관측 통계·적분 가능, conditional은 전압 창·보간 등 팀 명세를 정해야 한다는 뜻입니다. blocked는 현재 기록으로 필요한 곡선 조건을 충족하지 못했다는 뜻입니다. 어떤 상태도 완성된 논문 15특징이나 학습 배열을 의미하지 않습니다. 수치 특징·스케일러·CNN/RUL 예측은 생성하지 않았습니다.</p></section>
<section><h2>실제 기록의 변화</h2><img src="trends.png" alt="공개 사용량·시간·BMS 추정과 별도 내부 합성 파라미터 진단 추세"></section>
<section class="private"><h2>분리된 내부 진단: 합성 노화 파라미터</h2><p>초기 보관 구간부터 마지막 기록까지 내부 용량 유지 파라미터는 {format_number(first_private.get("synthetic_capacity_parameter_retention_pct"))}% → {format_number(last_private.get("synthetic_capacity_parameter_retention_pct"))}%, 저항 배율은 {format_number(first_private.get("synthetic_resistance_multiplier"),6)} → {format_number(last_private.get("synthetic_resistance_multiplier"),6)}입니다. 시작점은 신품 실측값이 아닌 초기 휴지 종료 상태입니다.</p>
<p>이는 이전한 Kokam75Ah 노화식의 내부 파라미터 변화입니다. 셀별 용량 파라미터의 평균은 실제 팩의 사용 가능 용량을 RPT로 측정한 정답이 아닙니다. 실차 SOH 정답, 모델 입력 또는 RUL 라벨로 사용하지 않습니다. 이 값과 BMS 추정값이 같게 나오도록 보정하지 않았습니다. 부분 DOD·전류·온도 외삽 표식은 원 기록과 assessment.json에 남깁니다.</p></section>
<section><h2>현재 사용할 수 있는 곳과 부족한 검증</h2><p><strong>{esc(integration_text)}</strong> {esc(integration["reason"])} 누적 노화 경향은 이 모델·조건 안에서만 해석합니다.</p>
<p>입력 연동 판정 <code>{esc(integration["status"])}</code>, CNN 특징 준비 판정 <code>{esc(verdict["cnn_feature_input"]["status"])}</code>입니다. 표본별 특징 준비 상태는 위 실제 검사 결과를 따릅니다.</p>
<p>실차 RUL 학습의 신뢰성은 아직 검증하지 못했습니다. 독립 팩이 하나이고, EOL에 도달한 검증 라벨과 팀 전처리·모델이 없습니다. 같은 origin 팩의 사이클을 임의로 나눠 학습·검증하면 독립 평가로 볼 수 없습니다. 추가 실차/RPT 비교와 별도 팩·조건 평가가 필요합니다.</p>
<p class="meta">물리 계산 호출 시간 {format_number(r["compute_wall_s"],1)}초는 압축·내보내기·중단 시간을 제외합니다. 생성시각부터 마지막 manifest까지의 경과 {format_number(r["experiment_timestamp_span_s"],1)}초는 중간 휴지/재실행 간격을 포함할 수 있습니다. 원 실험 파일 실측 {r["source_experiment_bytes"]:,}바이트. 출처·코드/보정 해시·검사 기준은 assessment.json과 experiment_config.json에 있습니다.</p></section>
</main></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Existing validation archive under project outputs/")
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs") or not output.is_dir():
        parser.error("output must be an existing directory inside this project's outputs/")
    manifest = read_json(output / "manifest.json")
    experiment = read_json(output / "experiment_config.json")
    records = load_segments(output)
    public = public_assessment(records, manifest)
    analyses = [sample_analysis(output, folder, segment) for folder, segment in records
                if experiment_index(segment) in MILESTONES and segment["status"] == "completed"]
    # Private reads are intentionally downstream and not passed to the analyzer.
    internal = internal_diagnostic(records)
    incomplete = [str(folder.relative_to(output)) for folder in sorted((output / "segments").glob("cycle_*"))
                  if not (folder / "segment.json").is_file()]
    verdicts = usage_verdicts(public, analyses, internal, manifest, incomplete)
    sampling_evidence = drive_policy_evidence(manifest, experiment)
    recovery_metadata = dict(experiment=experiment.get("recovery"), manifest=manifest.get("recovery"))
    recovery_metadata["other_declared_context"] = {
        source: {key:value for key,value in document.items()
                 if any(word in key.lower() for word in ("recovery", "resume", "pilot")) and key != "recovery"}
        for source, document in (("experiment", experiment), ("manifest", manifest))}
    prior_history = bool((public.get("baseline_efc") or 0) > 0
        or (public.get("baseline_timestamp_s") or 0) > 0
        or (public["physical_cycle_ids"] and min(public["physical_cycle_ids"]) > 1))
    assessment = dict(
        schema_version=1, kind="accepted_archive_100_cycle_assessment",
        generated_at=datetime.now(timezone.utc).isoformat(), runner_status=manifest.get("status"),
        requested_experiment_cycles=experiment.get("request", {}).get("cycle_count"),
        current_runner_target_cycles=manifest.get("target_cycles"),
        hundred_cycle_claim_verified=verdicts["hundred_cycle_claim_verified"],
        incomplete_unassessed_folders=incomplete,
        usage_verdicts=verdicts,
        drive_sampling_evidence=sampling_evidence,
        recovery_provenance=dict(has_prior_physical_history=prior_history,
            declared_context=recovery_metadata,
            source_original_archives_preserved=True,
            prior_partial_history_counted_as_completed_experiment_cycles=False,
            lifetime_counters_and_physical_cycle_ids_reset=False,
            baseline_efc=public["baseline_efc"], baseline_timestamp_s=public["baseline_timestamp_s"]),
        conditions=dict(request=experiment.get("request", {}),
            sensor_noise_enabled=manifest.get("sensor_noise_enabled"),
            initial_rest_s=10800, rest_purpose="diagnostic OCV opportunity, not an average fleet duty cycle",
            same_seed_and_command_pattern_each_cycle=True,
            drive_policy=sampling_evidence["actual_policy"],
            phase_sample_periods_s=sampling_evidence["phase_sample_periods_s"],
            regular_1hz_input_equivalence_claimed=False,
            no_model_or_parameter_tuning_for_this_experiment=True),
        public_observations=public, selected_public_input_analysis=analyses,
        internal_diagnostic=internal,
        resources=storage_and_runtime(output, records, experiment, manifest),
        provenance=dict(experiment_signature=experiment.get("signature"),
            source_sha256=experiment.get("source_sha256", {}),
            calibration_sha256=experiment.get("calibration_sha256", {}),
            assessor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            analyzer_sha256=hashlib.sha256((ROOT / "evsim/analysis.py").read_bytes()).hexdigest(),
            python_version=manifest.get("python_version"), pybamm_version=manifest.get("pybamm_version")),
        scope=dict(synthetic_fleet_and_input_integration_test=True,
            synthetic_aging_trend_conditional_on_transferred_model=True,
            real_vehicle_lifetime_accuracy_validated=False, real_rul_training_validated=False,
            independent_pack_count=len(public["origin_pack_ids"]),
            rul_label_available=False, trained_model_connected=False, paper_feature_tensor_generated=False,
            public_analyzer_reads_private_states=False))
    plot_trends(assessment, output)
    write_json(output / "assessment.json", assessment)
    (output / "report.html").write_text(render_report(assessment), encoding="utf-8")
    print(f'Assessed {public["completed_cycles"]} completed cycles, last archived id '
          f'{public["last_archived_cycle_id"]}; numerical consistency={public["consistency_status"]}; '
          f'100-cycle claim={assessment["hundred_cycle_claim_verified"]}')
    print(output / "report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
