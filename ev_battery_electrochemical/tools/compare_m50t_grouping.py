"""Short, bounded 1S32P DFN reduction study; never a vehicle/lifetime validation.

All methods integrate the same candidate, mesh, held-current intervals and
physical population. Only the mapping from 32 cells to representative groups
changes. Decisions and engineering tolerances are frozen before execution.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
import traceback

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

from echem.checkpoint import content_hash
from echem.m50t_candidate import MESH, OPTIONS, build_candidate
from echem.shared_engine import SharedDFNTemplate
from echem.weighted_parallel import WeightedParallelPack


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters_for_study(declared):
    if declared.get("bol_calibration"):
        from echem.m50t_calibrated import build_calibrated_candidate
        path = ROOT/declared["bol_calibration"]["path"]
        if digest(path) != declared["bol_calibration"]["sha256"]:
            raise ValueError("Initial-state calibration changed after declaration")
        return build_calibrated_candidate(path)
    return build_candidate()


def population(source, case):
    """Repeat measured cohort deterministically; do not invent 32 measurements."""
    cells = source["cells"]
    capacities = np.array([c["capacity_ah"] for c in cells], dtype=float)
    resistances = np.array([c["dcir_ohm"] for c in cells], dtype=float)
    if len(cells) < 8 or not np.isfinite(capacities).all() or not np.isfinite(resistances).all():
        raise ValueError("Need >=8 measured cells with finite capacity and DCIR")
    if min(capacities) <= 0 or min(resistances) <= 0:
        raise ValueError("Measured capacities and resistances must be positive")
    order = np.random.default_rng(20261105).permutation(len(cells))
    indexes = np.resize(order, 32)
    q = capacities[indexes] / np.mean(capacities)
    # Only the *spread* of measured DCIR is mapped to an extra contact R.
    # The absolute DFN pulse response has not been fitted to these measurements.
    resistance = resistances[indexes] - np.min(resistances)
    thermal_zones = np.resize(np.array([-2., -1., 0., 1., 2.]), 32)
    retention = np.full(32, case.get("retention", 1.0))
    if case.get("aged_stress"):
        retention += np.linspace(-.02, .02, 32)
        retention[0] = .70  # explicitly synthetic single weak-cell stress
        resistance += .004
        resistance[0] += .006
    return [dict(physical_cell_id=j+1, source_cell_id=cells[k]["cell_id"],
                 capacity_scale=float(q[j]), extra_resistance_ohm=float(resistance[j]),
                 retention=float(retention[j]),
                 initial_temperature_c=float(case["temperature_c"]+thermal_zones[j]),
                 boundary_c=float(case["temperature_c"]+thermal_zones[j]))
            for j, k in enumerate(indexes)]


def group_population(cells, count, *, metadata=None):
    """Protect weak/cold/hot exemplars and, where feasible, exact thermal zones.

    Protected exemplars have multiplicity one. No post-run selection is used.
    Group means retain total nominal/retained capacity and mean contact R, not
    the unresolved within-group distribution or exact parallel conductance.
    For >=8 representatives, distinct initial/boundary temperature pairs cannot
    share a group when the representative budget permits that constraint.
    ``metadata`` optionally receives the actual grouping/fallback disclosure.
    """
    n = len(cells)
    thermal_key = lambda j: (float(cells[j]["initial_temperature_c"]),
                             float(cells[j]["boundary_c"]))

    def disclose(groups, strategy, fallback=False):
        mixed = sum(len({thermal_key(j) for j in members}) > 1 for members in groups)
        if metadata is not None:
            metadata.update(strategy=strategy, thermal_strata_preserved=mixed == 0,
                            mixed_thermal_groups=mixed, thermal_budget_fallback=fallback,
                            independent_groups=len(groups), represented_cells=n)
        return groups

    if count == n:
        return disclose([[j] for j in range(n)], "full_independent_cells")
    if not 2 <= count < n:
        raise ValueError("Use 2..31 representatives or full32")
    feature_names = ("capacity_scale", "extra_resistance_ohm", "retention",
                     "initial_temperature_c", "boundary_c")
    features = np.array([[c[k] for k in feature_names] for c in cells])
    qeffective = np.array([c["capacity_scale"]*c["retention"] for c in cells])
    protected = [int(np.argmin(qeffective))]
    if count >= 4:
        for index in (int(np.argmin(features[:, 3])), int(np.argmax(features[:, 3]))):
            if index not in protected:
                protected.append(index)
    remaining = [j for j in range(n) if j not in protected]
    scale = np.std(features, axis=0)
    scale[scale < 1e-12] = 1.0
    normalized = (features-np.mean(features, axis=0))/scale
    groups = [[j] for j in protected]
    fallback = False
    if count >= 8:
        zones = {}
        for j in remaining:
            zones.setdefault(thermal_key(j), []).append(j)
        if len(groups)+len(zones) <= count:
            groups.extend(zones[key] for key in sorted(zones))
            while len(groups) < count:
                splittable = [j for j, members in enumerate(groups) if len(members) > 1]
                # Capacity/R/retention are globally standardized once. Split
                # the most variable remaining stratum, using size/index only
                # as deterministic tie breakers when variance is equal.
                selected = max(splittable, key=lambda j: (
                    float(np.var(normalized[groups[j], :3], axis=0).sum()),
                    len(groups[j]), -j))
                members = groups[selected]
                labels = cut_tree(linkage(normalized[members, :3], method="ward"),
                                  n_clusters=[2]).ravel()
                split = [[members[k] for k in np.flatnonzero(labels == label)]
                         for label in sorted(set(labels))]
                if len(split) != 2 or not all(split):
                    raise ValueError("Thermal-stratum split did not produce two nonempty groups")
                groups[selected:selected+1] = split
            return disclose(groups, "protected_extremes_exact_thermal_strata_then_Q_R_retention_Ward")
        fallback = True
        import warnings
        warnings.warn(
            "Protected exemplars plus distinct thermal zones exceed the representative budget; "
            "falling back to Ward grouping that may mix thermal states.", RuntimeWarning,
            stacklevel=2)
    remaining_count = count-len(groups)
    if remaining_count == 1:
        groups.append(remaining)
    else:
        labels = cut_tree(linkage(normalized[remaining], method="ward"), n_clusters=[remaining_count]).ravel()
        groups.extend([[remaining[k] for k in np.flatnonzero(labels == label)]
                       for label in sorted(set(labels))])
    return disclose(groups, "protected_extremes_Ward_with_possible_thermal_mixing", fallback)


def representatives(cells, groups):
    result = []
    for members in groups:
        rep = {key: float(np.mean([cells[j][key] for j in members]))
               for key in ("capacity_scale", "extra_resistance_ohm",
                           "initial_temperature_c", "boundary_c")}
        # Preserve summed retained capacity when capacity and retention correlate.
        rep["retention"] = float(sum(cells[j]["capacity_scale"]*cells[j]["retention"]
                                     for j in members)/(len(members)*rep["capacity_scale"]))
        result.append(rep)
    return result


def declaration():
    drive = [(10., 0.), (20., 48.), (10., 160.), (10., 64.),
             (10., -32.), (20., 96.), (10., -48.), (30., 0.)]
    return {"schema_version": 2, "physical_configuration": "1S32P; no vehicle load model",
            "representative_counts": [32, 2, 4, 8], "dt_s": 5.,
            "max_wall_seconds": 900., "mesh": MESH, "options": OPTIONS,
            "current_bound_per_cell_a": 12.,
            "temperature_error_basis": "maximum of pointwise physical-cell, pack mean and pack maximum temperature errors; stricter than the historical envelope-only screen",
            "integration_circuit": "held branch currents; implicit common END voltage; not continuous-time coupled DAE",
            "energy_rule": "held terminal current times END voltage times dt; matched endpoint quadrature",
            "soc_rule": "initial SOC minus net Ah over nominal Ah times fixed retention; reference only",
            "temperature_distribution": "synthetic five starting/boundary zones at case temperature +[-2,-1,0,1,2] degC",
            "dcir_mapping": "measured 10s DCIR spread above cohort minimum mapped to contact-R spread; NOT absolute DCIR fit",
            "engineering_thresholds_not_standards": {
                "max_voltage_error_v": .005, "max_temperature_error_c": .5,
                "max_min_soc_error_pp": .5, "max_physical_current_error_a": .25,
                "discharge_energy_error_pct": .5, "cutoff_time_error_s": 5.},
            "grouping": "weakest retained-capacity exemplar; >=4 also cold/hot singleton; >=8 preserve exact initial/boundary thermal strata, then split highest normalized Q/R/retention within-variance stratum by Ward; 2/4 retain previous Ward grouping",
            "grouping_thermal_budget_fallback": "If protected exemplars plus thermal strata exceed representative budget, warn and disclose fallback to Ward with possible thermal mixing; strict thermal preservation is not claimed",
            "cases": [
                {"id": "fresh_25C_drive", "temperature_c": 25., "initial_soc": .60, "segments": drive},
                {"id": "cold_5C_drive", "temperature_c": 5., "initial_soc": .60, "segments": drive},
                {"id": "hot_40C_frozen_aged", "temperature_c": 40., "initial_soc": .60,
                 "retention": .85, "aged_stress": True, "segments": drive},
                {"id": "low_soc_cutoff", "temperature_c": 25., "initial_soc": .04,
                 "segments": [(120., 96.)], "low_voltage_cutoff_v": 3.10}],
            "not_validated": ["M50T absolute voltage/thermal parameters", "below-zero charging/plating",
                              "historical ageing or 100-cycle trajectory", "RUL ground truth", "full vehicle pack"]}


def run_method(cells, groups, case, declared, template_cache, deadline):
    began = time.perf_counter()
    p, identity = parameters_for_study(declared)
    reps = representatives(cells, groups)
    engines = []
    for rep in reps:
        if time.perf_counter() > deadline:
            raise TimeoutError("Predeclared wall bound reached during construction")
        key = (case["initial_soc"], rep["initial_temperature_c"])
        if key not in template_cache:
            template_cache[key] = SharedDFNTemplate(
                p, identity=identity, options=OPTIONS, mesh=declared["mesh"], empirical_aging=True,
                initial_soc=case["initial_soc"], initial_temperature_c=rep["initial_temperature_c"],
                solver_settings={"options": {"num_threads": 1}})
        engines.append(template_cache[key].create_cell(capacity_scale=rep["capacity_scale"]))
    pack = WeightedParallelPack(engines, [len(g) for g in groups],
                               max_abs_cell_current_a=declared["current_bound_per_cell_a"])
    build_seconds = time.perf_counter()-began
    mapping = np.zeros(len(cells), dtype=int)
    for j, group in enumerate(groups):
        mapping[group] = j
    retention = [r["retention"] for r in reps]
    resistance = [r["extra_resistance_ohm"] for r in reps]
    boundary = [r["boundary_c"] for r in reps]
    records, elapsed, discharge_wh = [], 0., 0.
    trace_started = time.perf_counter()
    stop_reason = "profile_complete"
    error = None
    try:
        for duration, current in case["segments"]:
            remaining = duration
            while remaining > 1e-9:
                if time.perf_counter() > deadline:
                    raise TimeoutError("Predeclared study wall-time bound reached")
                dt = min(declared["dt_s"], remaining)
                state = pack.step_current(dt, current,
                    capacity_retention=retention, extra_resistance_ohm=resistance,
                    boundary_temperatures_c=boundary)
                elapsed += dt
                remaining -= dt
                discharge_wh += max(current, 0.)*state["pack_voltage_v"]*dt/3600.
                expanded_i = np.asarray(state["currents_a"])[mapping]
                expanded_t = np.asarray(state["cell_temperatures_c"])[mapping]
                # Frozen-capacity coulomb reference, not a BMS SOC observation.
                soc = np.array([100*(case["initial_soc"]-e.state["counters"]["net_discharge_ah"]
                                /(e.nominal_capacity_ah*r["retention"])) for e, r in zip(engines, reps)])
                expanded_soc = soc[mapping]
                records.append({"timestamp_s": elapsed, "voltage_v": state["pack_voltage_v"],
                    "current_a": state["pack_current_a"], "temperature_c": state["temperature_c"],
                    "max_temperature_c": float(max(expanded_t)),
                    "min_soc_cc_reference_pct": float(min(expanded_soc)),
                    "discharge_energy_wh": discharge_wh,
                    "kcl_residual_a": state["kcl_residual_a"],
                    "voltage_residual_v": state["common_voltage_residual_v"],
                    "solve_seconds": state["solve_seconds"], "preview_integrations": state["preview_integrations"],
                    "branch_currents_a": expanded_i.tolist(), "branch_temperatures_c": expanded_t.tolist(),
                    "branch_soc_cc_reference_pct": expanded_soc.tolist()})
                if state["pack_voltage_v"] <= case.get("low_voltage_cutoff_v", -1.):
                    stop_reason = "low_voltage_cutoff"
                    break
            if stop_reason != "profile_complete":
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        stop_reason = "failed_preserved_last_accepted_state"
    return {"records": records, "groups": groups, "representatives": reps,
            "represented_cells": len(cells), "independent_dfns": len(engines),
            "build_seconds": build_seconds, "integration_seconds": time.perf_counter()-trace_started,
            "template_cache_shared_between_methods": True, "elapsed_simulation_s": elapsed,
            "stop_reason": stop_reason, "error": error, "pack_state": pack.state}


def compare(reference, reduced, thresholds, require_cutoff=False):
    a, b = reference["records"], reduced["records"]
    count = min(len(a), len(b))
    if not count or reference["error"] or reduced["error"]:
        return {"status": "failed_or_no_comparable_data", "passed": False}
    if any(abs(a[j]["timestamp_s"]-b[j]["timestamp_s"]) > 1e-8 for j in range(count)):
        raise ValueError("Comparison timestamps differ")
    maximum = lambda key: max(abs(a[j][key]-b[j][key]) for j in range(count))
    individual_temperature_error = float(max(np.max(np.abs(
        np.asarray(a[j]["branch_temperatures_c"])-b[j]["branch_temperatures_c"])) for j in range(count)))
    values = {"max_voltage_error_v": maximum("voltage_v"),
              "max_temperature_error_c": max(maximum("temperature_c"), maximum("max_temperature_c"), individual_temperature_error),
              "max_min_soc_error_pp": maximum("min_soc_cc_reference_pct"),
              "max_physical_current_error_a": float(max(np.max(np.abs(
                  np.asarray(a[j]["branch_currents_a"])-b[j]["branch_currents_a"])) for j in range(count))),
              "discharge_energy_error_pct": 100*abs(b[count-1]["discharge_energy_wh"]-
                  a[count-1]["discharge_energy_wh"])/max(a[count-1]["discharge_energy_wh"],1e-12)}
    ref_cut, reduced_cut = reference["stop_reason"] == "low_voltage_cutoff", reduced["stop_reason"] == "low_voltage_cutoff"
    cutoff_error = abs(reference["elapsed_simulation_s"]-reduced["elapsed_simulation_s"]) if ref_cut and reduced_cut else None
    checks = {key: value <= thresholds[key] for key, value in values.items()}
    if ref_cut or reduced_cut:
        checks["cutoff_time_error_s"] = bool(ref_cut and reduced_cut and cutoff_error <= thresholds["cutoff_time_error_s"])
    elif reference["elapsed_simulation_s"] != reduced["elapsed_simulation_s"]:
        checks["same_completion"] = False
    if require_cutoff and not (ref_cut and reduced_cut):
        checks["required_cutoff_exercised"] = False
    return {"status": "matched_model_numerical_comparison", "compared_steps": count,
            **values, "max_individual_temperature_error_c": individual_temperature_error,
            "cutoff_time_error_s": cutoff_error,
            "cutoff_exercised": ref_cut or reduced_cut, "checks": checks, "passed": all(checks.values()),
            "integration_speedup": reference["integration_seconds"]/max(reduced["integration_seconds"],1e-12)}


def save_trace(folder, result):
    folder.mkdir()
    records = result["records"]
    scalar_keys = [k for k, v in records[0].items() if not isinstance(v, list)] if records else []
    with (folder/"trace.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, scalar_keys)
        writer.writeheader()
        writer.writerows([{k: row[k] for k in scalar_keys} for row in records])
    if records:
        np.savez_compressed(folder/"physical_cell_traces.npz",
            timestamp_s=[r["timestamp_s"] for r in records],
            current_a=[r["branch_currents_a"] for r in records],
            temperature_c=[r["branch_temperatures_c"] for r in records],
            soc_cc_reference_pct=[r["branch_soc_cc_reference_pct"] for r in records])
    write_json(folder/"result.json", {k: v for k, v in result.items() if k != "records"})


def report(output, assessment):
    rows = []
    for case in assessment["cases"]:
        for count, metrics in case["comparisons"].items():
            shown = lambda key, factor=1, digits=3: round(metrics[key]*factor, digits) if key in metrics else "—"
            rows.append("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in (
                case["id"], count, "통과" if metrics["passed"] else "미달",
                shown("max_voltage_error_v",1000), shown("max_temperature_error_c"),
                shown("max_physical_current_error_a"), shown("max_min_soc_error_pp"),
                shown("integration_speedup",digits=2)))+"</tr>")
    summary = ("32셀 전체 DFN과 대표 집단 2·4·8개를 비교한 수치 시험입니다. "
        "실제 M50T 팩·노화·수명 정확도 검증은 아닙니다. 19셀 실측 분포를 32셀로 재표본했으며, "
        "온도 구배·노후 용량 상태·노후 저항 증가는 명시적인 합성 민감도 조건입니다. "
        "DFN은 Ai2022/Chen2020_composite 후보이며 열 물성·DCIR 절대값은 보정되지 않았습니다. "
        "노화식·SEI·리튬도금을 검증하지 않았고, SOC는 고정 용량 기준 전하 적산 참고값입니다.")
    document = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>M50T 군집 DFN 비교</title>
    <style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;color:#172233}}
    table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border:1px solid #cbd5e1;text-align:right}}
    p{{line-height:1.8}}pre{{white-space:pre-wrap;background:#f1f5f9;padding:16px}}</style>
    <h1>M50T 목표 후보: 전체 32셀과 대표 집단 비교</h1><p>{summary}</p>
    <p><b>판정: {html.escape(assessment['decision_ko'])}</b></p>
    <table><tr><th>조건</th><th>대표 수</th><th>판정</th><th>전압 최대차 mV</th><th>온도 최대차 °C</th>
    <th>셀 전류 최대차 A</th><th>최저 SOC 차이 %p</th><th>적분 속도 배수</th></tr>{''.join(rows)}</table>
    <p>속도는 이 컴퓨터의 짧은 적분 구간 측정입니다. DFN 구성 시간은 별도 기록했고, 처리 그래프는 재사용합니다.
    108S32P 전체나 100사이클의 속도·정확도를 보증하지 않습니다. 전압은 1S32P 단자 기준입니다.</p>
    <pre>{html.escape(json.dumps(assessment, ensure_ascii=False, indent=2))}</pre></html>"""
    (output/"report.html").write_text(document, encoding="utf-8")


def verify_cohort_files(path, source):
    provenance = path.parent/source["source"]["provenance_file"]
    if digest(provenance) != source["source"]["provenance_sha256"]:
        raise ValueError("Measurement extraction provenance changed")
    receipt = json.loads(provenance.read_text(encoding="utf-8"))
    manifest = path.parent/"download_manifest.json"
    if digest(manifest) != receipt["source_sha256_manifest"]:
        raise ValueError("Measurement source manifest changed")
    for item in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
        if digest(path.parent/item["relative_path"]) != item["sha256"]:
            raise ValueError("Original measured MAT file changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=ROOT/"datasets/m50t_parallel/source/cohort.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Only run the named declared case(s)")
    parser.add_argument("--bol-calibration", type=Path, help="Optional frozen effective BOL candidate; not a lifetime fit")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads(args.cohort.read_text(encoding="utf-8"))
    verify_cohort_files(args.cohort, source)
    declared = declaration()
    if args.case:
        declared["cases"] = [case for case in declared["cases"] if case["id"] in args.case]
        if len(declared["cases"]) != len(set(args.case)):
            raise ValueError("Unknown case")
    if args.bol_calibration:
        calibration = args.bol_calibration.resolve()
        if not calibration.is_relative_to(ROOT):
            raise ValueError("Initial-state artifact must be inside this project")
        declared["bol_calibration"] = {"path": calibration.relative_to(ROOT).as_posix(), "sha256": digest(calibration)}
        declared["calibrated_builder_sha256"] = digest(ROOT/"echem/m50t_calibrated.py")
    _, identity = parameters_for_study(declared)
    declared.update(cohort_sha256=digest(args.cohort), cohort_source=source,
                    candidate_identity=identity, code_sha256=digest(Path(__file__)),
                    engine_sha256=digest(ROOT/"echem/engine.py"),
                    shared_engine_sha256=digest(ROOT/"echem/shared_engine.py"),
                    coupling_sha256=digest(ROOT/"echem/weighted_parallel.py"),
                    candidate_code_sha256=digest(ROOT/"echem/m50t_candidate.py"))
    declared = json.loads(json.dumps(declared))
    write_json(output/"declared_protocol.json", declared)
    began = time.perf_counter()
    deadline = began+declared["max_wall_seconds"]
    assessment = {"real_vehicle_validated": False, "long_term_aging_validated": False,
                  "native_SEI_plating_enabled": False, "cases": [], "status": "running",
                  "protocol_sha256": content_hash(declared)}
    for case in declared["cases"]:
        print(f"CASE {case['id']}", flush=True)
        cells = population(source, case)
        write_json(output/f"{case['id']}_population.json", cells)
        cache, results, comparisons = {}, {}, {}
        for count in declared["representative_counts"]:
            print(f"  {count} independent DFNs", flush=True)
            group_metadata = {}
            groups = group_population(cells, count, metadata=group_metadata)
            construction_started = time.perf_counter()
            try:
                result = run_method(cells, groups, case, declared, cache, deadline)
            except Exception as exc:
                result = {"records": [], "groups": groups,
                    "representatives": representatives(cells, groups),
                    "represented_cells": len(cells), "independent_dfns": count,
                    "build_seconds": time.perf_counter()-construction_started,
                    "integration_seconds": 0., "elapsed_simulation_s": 0.,
                    "stop_reason": "construction_failed", "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(), "pack_state": None}
            result["grouping_metadata"] = group_metadata
            save_trace(output/f"{case['id']}_{count}", result)
            results[count] = result
            if count != 32:
                comparisons[str(count)] = compare(results[32], result,
                    declared["engineering_thresholds_not_standards"],
                    require_cutoff="low_voltage_cutoff_v" in case)
            print(f"    {result['stop_reason']} {result['elapsed_simulation_s']:.1f}s simulated, "
                  f"{result['integration_seconds']:.2f}s compute, error={result['error']}", flush=True)
            if result["error"]:
                break
        assessment["cases"].append({"id": case["id"], "comparisons": comparisons,
            "method_status": {str(k): {field: r[field] for field in (
                "error", "stop_reason", "build_seconds", "integration_seconds", "elapsed_simulation_s")}
                for k, r in results.items()}})
        write_json(output/"assessment.json", assessment)
        if any(r["error"] for r in results.values()):
            break
    complete = len(assessment["cases"]) == len(declared["cases"]) and all(
        set(case["comparisons"]) == {"2", "4", "8"} for case in assessment["cases"])
    passing = [k for k in ("2", "4", "8") if complete and all(
        case["comparisons"][k]["passed"] for case in assessment["cases"])]
    assessment.update(status="completed" if complete else "incomplete_failure",
                      total_wall_seconds=time.perf_counter()-began, passing_group_counts=passing,
                      decision_ko=(f"이번 짧은 수치 비교에서 {', '.join(passing)}개 집단이 사전 기준 통과. 실차·장기 노화는 미검증."
                                   if passing else "이번 비교만으로 채택할 군집 수를 확정할 수 없음. 원인 및 미달 지표 확인 필요."))
    frozen = {"code_sha256": Path(__file__), "engine_sha256": ROOT/"echem/engine.py",
              "shared_engine_sha256": ROOT/"echem/shared_engine.py",
              "coupling_sha256": ROOT/"echem/weighted_parallel.py",
              "candidate_code_sha256": ROOT/"echem/m50t_candidate.py"}
    if declared.get("bol_calibration"):
        frozen["calibrated_builder_sha256"] = ROOT/"echem/m50t_calibrated.py"
    assessment["source_hashes_stable"] = all(digest(path) == declared[key] for key,path in frozen.items())
    if not assessment["source_hashes_stable"]:
        assessment.update(status="source_changed_during_run", passing_group_counts=[],
                          decision_ko="실행 중 소스 변경: 이 결과를 현재 코드의 통과 근거로 사용할 수 없음.")
    write_json(output/"assessment.json", assessment)
    report(output, assessment)
    print(assessment["decision_ko"], flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
