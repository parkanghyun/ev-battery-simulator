"""Bounded VM/AOT experiment: the same measured M50T1S32P/8-DFN group.

No production configuration or histories are opened. Each backend constructs its
own fresh states; foreign checkpoints are never restored. The only declared
fingerprint exclusions are compile and its derived shared-graph hash.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT / "tools"))
from m50t_benchmark_parallel import numeric_comparison, ProcessMeter, stop_tree, write_json

EXCLUDED = ["fingerprint.solver_settings.options.compile",
            "fingerprint.shared_graph_sha256 (derived from compile-inclusive prototype)",
            "checkpoint payload_sha256/fingerprint_sha256 (derived seals)",
            "aggregate solve_seconds and iteration diagnostics (retained separately)"]


def sources():
    paths = list((ROOT / "echem").glob("*.py"))
    paths += list((ROOT / "calibration").glob("m50t_*.json"))
    paths += [p for p in (ROOT / "datasets/m50t_parallel/source").glob("*") if p.is_file()]
    paths += [SCRIPT, ROOT / "tools/m50t_benchmark_parallel.py"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def normalize_fingerprint(value):
    value = copy.deepcopy(value)
    value["solver_settings"]["options"].pop("compile", None)
    value.pop("shared_graph_sha256", None)
    return value


def capture(engines):
    result = []
    for engine in engines:
        cp = engine.checkpoint()
        cp.pop("payload_sha256", None)
        cp.pop("fingerprint_sha256", None)
        cp["fingerprint"] = normalize_fingerprint(cp["fingerprint"])
        result.append(cp)
    return result


def child(backend, out):
    started = time.perf_counter()
    result = dict(status="starting", backend=backend, steps=[])
    try:
        sys.path.insert(0, str(ROOT))
        from echem.m50t_calibrated import build_calibrated_candidate
        from echem.m50t_candidate import MESH, OPTIONS
        from echem.m50t_population import measured_population, group_population, representatives
        from echem.shared_engine import SharedDFNTemplate
        from echem.weighted_parallel import WeightedParallelPack
        cohort_path = ROOT / "datasets/m50t_parallel/source/cohort.json"
        cohort = json.loads(cohort_path.read_text())
        provenance = cohort["source"]
        assert hashlib.sha256((cohort_path.parent / provenance["provenance_file"]).read_bytes()).hexdigest() == provenance["provenance_sha256"]
        physical = measured_population(cohort, 32, 2026, 25., 0.)
        members = group_population(physical, 8)
        reps = representatives(physical, members)
        parameters, identity = build_calibrated_candidate(ROOT / "calibration/m50t_initial_state.json")
        build_started = time.perf_counter()
        template = SharedDFNTemplate(parameters, identity=identity, options=OPTIONS,
            mesh=MESH, empirical_aging=True, initial_soc=.6, initial_temperature_c=25.,
            initial_capacity_retention=1., thermal_boundary_conductance_w_k=None,
            solver_settings={"options": {"num_threads": 1, "compile": backend == "aot"}})
        root_function = template.prototype.simulation.solver._setup["rootfn_casadi"]
        result["actual_root_function_class"] = root_function.class_name()
        result["aot_native_verified"] = root_function.class_name() == "External"
        if backend == "aot" and not result["aot_native_verified"]:
            raise RuntimeError("AOT silently fell back to VM; native comparison is invalid")
        engines = [template.create_cell(capacity_scale=r["capacity_scale"]) for r in reps]
        zone = WeightedParallelPack(engines, [len(g) for g in members], max_abs_cell_current_a=12.)
        result["construction_including_compile_s"] = time.perf_counter() - build_started
        result["original_fingerprints"] = [copy.deepcopy(e._fingerprint) for e in engines]
        result["initial_cells"] = capture(engines)
        result["representatives"] = reps
        result["memberships"] = members
        result["status"] = "running"
        write_json(out / "result.json", result)
        for current in (40., -20., 0.):
            before = time.perf_counter()
            aggregate = zone.step_current(1., current, 25., capacity_retention=1.,
                extra_resistance_ohm=[r["extra_resistance_ohm"] for r in reps])
            wall = time.perf_counter() - before
            diagnostics = {k: aggregate.pop(k) for k in (
                "iterations", "preview_integrations", "kcl_residual_a", "common_voltage_residual_v",
                "slope_refreshes", "line_search_trials", "solver_policy", "max_iterations", "solve_seconds") if k in aggregate}
            result["steps"].append(dict(requested_current_a=current, wall_s=wall,
                aggregate=aggregate, diagnostics=diagnostics, cells=capture(engines)))
            write_json(out / "result.json", result)
        result["integration_s"] = sum(s["wall_s"] for s in result["steps"])
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
    result["total_child_s"] = time.perf_counter() - started
    write_json(out / "result.json", result)
    return 0 if result["status"] == "completed" else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--max-wall-seconds", type=float, default=180.)
    p.add_argument("--child", choices=("vm", "aot"))
    args = p.parse_args()
    out = Path(args.output).resolve()
    if args.child:
        return child(args.child, out)
    if not 1 <= args.max_wall_seconds <= 180:
        p.error("Wall budget per backend must be1..180seconds")
    out.mkdir(parents=True, exist_ok=False)
    frozen = sources()
    versions = {name: importlib.metadata.version(name) for name in ("pybamm", "pybammsolvers", "casadi", "numpy")}
    write_json(out / "protocol.json", dict(physical="one exact M50TPack zone:1S32P/8DFNs",
        seed=2026, initial_soc=.6, temperature_c=25., currents_a=[40., -20., 0.], dt_s=1.,
        versions=versions, sources=frozen, excluded_from_numeric_comparison=EXCLUDED,
        scope="SHORT backend experiment, not production deployment, pack scaling, or cycle validation"))
    runs = []
    for backend in ("vm", "aot"):
        assert sources() == frozen, "Sources changed before backend comparison"
        directory = out / backend
        directory.mkdir()
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1",
            PYBAMM_CASADI_AOT_CACHE=str(out / "server_local_native_cache"))
        popen = {"start_new_session": True} if os.name == "posix" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        started = time.perf_counter()
        with (directory / "console.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, str(SCRIPT), "--child", backend,
                "--output", str(directory)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, **popen)
            meter = ProcessMeter(proc.pid)
            timed_out = False
            try:
                while proc.poll() is None:
                    meter.sample()
                    if time.perf_counter() - started >= args.max_wall_seconds:
                        timed_out = True
                        stop_tree(proc, force=True)
                        proc.wait(timeout=10)
                        break
                    time.sleep(.1)
            except BaseException:
                stop_tree(proc, force=True)
                proc.wait(timeout=10)
                raise
            meter.sample()
        elapsed = time.perf_counter() - started
        measurement = dict(variant=backend, wall_s=elapsed, returncode=proc.returncode,
            timed_out=timed_out, **meter.result(elapsed))
        write_json(directory / "host_measurement.json", measurement)
        result_path = directory / "result.json"
        value = json.loads(result_path.read_text()) if result_path.exists() else dict(status="failed_before_result")
        runs.append(dict(measurement=measurement, result=value))
        print(json.dumps(dict(backend=backend, status=value["status"], wall_s=elapsed)), flush=True)
        if timed_out or value["status"] != "completed":
            break
    assessment = dict(status="incomplete_or_failed", sources_unchanged=sources() == frozen,
        excluded_from_numeric_comparison=EXCLUDED, measurements=[r["measurement"] for r in runs])
    if len(runs) == 2 and all(r["result"]["status"] == "completed" for r in runs):
        a, b = [r["result"] for r in runs]
        def numeric(v):
            return dict(initial_cells=v["initial_cells"], representatives=v["representatives"],
                memberships=v["memberships"], steps=[{k: s[k] for k in ("requested_current_a", "aggregate", "cells")} for s in v["steps"]])
        comparison = numeric_comparison(numeric(a), numeric(b))
        assessment.update(comparison=comparison, native_verified=b["aot_native_verified"],
            vm_integration_s=a["integration_s"], aot_integration_s=b["integration_s"],
            integration_speedup=a["integration_s"] / b["integration_s"],
            vm_build_s=a["construction_including_compile_s"], aot_build_s=b["construction_including_compile_s"],
            status="passed" if comparison["passed"] and b["aot_native_verified"] and assessment["sources_unchanged"] else "failed")
    write_json(out / "assessment.json", assessment)
    print(json.dumps(assessment), flush=True)
    return 0 if assessment["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
