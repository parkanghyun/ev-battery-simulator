"""Isolated DFN versus SPMe numerical screen, never production or history.

Both fresh packs use the SAME calibrated M50T composite parameters, current
sigmoid OCP, mesh, measured population, weighted circuit and lumped thermal
options. Only this tool's child processes replace the hard-coded DFN factory
with PyBaMM.SPMe. Actual model classes and DAE dimensions are recorded. No
checkpoint carrying a misleading DFN engine identifier is exported for SPMe.
Five one-second intervals do not validate a vehicle, cycle, lifetime or RUL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from m50t_benchmark_parallel import (ProcessMeter, configuration, runtime_metadata,
                                     source_manifest as library_sources, stop_tree,
                                     write_json as atomic_write_json, brief)

BACKEND_ENV = "M50T_EXPERIMENTAL_SPMe_BENCHMARK_BACKEND"
CURRENTS = [40., -20., 0., 160., -80.]
_ORIGINAL_WORKER_INITIALIZER = None


def json_primitives(value):
    """Normalize NumPy dimensions/scalars before every atomic result write."""
    if isinstance(value, dict):
        return {str(k): json_primitives(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_primitives(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "tolist"):
        return json_primitives(value.tolist())
    if hasattr(value, "item"):
        return json_primitives(value.item())
    raise TypeError("Unsupported experimental result type: " + type(value).__name__)


def write_json(path, value):
    atomic_write_json(path, json_primitives(value))


def model_receipt(engine):
    model = engine.simulation.model
    built = engine.simulation.built_model
    return dict(actual_model_class=type(model).__module__ + "." + type(model).__name__,
        actual_model_name=str(model.name), options=json_primitives(dict(model.options)),
        dae_dimension=int(built.len_rhs_and_alg), differential_states=int(built.len_rhs),
        algebraic_states=int(built.len_alg),
        termination_events=[event.name for event in built.events
                            if str(event.event_type).endswith("TERMINATION")],
        effective_parameter_sha256=engine._fingerprint["effective_parameter_sha256"])


def benchmark_worker_initializer(common, descriptors):
    """Spawn-safe proof that scratch workers also constructed the right model."""
    import echem.m50t_parallel_worker as worker
    _ORIGINAL_WORKER_INITIALIZER(common, descriptors)
    receipts = [model_receipt(zone.engines[0]) for zone in worker._ZONES.values()]
    worker._RECEIPT["experimental_model_backend"] = os.environ[BACKEND_ENV]
    worker._RECEIPT["actual_model_receipts"] = receipts


def install_experimental_factory(backend):
    global _ORIGINAL_WORKER_INITIALIZER
    import pybamm
    if backend not in ("DFN", "SPMe"):
        raise ValueError("Unknown experimental model backend")
    if backend == "SPMe":
        pybamm.lithium_ion.DFN = pybamm.lithium_ion.SPMe
    import echem.m50t_parallel_worker as worker
    _ORIGINAL_WORKER_INITIALIZER = worker.initialize_zone_worker
    worker.initialize_zone_worker = benchmark_worker_initializer


# multiprocessing spawn executes this module before unpickling the worker
# initializer. The marker exists only in isolated benchmark process trees.
if os.environ.get(BACKEND_ENV):
    install_experimental_factory(os.environ[BACKEND_ENV])


def sources():
    files = library_sources()
    files[SCRIPT.relative_to(ROOT).as_posix()] = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    return files


def endpoint_guard_receipt(pack, state):
    """Check all representative endpoint margins in addition to solver events."""
    import numpy as np
    values = [state[k] for k in ("time_s", "pack_voltage_v", "pack_current_a",
              "soc_reference_pct", "cumulative_charge_ah", "cumulative_discharge_ah")]
    cells = state["cells"]
    values.extend(c[k] for c in cells for k in ("voltage_v", "current_a", "temperature_c", "soc_pct"))
    first = pack.engines[0]
    low = float(first.parameter_values["Lower voltage cut-off [V]"])
    high = float(first.parameter_values["Upper voltage cut-off [V]"])
    vmin, vmax = min(c["voltage_v"] for c in cells), max(c["voltage_v"] for c in cells)
    max_current = max(abs(c["current_a"]) for c in cells)
    receipt = dict(all_reported_values_finite=bool(np.isfinite(values).all()),
        cell_voltage_lower_margin_v=vmin-low, cell_voltage_upper_margin_v=high-vmax,
        cell_current_bound_margin_a=pack.current_bound-max_current,
        accepted_clock_matches=abs(state["time_s"]-pack.time_s) <= 1e-9,
        scope="all representative endpoints; native solver termination guards retained, not an unsafe-input test")
    receipt["passed"] = (receipt["all_reported_values_finite"] and receipt["accepted_clock_matches"]
        and min(receipt[k] for k in ("cell_voltage_lower_margin_v", "cell_voltage_upper_margin_v",
                                    "cell_current_bound_margin_a")) >= -1e-7)
    if not receipt["passed"]:
        raise RuntimeError("Experimental accepted endpoint violated a physical guard: " + str(receipt))
    return receipt


def initial_algebraic_receipt(pack):
    """A finite voltage is insufficient proof of a consistent DAE t=0 state."""
    import numpy as np
    maxima=[]
    for engine in pack.engines:
        model=engine.simulation.built_model
        accepted=engine._accepted_solution
        y=np.asarray(accepted.all_ys[-1],dtype=float)[:,-1:]
        residual=np.asarray(model.concatenated_algebraic.evaluate(
            float(accepted.t[-1]),y=y,inputs=engine._inputs),dtype=float).reshape(-1)
        maxima.append(float(np.max(np.abs(residual))) if residual.size else 0.)
    worst=max(maxima,default=0.)
    return dict(checked_representatives=len(maxima),maximum_algebraic_residual_inf=worst,
        residual_limit=1e-5,passed=bool(np.isfinite(maxima).all() and worst<=1e-5),
        scope="processed algebraic equations at accepted t=0; no settling interval or state advance")


def run_child(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    out = Path(spec["output"])
    started = time.perf_counter()
    pack = None
    result = dict(status="starting", backend=spec["backend"], config=spec["config"], steps=[],
        experimental_only=True, production_model_changed=False, raw_input_or_history_written=False,
        fresh_independent_initialization=True, full_internal_DAE_vectors_compared=False,
        factory_override=("tool-only DFN factory replaced with pybamm.lithium_ion.SPMe"
                          if spec["backend"] == "SPMe" else "unchanged PyBaMM DFN factory"),
        inherited_DFN_class_or_metadata_names_are_not_model_identity=True)
    write_json(out / "result.json", result)

    def interrupted(signum, frame):
        raise TimeoutError("Bounded experimental run stopped; no production history touched")

    signal.signal(signal.SIGINT, interrupted)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, interrupted)
    try:
        if sources() != spec["sources"]:
            raise RuntimeError("Frozen source hashes changed before construction")
        from echem.m50t_pack import M50TPack
        construct = time.perf_counter()
        pack = M50TPack(spec["config"], progress=lambda s: print(s, flush=True))
        result["construction_wall_seconds"] = time.perf_counter()-construct
        result["parameter_identity"] = pack._metadata["parameter_identity"]
        result["mapping_sha256"] = pack.mapping_sha256
        result["representative_capacity_ah"] = [e.nominal_capacity_ah for e in pack.engines]
        result["model_receipts"] = [model_receipt(e) for e in pack.engines]
        expected = spec["backend"]
        if any(not r["actual_model_class"].endswith("." + expected) for r in result["model_receipts"]):
            raise RuntimeError("Factory override did not construct the requested actual model class")
        result["initial_state"] = brief(pack.state)
        result["initial_guards"] = endpoint_guard_receipt(pack, pack.state)
        result["initial_algebraic_consistency"] = initial_algebraic_receipt(pack)
        write_json(out / "result.json", result)
        if not result["initial_algebraic_consistency"]["passed"]:
            raise RuntimeError("Experimental factory override has an inconsistent initial DAE state; not drop-in model support")
        result["status"] = "running"
        write_json(out / "result.json", result)
        for index, current in enumerate(spec["currents_a"]):
            tick = time.perf_counter()
            state = pack.step_current(1., current, spec["ambient_c"])
            elapsed = time.perf_counter()-tick
            row = dict(step_index=index+1, dt_s=1., requested_current_a=current,
                wall_seconds=elapsed, mean_voltage_v=pack.mean_voltage_v, state=brief(state),
                endpoint_guards=endpoint_guard_receipt(pack, state))
            for key in ("max_kcl_residual_a", "max_common_voltage_residual_v", "preview_integrations",
                        "iterations", "parallel_timing", "mean_heat_to_boundary_w_by_engine",
                        "mean_heat_to_boundary_w_total"):
                if key in state:
                    row[key] = state[key]
            result["steps"].append(row)
            write_json(out / "result.json", result)
        result["integration_wall_seconds"] = sum(s["wall_seconds"] for s in result["steps"])
        result["warm_transition_wall_seconds"] = sum(s["wall_seconds"] for s in result["steps"][1:])
        result["first_step_wall_seconds"] = result["steps"][0]["wall_seconds"]
        result["execution_policy"] = pack.execution_policy
        result["worker_model_receipts"] = pack._pool.receipts if pack._pool is not None else []
        for receipt in result["worker_model_receipts"]:
            if (receipt.get("experimental_model_backend") != expected or
                any(not r["actual_model_class"].endswith("." + expected)
                    for r in receipt.get("actual_model_receipts", []))):
                raise RuntimeError("Spawned worker constructed a different model backend")
        result["status"] = "completed"
    except BaseException as error:
        result["status"] = "deadline" if isinstance(error, TimeoutError) else "failed"
        result["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    finally:
        if pack is not None:
            try:
                pack.close(terminate=result["status"] != "completed")
            except BaseException as error:
                result["close_error"] = str(error)
                result["status"] = "failed"
        result["total_child_wall_seconds"] = time.perf_counter()-started
        result["source_hashes_unchanged"] = sources() == spec["sources"]
        if not result["source_hashes_unchanged"]:
            result["status"] = "source_changed"
        write_json(out / "result.json", result)
    return 0 if result["status"] == "completed" else 1


def run_variant(out, backend, config, frozen, args):
    out.mkdir()
    spec = dict(output=str(out), backend=backend, config=config, sources=frozen,
                currents_a=CURRENTS, ambient_c=args.temperature)
    write_json(out / "run_spec.json", spec)
    env = os.environ.copy()
    env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")})
    env.update(PYTHONUNBUFFERED="1", **{BACKEND_ENV: backend})
    options = dict(start_new_session=True) if os.name == "posix" else dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    started = time.perf_counter()
    expired = forced = False
    with (out / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(SCRIPT), "--child", str(out / "run_spec.json")],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, **options)
        meter = ProcessMeter(process.pid)
        try:
            while process.poll() is None:
                meter.sample()
                elapsed = time.perf_counter()-started
                if elapsed >= args.max_wall_seconds-10.:
                    expired = True
                    stop_tree(process)
                    try:
                        process.wait(timeout=max(.1, args.max_wall_seconds-elapsed))
                    except subprocess.TimeoutExpired:
                        forced = True
                        stop_tree(process, force=True)
                        process.wait(timeout=5.)
                    break
                time.sleep(.1)
        except BaseException:
            stop_tree(process, force=True)
            process.wait(timeout=5.)
            raise
        meter.sample()
    wall = time.perf_counter()-started
    measurement = dict(wall_seconds=wall, returncode=process.returncode, deadline_reached=expired,
                       process_tree_force_killed=forced, max_wall_seconds=args.max_wall_seconds, **meter.result(wall))
    write_json(out / "host_measurement.json", measurement)
    path = out / "result.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(status="deadline" if expired else "failed_before_result")
    return dict(backend=backend, measurement=measurement, result=result)


def compare(reference, candidate):
    a, b = reference["result"], candidate["result"]
    if a["mapping_sha256"] != b["mapping_sha256"] or a["representative_capacity_ah"] != b["representative_capacity_ah"]:
        raise ValueError("The two fresh population configurations differ")
    if a["parameter_identity"] != b["parameter_identity"]:
        raise ValueError("The two calibrated parameter identities differ")
    if [r["options"] for r in a["model_receipts"]] != [r["options"] for r in b["model_receipts"]]:
        raise ValueError("DFN and SPMe model options differ")
    if [r["effective_parameter_sha256"] for r in a["model_receipts"]] != [r["effective_parameter_sha256"] for r in b["model_receipts"]]:
        raise ValueError("Effective per-cell parameters differ")
    maxima = {k: 0. for k in ("pack_voltage_abs_v", "pack_voltage_relative", "pack_current_abs_a", "soc_abs_pp",
        "temperature_abs_c", "cell_voltage_abs_v", "cell_current_abs_a", "cell_soc_abs_pp", "cell_temperature_abs_c",
        "cell_voltage_min_abs_v", "cell_voltage_max_abs_v", "charge_abs_ah", "discharge_abs_ah", "kcl_residual_a",
        "common_voltage_residual_v", "heat_per_engine_abs_j")}
    totals = {name: [0., 0.] for name in ("net_electrical_j", "discharge_electrical_j", "charge_electrical_j", "boundary_heat_j")}
    peak = max(abs(c["current_a"]) for s in a["steps"] for c in s["state"]["cells"])
    for sa, sb in zip(a["steps"], b["steps"], strict=True):
        x, y = sa["state"], sb["state"]
        if x["time_s"] != y["time_s"] or sa["requested_current_a"] != sb["requested_current_a"]:
            raise ValueError("Protocol endpoints differ")
        def update(name, value): maxima[name] = max(maxima[name], abs(value))
        update("pack_voltage_abs_v", x["pack_voltage_v"]-y["pack_voltage_v"])
        update("pack_voltage_relative", (x["pack_voltage_v"]-y["pack_voltage_v"])/max(abs(x["pack_voltage_v"]), 1e-12))
        for name, key in (("pack_current_abs_a", "pack_current_a"), ("soc_abs_pp", "soc_reference_pct"),
                          ("charge_abs_ah", "cumulative_charge_ah"), ("discharge_abs_ah", "cumulative_discharge_ah")):
            update(name, x[key]-y[key])
        for cx, cy in zip(x["cells"], y["cells"], strict=True):
            for name, key in (("cell_voltage_abs_v", "voltage_v"), ("cell_current_abs_a", "current_a"),
                              ("cell_soc_abs_pp", "soc_pct"), ("cell_temperature_abs_c", "temperature_c")):
                update(name, cx[key]-cy[key])
        for op, name in ((min, "cell_voltage_min_abs_v"), (max, "cell_voltage_max_abs_v")):
            update(name, op(c["voltage_v"] for c in x["cells"])-op(c["voltage_v"] for c in y["cells"]))
        for key in ("physical_cell_temperature_min_c", "physical_cell_temperature_max_c"):
            update("temperature_abs_c", x[key]-y[key])
        for hx, hy in zip(sa["mean_heat_to_boundary_w_by_engine"], sb["mean_heat_to_boundary_w_by_engine"], strict=True):
            update("heat_per_engine_abs_j", (hx-hy)*sa["dt_s"])
        for j, row in enumerate((sa, sb)):
            energy = row["mean_voltage_v"]*row["requested_current_a"]*row["dt_s"]
            totals["net_electrical_j"][j] += energy
            totals["discharge_electrical_j"][j] += max(energy, 0.)
            totals["charge_electrical_j"][j] += max(-energy, 0.)
            totals["boundary_heat_j"][j] += row["mean_heat_to_boundary_w_total"]*row["dt_s"]
            update("kcl_residual_a", row["max_kcl_residual_a"])
            update("common_voltage_residual_v", row["max_common_voltage_residual_v"])
    maxima["cell_current_relative_peak"] = maxima["cell_current_abs_a"]/max(peak, 1e-12)
    for name, pair in totals.items():
        maxima[name + "_absolute_error"] = abs(pair[0]-pair[1])
        maxima[name + "_relative_error"] = abs(pair[0]-pair[1])/max(abs(pair[0]), 1e-9)
    maxima["initial_pack_voltage_relative"]=abs(a["initial_state"]["pack_voltage_v"]-b["initial_state"]["pack_voltage_v"])/max(abs(a["initial_state"]["pack_voltage_v"]),1e-12)
    maxima["initial_cell_voltage_abs_v"]=max(abs(x["voltage_v"]-y["voltage_v"])
        for x,y in zip(a["initial_state"]["cells"],b["initial_state"]["cells"],strict=True))
    maxima["initial_cell_soc_abs_pp"]=max(abs(x["soc_pct"]-y["soc_pct"])
        for x,y in zip(a["initial_state"]["cells"],b["initial_state"]["cells"],strict=True))
    maxima["initial_cell_temperature_abs_c"]=max(abs(x["temperature_c"]-y["temperature_c"])
        for x,y in zip(a["initial_state"]["cells"],b["initial_state"]["cells"],strict=True))
    limits = dict(initial_pack_voltage_relative=.005,initial_cell_voltage_abs_v=.02,
        initial_cell_soc_abs_pp=.5,initial_cell_temperature_abs_c=1.,
        pack_voltage_relative=.005, soc_abs_pp=.5, temperature_abs_c=1., cell_voltage_abs_v=.02,
        cell_current_relative_peak=.05, cell_soc_abs_pp=.5, cell_temperature_abs_c=1.,
        discharge_electrical_j_relative_error=.01, charge_electrical_j_relative_error=.01,
        pack_current_abs_a=1e-6, charge_abs_ah=1e-9, discharge_abs_ah=1e-9,
        kcl_residual_a=1e-5, common_voltage_residual_v=1e-4)
    return dict(screen_passed=all(maxima[k] <= bound for k, bound in limits.items()), max_errors=maxima,
        screening_limits=limits, integrated_totals=totals,
        same_cell_population_and_calibrated_parameters=True, same_options=True,
        initial_pack_voltage_abs_v=abs(a["initial_state"]["pack_voltage_v"]-b["initial_state"]["pack_voltage_v"]),
        all_endpoint_guards_passed=all(s["endpoint_guards"]["passed"] for r in (a, b) for s in r["steps"]),
        integration_speedup=a["integration_wall_seconds"]/b["integration_wall_seconds"],
        warm_transition_speedup=a["warm_transition_wall_seconds"]/b["warm_transition_wall_seconds"],
        total_process_speedup=reference["measurement"]["wall_seconds"]/candidate["measurement"]["wall_seconds"],
        energy_basis="sum(pack.mean_voltage_v * held signed I * dt); existing pack uses endpoint held-current voltage quadrature",
        heat_basis="interval-integrated cell-to-boundary heat; not total generated electrochemical heat",
        conclusion="Five-second fresh-state screen only: not accumulated diffusion, cold/high-SOC, charge cutoff, cycle or lifetime validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child")
    parser.add_argument("--output")
    parser.add_argument("--full", action="store_true", help="Preserve all108 series groups, 864 independent representatives")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-wall-seconds", type=float, default=180.)
    parser.add_argument("--temperature", type=float, default=25.)
    parser.add_argument("--temperature-spread", type=float, default=0.)
    parser.add_argument("--soc", type=float, default=60.)
    parser.add_argument("--compile-solver", choices=("auto", "true", "false"), default="auto")
    args = parser.parse_args()
    if args.child:
        return run_child(args.child)
    if not args.output:
        parser.error("--output is required")
    if not 20 <= args.max_wall_seconds <= 180:
        parser.error("Each backend wall limit must be20..180s")
    if not 0 <= args.temperature_spread <= 5 or not -20 <= args.temperature <= 45 or not 5 <= args.soc <= 95:
        parser.error("Supported screen range: spread0..5C, temperature-20..45C, SOC5..95%")
    workers = args.workers if args.workers is not None else (8 if args.full else 1)
    if not 1 <= workers <= 32:
        parser.error("Workers must be1..32")
    base = configuration(True) if args.full else dict(configuration(True), series=1, modules=1, series_zones=1)
    base.update(parallel_workers=workers, native_batch=True, initial_temperature_c=args.temperature,
        initial_temperature_spread_c=args.temperature_spread, initial_soc_pct=args.soc,
        compile_solver={"auto": "auto", "true": True, "false": False}[args.compile_solver])
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = sources()
    write_json(out / "protocol.json", dict(config=base, currents_a=CURRENTS, dt_s=[1.]*len(CURRENTS),
        backends=["DFN", "SPMe"], runtime=runtime_metadata(), sources=frozen,
        scope="isolated five-second factory-override experiment; no production/history/raw CSV/checkpoint changes",
        factory_override_is_not_production_SPMe_support=True,
        no_internal_DAE_vector_comparison=True, no_cycle_or_real_vehicle_accuracy_claim=True))
    runs = []
    for backend in ("DFN", "SPMe"):
        if sources() != frozen:
            raise RuntimeError("Frozen source hashes changed between isolated variants")
        run = run_variant(out / backend.lower(), backend, base, frozen, args)
        runs.append(run)
        print(json.dumps(dict(backend=backend, status=run["result"]["status"],
            wall_s=run["measurement"]["wall_seconds"], integration_s=run["result"].get("integration_wall_seconds"))), flush=True)
    completed = all(r["result"]["status"] == "completed" for r in runs)
    assessment = dict(status="completed" if completed else "incomplete", source_hashes_unchanged=sources() == frozen,
        comparison=compare(*runs) if completed else None,
        runs=[dict(backend=r["backend"], measurement=r["measurement"], status=r["result"]["status"],
            integration_s=r["result"].get("integration_wall_seconds"),
            model_receipts=r["result"].get("model_receipts", [])[:1], error=r["result"].get("error")) for r in runs])
    write_json(out / "assessment.json", assessment)
    print(json.dumps(assessment), flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
