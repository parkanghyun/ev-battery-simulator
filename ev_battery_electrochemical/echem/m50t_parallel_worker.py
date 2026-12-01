"""Spawned, persistent M50T zone workers with numeric transactional messages.

The parent owns every accepted state. Workers are scratch evaluators: each
request first replaces *all* assigned cells with the supplied accepted y/yp,
then runs the unchanged weighted circuit solver. Live PyBaMM/CasADi objects
never cross the process boundary. A process owns a fixed chunk of zones.
"""
from __future__ import annotations

import copy
import math
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pybamm

from .checkpoint import content_hash, finite_json
from .engine import AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT, StepRejectedError
from .m50t_calibrated import build_calibrated_candidate
from .m50t_candidate import OPTIONS
from .m50t_execution import activate_compile_policy, verify_template_backend
from .shared_engine import SharedDFNTemplate
from .weighted_parallel import WeightedParallelPack
from .m50t_rom_coupling import ROMAssistedParallelPack

PROTOCOL_VERSION = 1
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
_SPAWN_ENV_LOCK = threading.Lock()
_ZONES = {}
_CELL_HASHES = {}
_RECEIPT = None
_THREAD_LIMITER = None


class WorkerPhysicsRejected(StepRejectedError):
    """A completed worker trial rejected physics; the pool remains reusable."""


class WorkerProtocolError(RuntimeError):
    """Malformed state, wrong model, or an unexpected worker failure."""


def _number(value, label):
    if isinstance(value, (bool, str, bytes)):
        raise WorkerProtocolError(label + " must be finite numeric data")
    result = float(value)
    if not math.isfinite(result):
        raise WorkerProtocolError(label + " must be finite")
    return result


def export_cell(engine, fingerprint):
    solution = engine._accepted_solution
    return dict(fingerprint=fingerprint, time_s=float(solution.t[-1]),
        y=np.asarray(solution.all_ys[-1], dtype=float)[:, -1].copy(),
        yp=np.asarray(solution.all_yps[-1], dtype=float)[:, -1].copy(),
        inputs=copy.deepcopy(engine._inputs), counters=copy.deepcopy(engine._counters))


def prepare_cell(engine, payload, fingerprint):
    """Validate a numeric state and build a candidate without accepting it."""
    if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
        raise WorkerProtocolError("Worker cell model fingerprint differs")
    timestamp = _number(payload["time_s"], "cell time")
    if timestamp < 0:
        raise WorkerProtocolError("Worker cell time must be nonnegative")
    size = engine.simulation.built_model.len_rhs_and_alg
    y, yp = np.asarray(payload["y"], dtype=float), np.asarray(payload["yp"], dtype=float)
    if y.shape != (size,) or yp.shape != (size,) or not np.isfinite(y).all() or not np.isfinite(yp).all():
        raise WorkerProtocolError("Worker cell DAE state/derivative is incomplete or nonfinite")
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(engine._inputs):
        raise WorkerProtocolError("Worker cell input names differ")
    inputs = {k:_number(v, "cell input " + k) for k,v in sorted(inputs.items())}
    counters = copy.deepcopy(payload.get("counters"))
    if not isinstance(counters, dict) or set(counters) != set(engine._counters):
        raise WorkerProtocolError("Worker cell counters are incomplete")
    if type(counters["accepted_steps"]) is not int or counters["accepted_steps"] < 0:
        raise WorkerProtocolError("Worker accepted steps must be a nonnegative integer")
    for name in set(counters)-{"accepted_steps"}:
        counters[name] = _number(counters[name], "cell counter " + name)
    if any(counters[name] < 0 for name in ("discharge_ah", "charge_ah", "throughput_ah")):
        raise WorkerProtocolError("Worker cumulative Ah must be nonnegative")
    if (not math.isclose(counters["net_discharge_ah"], counters["discharge_ah"]-counters["charge_ah"], rel_tol=1e-12, abs_tol=1e-12)
            or not math.isclose(counters["throughput_ah"], counters["discharge_ah"]+counters["charge_ah"], rel_tol=1e-12, abs_tol=1e-12)):
        raise WorkerProtocolError("Worker Ah counters disagree")
    solution = pybamm.Solution([np.array([timestamp])], [y[:,None].copy()],
        engine.simulation.built_model, inputs, all_yps=[yp[:,None].copy()])
    engine._assert_solution(solution)
    return dict(owner=engine, start=engine._accepted_solution, solution=solution,
                inputs=inputs, counters=counters)


def export_zone(zone, fingerprints):
    return dict(time_s=zone.time_s, current_a=zone.current_a, charge_ah=zone.charge_ah,
        discharge_ah=zone.discharge_ah, accepted_steps=zone.accepted_steps,
        currents=zone._last_currents.copy(), diagnostics=copy.deepcopy(zone.last_diagnostics),
        cells=[export_cell(e,f) for e,f in zip(zone.engines,fingerprints)])


def prepare_zone(zone, payload, fingerprints):
    """Stage and validate all cell states and zone counters before a commit."""
    if not isinstance(payload, dict) or len(payload.get("cells", [])) != len(zone.engines):
        raise WorkerProtocolError("Worker zone cells are incomplete")
    candidates = [prepare_cell(e,p,f) for e,p,f in zip(zone.engines,payload["cells"],fingerprints)]
    scalars = {name:_number(payload[name], "zone " + name)
               for name in ("time_s", "current_a", "charge_ah", "discharge_ah")}
    steps = payload["accepted_steps"]
    if type(steps) is not int or steps < 0 or any(scalars[k] < 0 for k in ("time_s","charge_ah","discharge_ah")):
        raise WorkerProtocolError("Worker zone counters are invalid")
    currents = np.asarray(payload["currents"], dtype=float)
    if currents.shape != (len(zone.engines),) or not np.isfinite(currents).all():
        raise WorkerProtocolError("Worker zone current vector is incomplete")
    if abs(float(zone.weights @ currents)-scalars["current_a"]) > zone.current_tolerance_a:
        raise WorkerProtocolError("Worker zone currents violate weighted KCL")
    for candidate, current in zip(candidates, currents):
        if (abs(float(candidate["solution"].t[-1])-scalars["time_s"]) > 1e-7
                or not math.isclose(candidate["inputs"][CURRENT_INPUT], float(current), rel_tol=0, abs_tol=1e-10)):
            raise WorkerProtocolError("Worker cell/zone clock or current disagrees")
    diagnostics = copy.deepcopy(payload["diagnostics"])
    finite_json(diagnostics)
    return dict(candidates=candidates, scalars=scalars, accepted_steps=steps,
                currents=currents.copy(), diagnostics=diagnostics)


def commit_zone(zone, staged):
    for engine, candidate in zip(zone.engines, staged["candidates"]):
        engine.commit_preview(candidate)
    for name, value in staged["scalars"].items():
        setattr(zone, name, value)
    zone.accepted_steps = staged["accepted_steps"]
    zone._last_currents = staged["currents"].copy()
    zone.last_diagnostics = copy.deepcopy(staged["diagnostics"])


def initialize_zone_worker(common, descriptors):
    global _ZONES, _CELL_HASHES, _RECEIPT, _THREAD_LIMITER
    started = time.perf_counter()
    compile_policy=common["compile_policy"]
    activate_compile_policy(compile_policy)
    if any(os.environ.get(name) != "1" for name in THREAD_ENV):
        raise WorkerProtocolError("Child thread limits were not inherited before native imports")
    # A second limit covers a native runtime that ignores its environment hint.
    try:
        from threadpoolctl import threadpool_limits, threadpool_info
        _THREAD_LIMITER = threadpool_limits(limits=1)
        native = threadpool_info()
        if any(pool["num_threads"] != 1 for pool in native):
            raise WorkerProtocolError("Worker native thread limit was not applied")
    except ImportError:
        native = []
    parameters, identity = build_calibrated_candidate(common["calibration_path"])
    _ZONES, _CELL_HASHES = {}, {}
    templates = {}
    template_backends=[]
    for descriptor in descriptors:
        engines = []
        for cell in descriptor["cells"]:
            key = (cell["initial_soc"], cell["initial_temperature_c"], common["initial_capacity_retention"])
            if key not in templates:
                templates[key] = SharedDFNTemplate(parameters, identity=identity, options=OPTIONS,
                    mesh=common["mesh"], empirical_aging=True, initial_soc=key[0],
                    initial_temperature_c=key[1], initial_capacity_retention=key[2],
                    thermal_boundary_conductance_w_k=common["thermal_conductance"],
                    solver_settings={"options":{"num_threads":1,"compile":compile_policy["compile_solver"]}})
                template_backends.append(verify_template_backend(templates[key],compile_policy))
            engine = templates[key].create_cell(capacity_scale=cell["capacity_scale"])
            if content_hash(engine._fingerprint) != cell["fingerprint"]:
                raise WorkerProtocolError("Worker graph/parameters differ from the parent cell")
            engines.append(engine)
        index = descriptor["zone_id"]
        zone_class=ROMAssistedParallelPack if common.get("rom_current_predictor",False) else WeightedParallelPack
        seed_options=({"prediction_policy":common.get("current_seed_policy","near_zero_expensive")}
                       if common.get("rom_current_predictor",False) else {})
        _ZONES[index] = zone_class(engines, descriptor["weights"], **descriptor["circuit_options"],**seed_options)
        _CELL_HASHES[index] = [c["fingerprint"] for c in descriptor["cells"]]
    _RECEIPT = dict(pid=os.getpid(), zone_ids=list(_ZONES),
        ROM_current_seed_requested=common.get("rom_current_predictor",False),
        current_seed_policy=common.get("current_seed_policy","near_zero_expensive"),
        zone_coupling_classes=[type(zone).__name__ for zone in _ZONES.values()],
        setup_seconds=time.perf_counter()-started, thread_environment={k:os.environ[k] for k in THREAD_ENV},
        native_threads=[dict(internal_api=p.get("internal_api"), num_threads=p["num_threads"]) for p in native],
        compile_solver=compile_policy["compile_solver"],native_cache_directory=compile_policy["cache_directory"],
        template_backends=template_backends)


def worker_ready():
    return copy.deepcopy(_RECEIPT)


def execute_zone_chunk(request_id, jobs):
    """Complete a trial or return a physics rejection; do not own acceptance."""
    started = time.perf_counter()
    if [job["zone_id"] for job in jobs] != list(_ZONES):
        raise WorkerProtocolError("Worker received a different zone chunk")
    # Always overwrite every scratch state, including after a previous partial
    # chunk rejected. No worker-local history is trusted as the next start.
    staged = [prepare_zone(_ZONES[j["zone_id"]], j["accepted"], _CELL_HASHES[j["zone_id"]]) for j in jobs]
    for job, state in zip(jobs, staged):
        commit_zone(_ZONES[job["zone_id"]], state)
    results = []
    try:
        for job in jobs:
            zone_id = job["zone_id"]
            zone = _ZONES[zone_id]
            result = zone.step_current(job["dt"], job["current_a"], job["ambient_c"],
                capacity_retention=job["capacity_retention"], extra_resistance_ohm=job["extra_resistance_ohm"],
                boundary_temperatures_c=job["boundary_temperatures_c"])
            results.append(dict(zone_id=zone_id, accepted=export_zone(zone, _CELL_HASHES[zone_id]),
                diagnostics=copy.deepcopy(zone.last_diagnostics),
                mean_heat_to_boundary_w_by_engine=result["mean_heat_to_boundary_w_by_engine"]))
    except (StepRejectedError, ValueError) as error:
        return dict(protocol=PROTOCOL_VERSION, request_id=request_id, status="rejected",
            error_type=type(error).__name__, error=str(error), zone_id=job["zone_id"],
            compute_seconds=time.perf_counter()-started, pid=os.getpid())
    return dict(protocol=PROTOCOL_VERSION, request_id=request_id, status="completed", zones=results,
                compute_seconds=time.perf_counter()-started, pid=os.getpid())


class M50TProcessPool:
    """Fixed chunk affinity without mutable native solvers crossing processes."""
    def __init__(self, common, descriptor_chunks):
        self.actual_workers = len(descriptor_chunks)
        self.closed = False
        self._executors = []
        self.receipts = []
        context = multiprocessing.get_context("spawn")
        ready = []
        started = time.perf_counter()
        try:
            # Process.start inherits these values before importing __main__,
            # NumPy or PyBaMM. Restore the parent's environment immediately.
            with _SPAWN_ENV_LOCK:
                previous = {name:os.environ.get(name) for name in THREAD_ENV}
                try:
                    os.environ.update({name:"1" for name in THREAD_ENV})
                    for descriptors in descriptor_chunks:
                        executor = ProcessPoolExecutor(max_workers=1, mp_context=context,
                            initializer=initialize_zone_worker, initargs=(common,descriptors))
                        self._executors.append(executor)
                        ready.append(executor.submit(worker_ready))
                finally:
                    for name, value in previous.items():
                        if value is None:os.environ.pop(name,None)
                        else:os.environ[name] = value
            errors = []
            for future in ready:
                try:self.receipts.append(future.result())
                except BaseException as error:errors.append(error)
            if errors:raise errors[0]
            policy=common["compile_policy"]
            for receipt in self.receipts:
                if (receipt["compile_solver"]!=policy["compile_solver"]
                        or receipt["native_cache_directory"]!=policy["cache_directory"]
                        or not receipt["template_backends"]
                        or any(not r["backend_verified"] or r["solver_backend"]!=policy["solver_backend"]
                               for r in receipt["template_backends"])):
                    raise WorkerProtocolError("Worker native execution policy differs from parent")
                expected_class="ROMAssistedParallelPack" if common.get("rom_current_predictor",False) else "WeightedParallelPack"
                if (receipt.get("ROM_current_seed_requested")!=common.get("rom_current_predictor",False)
                        or any(name!=expected_class for name in receipt.get("zone_coupling_classes",[]))
                        or not receipt.get("zone_coupling_classes")):
                    raise WorkerProtocolError("Worker current-seed execution policy differs from parent")
                if receipt.get("current_seed_policy")!=common.get("current_seed_policy","near_zero_expensive"):
                    raise WorkerProtocolError("Worker initial-current policy differs from parent")
            self.startup_wall_seconds = time.perf_counter()-started
        except BaseException:
            self.close(terminate=True)
            raise

    @property
    def process_ids(self):
        return tuple(receipt["pid"] for receipt in self.receipts)

    def run_batches(self, batches, request_id):
        if self.closed or len(batches) != len(self._executors):
            raise WorkerProtocolError("M50T process pool is closed or its chunks differ")
        futures, results, errors = [], [], []
        try:
            for executor, jobs in zip(self._executors, batches):
                futures.append(executor.submit(execute_zone_chunk, request_id, jobs))
        except BaseException as error:
            errors.append(error)
        # Drain every successfully dispatched task before the parent may
        # accept or retry. A first failure never leaves hidden pending work.
        for future in futures:
            try:results.append(future.result())
            except BaseException as error:errors.append(error)
        if errors:
            self.close(terminate=True)
            raise errors[0]
        if len(results) != len(batches) or any(
                r.get("protocol") != PROTOCOL_VERSION or r.get("request_id") != request_id
                or r.get("status") not in ("completed","rejected") for r in results):
            self.close(terminate=True)
            raise WorkerProtocolError("Worker returned an incomplete or stale response")
        rejected = [r for r in results if r["status"] == "rejected"]
        if rejected:
            raise WorkerPhysicsRejected("; ".join(
                f"M50T zone {r['zone_id']}: {r['error_type']}: {r['error']}" for r in rejected))
        return results

    def close(self, terminate=False):
        if self.closed:return
        self.closed = True
        for executor in self._executors:
            if terminate:
                # Python3.13 has no public terminate_workers(). A failed or
                # interrupted native trial must still leave no orphan solver.
                processes = list((getattr(executor,"_processes",None) or {}).values())
                for process in processes:
                    if process.is_alive():process.terminate()
                for process in processes:
                    process.join(timeout=5)
                    if process.is_alive():process.kill();process.join(timeout=5)
            executor.shutdown(wait=True, cancel_futures=True)
