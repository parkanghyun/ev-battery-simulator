"""Bounded worker-count comparison of the same three-second M50T protocol.

Default is only four independent DFNs (a numerical interface check). --full
explicitly selects the production108S32P/864DFN configuration. Each variant is
an isolated subprocess, preserves its last accepted full JSON checkpoint and
has a600s hard wall budget. This never opens application histories or cycles.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PROTOCOL = "M50T_parallel_equivalence_3x1s_current_v1"


def runtime_metadata():
    versions = {}
    for package in ("pybamm", "pybammsolvers", "numpy", "scipy", "casadi", "psutil"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(python=sys.version, platform=sys.platform, machine=platform.machine(),
                logical_cpu_count=os.cpu_count(), process_cpu_count=getattr(os, "process_cpu_count", os.cpu_count)(),
                package_versions=versions,
                child_thread_limits=dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1,
                                         NUMEXPR_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def source_manifest():
    files = set((ROOT / "echem").glob("*.py"))
    files.update((ROOT / "calibration").glob("m50t_*.json"))
    source = ROOT / "datasets/m50t_parallel/source"
    files.update(p for p in source.glob("*") if p.is_file())
    files.add(SCRIPT)
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def configuration(full):
    common = dict(seed=2026, initial_soc_pct=60., initial_temperature_c=25.,
                  initial_soc_spread_pct=0., initial_temperature_spread_c=0.,
                  max_abs_cell_current_a=12., bus_resistance_ohm=0.)
    common.update(dict(series=108, parallel=32, modules=9, series_zones=108,
                       parallel_representatives=8) if full else
                  dict(series=4, parallel=4, modules=1, series_zones=2,
                       parallel_representatives=2))
    return common


def brief(state):
    keys = ("time_s", "pack_voltage_v", "pack_current_a", "soc_reference_pct",
            "physical_cell_temperature_min_c", "physical_cell_temperature_max_c",
            "physical_cell_soc_min_pct", "physical_cell_soc_max_pct",
            "cumulative_charge_ah", "cumulative_discharge_ah", "efc")
    result = {key: state[key] for key in keys}
    result["cells"] = [{key: cell[key] for key in
                        ("current_a", "voltage_v", "temperature_c", "soc_pct")}
                       for cell in state["cells"]]
    return result


class DeadlineReached(Exception):
    pass


def run_child(config_path):
    spec = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(spec["output"])
    expected = spec["sources"]
    started = time.perf_counter()
    pack = None
    result = dict(status="starting", protocol=PROTOCOL, config=spec["config"],
                  currents_a=spec["currents_a"], initial_state=None, steps=[])

    def interrupted(signum, frame):
        raise DeadlineReached("Wall budget requested a stop; last accepted checkpoint retained")

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        if source_manifest() != expected:
            raise RuntimeError("Frozen source hashes changed before construction")
        sys.path.insert(0, str(ROOT))
        before_import = time.perf_counter()
        from echem.m50t_pack import M50TPack
        from echem.checkpoint import write_checkpoint
        result["import_wall_seconds"] = time.perf_counter() - before_import
        construct = time.perf_counter()
        pack = M50TPack(spec["config"], progress=lambda message: print(message, flush=True))
        result["construction_wall_seconds"] = time.perf_counter() - construct
        result["execution_policy"] = pack.execution_policy
        result["initial_state"] = brief(pack.state)
        checkpoint_time = time.perf_counter()
        write_checkpoint(out / "last_accepted_checkpoint.json", pack.checkpoint())
        result["checkpoint_write_wall_seconds"] = time.perf_counter() - checkpoint_time
        result["status"] = "running"
        write_json(out / "result.json", result)
        for index, current in enumerate(spec["currents_a"]):
            step_started = time.perf_counter()
            state = pack.step_current(1., current, 25.)
            elapsed = time.perf_counter() - step_started
            row = dict(step_index=index + 1, dt_s=1., requested_current_a=current,
                       wall_seconds=elapsed, state=brief(state))
            row["mean_pack_voltage_v"] = float(pack.mean_voltage_v)
            row["signed_interval_energy_wh"] = current * row["mean_pack_voltage_v"] * row["dt_s"] / 3600.
            row["electrical_energy_quadrature"] = "production_M50TPack_endpoint_held_current; not_adaptive_DFN_voltage_integral"
            for key in ("max_kcl_residual_a", "max_common_voltage_residual_v",
                        "preview_integrations", "iterations", "parallel_timing",
                        "mean_heat_to_boundary_w_by_engine", "mean_heat_to_boundary_w_total"):
                if key in state:
                    row[key] = state[key]
            result["steps"].append(row)
            checkpoint_time = time.perf_counter()
            write_checkpoint(out / "last_accepted_checkpoint.json", pack.checkpoint())
            result["checkpoint_write_wall_seconds"] += time.perf_counter() - checkpoint_time
            write_json(out / "result.json", result)
        result["first_step_wall_seconds"] = result["steps"][0]["wall_seconds"]
        result["warm_transition_steps_wall_seconds"] = sum(s["wall_seconds"] for s in result["steps"][1:])
        result["integration_wall_seconds"] = sum(s["wall_seconds"] for s in result["steps"])
        result["execution_policy"] = pack.execution_policy
        result["status"] = "completed"
    except BaseException as error:
        result["status"] = "deadline" if isinstance(error, DeadlineReached) else "failed"
        result["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        # The file already stores a complete, atomic accepted boundary. Never
        # overwrite it with partially staged solver/pool state on an exception.
    finally:
        if pack is not None:
            close_started = time.perf_counter()
            try:
                pack.close()
            except BaseException as error:
                result["close_error"] = str(error)
                result["status"] = "failed"
            result["close_wall_seconds"] = time.perf_counter() - close_started
        result["total_child_wall_seconds"] = time.perf_counter() - started
        result["source_hashes_unchanged"] = source_manifest() == expected
        if not result["source_hashes_unchanged"]:
            result["status"] = "source_changed"
        write_json(out / "result.json", result)
    return 0 if result["status"] == "completed" else 1


class ProcessMeter:
    """Observe process-tree RSS/CPU; summed RSS includes shared pages."""
    def __init__(self, pid):
        self.pid = pid
        self.peak_rss = 0
        self.cpu_by_pid = {}
        self.pids = set()
        self.samples = 0
        self.backend = "unavailable"
        try:
            import psutil
            self.psutil = psutil
            self.backend = "psutil_process_tree"
        except ImportError:
            self.psutil = None
            if sys.platform.startswith("linux"):
                self.backend = "linux_proc_process_tree"

    def sample(self):
        records = {}
        if self.psutil is not None:
            try:
                process = self.psutil.Process(self.pid)
                for child in [process, *process.children(recursive=True)]:
                    try:
                        cpu = child.cpu_times()
                        records[child.pid] = (child.ppid(), child.memory_info().rss, cpu.user + cpu.system)
                    except (self.psutil.Error, ProcessLookupError):
                        pass
            except self.psutil.Error:
                pass
        elif self.backend.startswith("linux"):
            hz = os.sysconf("SC_CLK_TCK")
            page = os.sysconf("SC_PAGE_SIZE")
            for directory in Path("/proc").glob("[0-9]*"):
                try:
                    fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
                    records[int(directory.name)] = (int(fields[1]), int(fields[21]) * page,
                                                    (int(fields[11]) + int(fields[12])) / hz)
                except (OSError, ValueError, IndexError):
                    pass
        included = {self.pid}
        while True:
            expanded = included | {pid for pid, (parent, _, _) in records.items() if parent in included}
            if expanded == included:
                break
            included = expanded
        rss = 0
        for pid in included & records.keys():
            _, memory, cpu = records[pid]
            rss += memory
            self.cpu_by_pid[pid] = max(self.cpu_by_pid.get(pid, 0.), cpu)
            self.pids.add(pid)
        self.peak_rss = max(self.peak_rss, rss)
        self.samples += 1

    def result(self, wall):
        cpu = sum(self.cpu_by_pid.values())
        return dict(backend=self.backend, rss_sum_peak_bytes=self.peak_rss if self.backend != "unavailable" else None,
                    rss_sum_includes_shared_pages=True, cpu_seconds_sum_observed=cpu if self.backend != "unavailable" else None,
                    average_cores_observed=cpu/wall if wall and self.backend != "unavailable" else None,
                    observed_pids=sorted(self.pids), samples=self.samples,
                    caveat="100ms samples; short-lived processes may be missed; summed RSS is not unique resident memory")


def stop_tree(process, force=False):
    if os.name == "posix":
        if force:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
    elif force:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.send_signal(signal.CTRL_BREAK_EVENT)


def run_variant(out, config, currents, sources, max_wall):
    out.mkdir()
    spec = dict(output=str(out), config=config, currents_a=currents, sources=sources)
    write_json(out / "run_spec.json", spec)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1")
    popen_options = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    started = time.perf_counter()
    deadline = False
    force_killed = False
    with (out / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(SCRIPT), "--child", str(out / "run_spec.json")],
                                   cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, **popen_options)
        meter = ProcessMeter(process.pid)
        grace = min(15., max_wall * .1)
        try:
            while process.poll() is None:
                meter.sample()
                elapsed = time.perf_counter() - started
                if elapsed >= max_wall-grace:
                    deadline = True
                    stop_tree(process)
                    try:
                        process.wait(timeout=max(.01, max_wall-elapsed))
                    except subprocess.TimeoutExpired:
                        force_killed = True
                        stop_tree(process, force=True)
                        process.wait(timeout=5.)
                    break
                time.sleep(.1)
        except BaseException:
            stop_tree(process, force=True)
            process.wait(timeout=5.)
            raise
        meter.sample()
    wall = time.perf_counter() - started
    measurement = dict(wall_seconds=wall, returncode=process.returncode,
                       deadline_reached=deadline, process_tree_force_killed=force_killed,
                       max_wall_seconds=max_wall, **meter.result(wall))
    write_json(out / "host_measurement.json", measurement)
    result_path = out / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {
        "status": "deadline" if deadline else "failed_before_result"}
    return dict(directory=str(out), measurement=measurement, result=result)


def numeric_comparison(left, right, *, atol=1e-8, rtol=1e-10):
    """All leaves must match; record raw errors even below screening tolerance."""
    result = dict(numeric_leaves=0, max_absolute_difference=0., max_relative_difference=0.,
                  max_absolute_difference_path=None, violations=0, first_violations=[])

    def fail(path, a, b):
        result["violations"] += 1
        if len(result["first_violations"]) < 12:
            result["first_violations"].append(dict(path=path, serial=a, parallel=b))

    def visit(a, b, path):
        if isinstance(a, bool) or isinstance(b, bool):
            if type(a) is not type(b) or a != b:
                fail(path, a, b)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            result["numeric_leaves"] += 1
            delta = abs(a-b)
            if not math.isfinite(float(a)) or not math.isfinite(float(b)):
                fail(path, a, b)
                return
            relative = delta/max(abs(a), abs(b), 1e-30)
            if delta > result["max_absolute_difference"]:
                result["max_absolute_difference"] = delta
                result["max_absolute_difference_path"] = path
            result["max_relative_difference"] = max(result["max_relative_difference"], relative)
            if delta > atol + rtol*max(abs(a), abs(b)):
                fail(path, a, b)
        elif isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                fail(path + ".keys", sorted(a), sorted(b))
            for key in a.keys() & b.keys():
                visit(a[key], b[key], path + "." + key)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                fail(path + ".length", len(a), len(b))
            for index, (av, bv) in enumerate(zip(a, b)):
                visit(av, bv, path + f"[{index}]")
        elif type(a) is not type(b) or a != b:
            fail(path, a, b)
    visit(left, right, "root")
    result.update(passed=result["violations"] == 0, absolute_tolerance=atol, relative_tolerance=rtol)
    return result


def checkpoint_physics(checkpoint):
    # All stored solver y/yp, inputs, counters, state and fingerprints are kept.
    # Only hashes that cover excluded execution/timing metadata are recomputed
    # by the original checkpoint writer, never compared as physical quantities.
    def remove_seals(value):
        if isinstance(value, dict):
            return {k: remove_seals(v) for k, v in value.items() if k != "payload_sha256"}
        if isinstance(value, list):
            return [remove_seals(v) for v in value]
        return value
    keys = ("signature", "mapping_sha256", "cells", "time_s", "current_a", "charge_ah",
            "discharge_ah", "mean_voltage_v", "capacity_retention", "resistance_growth_ohm", "last_boundary_c")
    result = {key: remove_seals(checkpoint[key]) for key in keys}
    result["zone_states"] = [{key: value for key, value in zone.items() if key != "diagnostics"}
                             for zone in checkpoint["zone_states"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tiny", action="store_true", help="Default four-DFN interface comparison")
    mode.add_argument("--full", action="store_true", help="Explicit108S32P/864DFN server comparison")
    parser.add_argument("--workers", type=int, nargs="+", help="Distinct positive ordered counts; first count is the comparison baseline")
    parser.add_argument("--output")
    parser.add_argument("--max-wall-seconds", type=float, default=600.)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return run_child(args.child)
    if not args.output:
        parser.error("--output is required")
    workers = args.workers or ([1, 4] if args.full else [1, 2])
    if len(set(workers)) != len(workers) or len(workers) < 2 or any(w < 1 for w in workers):
        parser.error("Provide at least two distinct positive worker counts; the first is the baseline")
    if not 1 <= args.max_wall_seconds <= 600:
        parser.error("Wall budget per variant must be1..600 seconds")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = source_manifest()
    config = configuration(args.full)
    currents = [40., -20., 0.] if args.full else [4., -2., 0.]
    declaration = dict(protocol=PROTOCOL, full=args.full, dt_s=[1., 1., 1.], currents_a=currents,
        physical_configuration=config, worker_counts=workers, baseline_workers=workers[0],
        max_wall_seconds_per_variant=args.max_wall_seconds,
        scope="Same frozen physics/mesh/parameters, current-driven three-second numerical/performance check; not cycle, lifetime, power-controller or vehicle validation",
        tiny_serial_coarsening=(None if args.full else "4S represented by2zones only for interface timing, never evidence for production serial reduction"),
        sources=sources, runtime=runtime_metadata(),
        checkpoint_excluded_fields=["payload_sha256", "initial_config including worker count", "zone_states.diagnostics", "last_step_diagnostics"],
        observation_excluded_fields=["wall/parallel timing", "preview and iteration counts"])
    write_json(out / "protocol.json", declaration)
    runs = []
    for count in workers:
        if source_manifest() != sources:
            raise RuntimeError("Sources changed between variants; do not compare these runs")
        run = run_variant(out / f"workers_{count}", dict(config, parallel_workers=count), currents,
                          sources, args.max_wall_seconds)
        runs.append(run)
        print(json.dumps(dict(workers=count, status=run["result"]["status"], measurement=run["measurement"])), flush=True)
        # A failed baseline cannot support a speedup/accuracy comparison.
        if run["result"]["status"] != "completed" or run["measurement"]["deadline_reached"]:
            break
    comparisons = []
    if len(runs) > 1 and all(r["result"]["status"] == "completed" for r in runs):
        baseline = runs[0]
        baseline_checkpoint = json.loads((Path(baseline["directory"]) / "last_accepted_checkpoint.json").read_text(encoding="utf-8"))
        for count, run in zip(workers[1:], runs[1:]):
            checkpoint = json.loads((Path(run["directory"]) / "last_accepted_checkpoint.json").read_text(encoding="utf-8"))
            a, b = baseline["result"], run["result"]
            comparison = dict(workers=count, baseline_workers=workers[0],
                accepted_states=numeric_comparison([a["initial_state"], *[s["state"] for s in a["steps"]]],
                                                   [b["initial_state"], *[s["state"] for s in b["steps"]]]),
                full_checkpoint_physics=numeric_comparison(checkpoint_physics(baseline_checkpoint), checkpoint_physics(checkpoint)),
                integration_speedup=a["integration_wall_seconds"]/b["integration_wall_seconds"],
                total_wall_speedup=baseline["measurement"]["wall_seconds"]/run["measurement"]["wall_seconds"],
                baseline_integration_wall_seconds=a["integration_wall_seconds"],
                parallel_integration_wall_seconds=b["integration_wall_seconds"])
            comparison["passed"] = comparison["accepted_states"]["passed"] and comparison["full_checkpoint_physics"]["passed"]
            comparisons.append(comparison)
    unchanged = source_manifest() == sources
    passed = (len(runs) == len(workers) and len(comparisons) == len(workers)-1 and unchanged
              and all(c["passed"] for c in comparisons)
              and all(not r["measurement"]["deadline_reached"] and r["result"].get("source_hashes_unchanged") for r in runs))
    assessment = dict(status="passed" if passed else "incomplete_or_failed", protocol=PROTOCOL,
        baseline_workers=workers[0],
        source_hashes_unchanged=unchanged, comparisons=comparisons,
        runs=[dict(directory=r["directory"], status=r["result"]["status"], measurement=r["measurement"]) for r in runs],
        scope=declaration["scope"])
    write_json(out / "assessment.json", assessment)
    print(json.dumps(assessment, ensure_ascii=False), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
