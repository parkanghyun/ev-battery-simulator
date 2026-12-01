"""Isolated one-cell1s conditional-current derivative experiment, never production.

Forward sensitivity starts afresh at every frozen accepted boundary. Only the
new held current varies; no historical current sensitivity is carried forward.
An explicit outer wall limit bounds all six cases. No cell state is committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PROTOCOL = "M50T_one_cell_conditional_current_sensitivity_1s_v1"


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sources():
    paths = list((ROOT / "echem").glob("*.py")) + list((ROOT / "calibration").glob("m50t_*.json")) + [SCRIPT]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def child(out):
    import copy
    import casadi
    import numpy as np
    import pybamm

    sys.path.insert(0, str(ROOT))
    from echem.checkpoint import content_hash, write_checkpoint
    from echem.engine import CURRENT_INPUT, DEFAULT_SOLVER_SETTINGS
    from echem.m50t_calibrated import build_calibrated_candidate
    from echem.m50t_candidate import OPTIONS, MESH
    from echem.shared_engine import SharedDFNTemplate

    frozen = sources()
    started = time.perf_counter()
    assessment = dict(protocol=PROTOCOL, status="starting", cases=[],
        backend="casadi_vm", production_enabled=False, sources=frozen,
        derivative_definition="partial V(t0+1s)/partial new-held-I at fixed accepted differential state; algebraic initial state/sensitivities consistently reinitialized",
        scope="One cell derivative/time feasibility only; not pack/cycle/output equivalence or real-vehicle validation")
    cell = None
    original = None
    try:
        values, identity = build_calibrated_candidate(ROOT / "calibration/m50t_initial_state.json")
        template = SharedDFNTemplate(values, identity=identity, options=OPTIONS, mesh=MESH,
            empirical_aging=True, initial_soc=.6, initial_temperature_c=25.,
            solver_settings={"options": {"num_threads": 1, "compile": False}})
        cell = template.create_cell(capacity_scale=1.)
        original = cell.checkpoint()
        original_hash = content_hash(original)
        write_checkpoint(out / "original_accepted_checkpoint.json", original)
        assessment["original_accepted_checkpoint_sha256"] = original_hash
        model = template.prototype.simulation.built_model
        normal_solver = template.prototype.simulation.solver
        sensitivity_model = model.new_copy()
        sensitivity_model.calculate_sensitivities = [CURRENT_INPUT]
        sensitivity_solver = pybamm.IDAKLUSolver(**DEFAULT_SOLVER_SETTINGS,
            options={"num_threads": 1, "compile": False, "calc_ic": True}, on_failure="error")
        t = casadi.MX.sym("t")
        y = casadi.MX.sym("y", model.len_rhs_and_alg)
        p = casadi.MX.sym("p", len(template.input_names))
        input_symbols = {name: p[index] for index, name in enumerate(template.input_names)}
        v = model.get_processed_variable_or_event("Voltage [V]").to_casadi(t, y, inputs=input_symbols)
        v = casadi.sum1(casadi.vec(v)) / v.numel()
        g = model.concatenated_algebraic.to_casadi(t, y, inputs=input_symbols)
        current_index = template.input_names.index(CURRENT_INPUT)
        jac = casadi.Function("conditional_voltage_and_algebraic_derivative", [t, y, p],
            [casadi.jacobian(v, y), casadi.jacobian(v, p)[:, current_index],
             casadi.jacobian(g, y), casadi.jacobian(g, p)[:, current_index]])
        zero_s = np.zeros((model.len_rhs_and_alg, 1))

        def seed(origin, for_sensitivity=False):
            accepted = origin.last_state
            sensitivities = ({"all": zero_s.copy(), CURRENT_INPUT: zero_s.copy()}
                             if for_sensitivity else None)
            return pybamm.Solution(np.array([float(accepted.t[-1])]),
                np.asarray(accepted.all_ys[-1]).copy(),
                sensitivity_model if for_sensitivity else model,
                copy.deepcopy(accepted.all_inputs[-1]),
                all_yps=np.asarray(accepted.all_yps[-1]).copy(), all_sensitivities=sensitivities)

        def inputs_for(current):
            result = dict(cell._inputs)
            result[CURRENT_INPUT] = current
            return dict(sorted(result.items()))

        def solve(origin, current, sensitivity=False):
            inputs = inputs_for(current)
            before = time.perf_counter()
            result = (sensitivity_solver if sensitivity else normal_solver).step(
                seed(origin, sensitivity), sensitivity_model if sensitivity else model,
                1., inputs=inputs, save=False,
                calculate_sensitivities=[CURRENT_INPUT] if sensitivity else False)
            elapsed = time.perf_counter() - before
            if result.termination != "final time" or abs(result.t[-1] - origin.t[-1] - 1.) > 1e-8:
                raise RuntimeError("A one-second trial terminated early")
            vector = np.array([inputs[name] for name in template.input_names])
            last_y = np.asarray(result.all_ys[-1])[:, -1]
            voltage = float(np.asarray(template.observer(float(result.t[-1]), last_y, vector)).reshape(-1)[0])
            return result, voltage, elapsed, vector

        # A second frozen boundary exposes the history-sensitivity reset error.
        initial = cell._accepted_solution
        prefix, _, prefix_time, _ = solve(initial, 1.25)
        assessment["scratch_prefix_wall_seconds"] = prefix_time
        starts = [("initial", initial), ("after_discharge_1s", prefix.last_state)]
        for label, origin in starts:
            for current in (0., 1.25, -.625):
                center, normal_v, normal_time, vector = solve(origin, current)
                sensitive, sens_v, sens_time, _ = solve(origin, current, True)
                endpoint = sensitive.last_state
                sensitivity = np.asarray(endpoint.sensitivities[CURRENT_INPUT]).reshape(-1)
                endpoint_y = np.asarray(endpoint.all_ys[-1])[:, -1]
                dvdy, dvdi, _, _ = jac(float(endpoint.t[-1]), endpoint_y, vector)
                derivative = float(np.asarray(dvdy).reshape(-1) @ sensitivity + float(dvdi))
                first = sensitive.first_state
                initial_sensitivity = np.asarray(first.sensitivities[CURRENT_INPUT]).reshape(-1)
                initial_y = np.asarray(first.all_ys[0])[:, 0]
                _, _, dgdy, dgdi = jac(float(first.t[0]), initial_y, vector)
                algebraic_sensitivity_residual = np.asarray(dgdy) @ initial_sensitivity + np.asarray(dgdi).reshape(-1)
                fd = []
                for h in (1e-5, 1e-6):
                    _, plus, tp, _ = solve(origin, current+h)
                    _, minus, tm, _ = solve(origin, current-h)
                    value = (plus-minus)/(2*h)
                    error = abs(value-derivative)
                    fd.append(dict(h_a=h, derivative_v_per_a=value,
                        absolute_difference_v_per_a=error,
                        relative_difference=(error/max(abs(value), abs(derivative))
                                             if max(abs(value), abs(derivative)) > 1e-14 else None),
                        two_fd_solves_wall_seconds=tp+tm,
                        sensitivity_speedup=(tp+tm)/sens_time))
                row = dict(start=label, start_time_s=float(origin.t[-1]), current_a=current,
                    duration_s=1., derivative_v_per_a=derivative, finite_difference=fd,
                    normal_voltage_v=normal_v, sensitivity_voltage_v=sens_v,
                    voltage_difference_v=abs(normal_v-sens_v),
                    max_endpoint_state_absolute_difference=float(np.max(np.abs(
                        np.asarray(center.all_ys[-1])[:, -1]-endpoint_y))),
                    normal_step_wall_seconds=normal_time, sensitivity_step_wall_seconds=sens_time,
                    initial_differential_sensitivity_max=float(np.max(np.abs(initial_sensitivity[:model.len_rhs]), initial=0.)),
                    initial_algebraic_sensitivity_residual_max=float(np.max(np.abs(algebraic_sensitivity_residual), initial=0.)),
                    initial_differential_state_difference=float(np.max(np.abs(
                        initial_y[:model.len_rhs]-np.asarray(origin.all_ys[-1])[:model.len_rhs, -1]), initial=0.)))
                assessment["cases"].append(row)
                write(out / "progress.json", assessment)
        assessment["status"] = "completed"
        assessment["derivative_screening"] = dict(
            all_negative=all(c["derivative_v_per_a"] < 0 for c in assessment["cases"]),
            max_voltage_difference_v=max(c["voltage_difference_v"] for c in assessment["cases"]),
            max_initial_differential_sensitivity=max(c["initial_differential_sensitivity_max"] for c in assessment["cases"]))
    except BaseException as error:
        assessment["status"] = "failed"
        assessment["error"] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    finally:
        if cell is not None and original is not None:
            after = cell.checkpoint()
            assessment["original_accepted_state_unchanged"] = content_hash(after) == content_hash(original)
            if not assessment["original_accepted_state_unchanged"]:
                assessment["status"] = "failed"
        assessment["source_hashes_unchanged"] = sources() == frozen
        if not assessment["source_hashes_unchanged"]:
            assessment["status"] = "source_changed"
        assessment["total_child_wall_seconds"] = time.perf_counter()-started
        write(out / "assessment.json", assessment)
        print(json.dumps({k: assessment.get(k) for k in ("status", "error", "derivative_screening",
                         "original_accepted_state_unchanged", "total_child_wall_seconds")}), flush=True)
    return 0 if assessment["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-wall-seconds", type=float, default=180.)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if args.child:
        return child(out)
    if not 1 <= args.max_wall_seconds <= 180:
        parser.error("The entire one-cell experiment must be bounded to1..180seconds")
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYBAMM_DISABLE_TELEMETRY="true")
    try:
        with (out / "console.log").open("w", encoding="utf-8") as log:
            run = subprocess.run([sys.executable, str(SCRIPT), "--output", str(out), "--child"],
                env=env, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, timeout=args.max_wall_seconds)
        return run.returncode
    except subprocess.TimeoutExpired:
        write(out / "deadline.json", dict(status="deadline", max_wall_seconds=args.max_wall_seconds,
                                          note="One-cell experiment stopped; no production state was touched"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
