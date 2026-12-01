"""C-only one-parameter effective-area fit, then independent D RPT0 check.

Not electrode-property identification, dynamic drive validation, or ageing fit.
The nominal Kirkaldy RPT precharge is simulated; formation history is unknown.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pybamm

from echem.m50t_candidate import OPTIONS, MESH, build_candidate
from echem.parameters import parameter_hash


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def measured(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        data = list(csv.DictReader(handle))
    q = np.array([float(r["Charge (mA.h)"])/1000 for r in data])
    v = np.array([float(r["Voltage (V)"]) for r in data])
    current = -np.array([float(r["Current (mA)"])/1000 for r in data])
    t = np.array([float(r["Time (s)"]) for r in data])
    if not all(np.isfinite(x).all() for x in (q,v,current,t)) or np.any(np.diff(q)<=0) or np.any(current<=0):
        raise ValueError("Invalid measured C/10 discharge curve")
    return {"q": q-q[0], "v": v, "current": current, "t": t-t[0]}


def evaluate(scale, output, number):
    p, _ = build_candidate()
    p.update({"Number of electrodes connected in parallel to make a cell":
                  float(p["Number of electrodes connected in parallel to make a cell"])*scale,
              "Nominal cell capacity [A.h]": float(p["Nominal cell capacity [A.h]"])*scale,
              "Ambient temperature [K]": 298.15, "Initial temperature [K]": 298.15})
    model = pybamm.lithium_ion.DFN(options=OPTIONS)
    experiment = pybamm.Experiment([
        pybamm.step.current(-1.5, duration=20000, termination="4.2 V", skip_ok=False),
        pybamm.step.voltage(4.2, duration=20000, termination="0.05 A", skip_ok=False),
        pybamm.step.rest(3600),
        pybamm.step.current(.5, duration=50000, termination="2.5 V", skip_ok=False)], period="30 seconds")
    sim = pybamm.Simulation(model, parameter_values=p, experiment=experiment,
        var_pts={getattr(pybamm.standard_spatial_vars,k):v for k,v in MESH.items()},
        solver=pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-8, options={"num_threads":1}))
    began = time.perf_counter()
    solution = sim.solve(initial_soc=.2, calc_esoh=False)
    terminations = [str(step.termination) for cycle in solution.cycles for step in cycle.steps]
    if len(terminations) != 4 or not ("event" in terminations[0] and "4.2" in terminations[0]
            and "event" in terminations[1] and "0.05" in terminations[1]
            and terminations[2] == "final time"
            and "event" in terminations[3] and "2.5" in terminations[3]):
        raise ValueError("Required CC/CV/rest/discharge endpoints not reached: "+str(terminations))
    discharge = solution.cycles[-1].steps[-1]
    q = np.asarray(discharge["Discharge capacity [A.h]"].entries)
    q = q-q[0]
    v = np.asarray(discharge["Voltage [V]"].entries)
    t = np.asarray(discharge["Time [s]"].entries)
    current = np.asarray(discharge["Current [A]"].entries)
    if not all(np.isfinite(a).all() for a in (q,v,t,current)) or np.any(np.diff(q)<=0):
        raise ValueError("DFN did not reach its specified discharge endpoint")
    integrated = float(np.trapezoid(current,t)/3600)
    if abs(integrated-q[-1]) > 1e-7+1e-4*q[-1]:
        raise ValueError("Discharge current integral and model capacity disagree")
    np.savez_compressed(output/f"candidate_{number:02d}.npz", q_ah=q, voltage_v=v,
                        time_s=t-t[0], current_a=current)
    result = {"scale": scale, "capacity_ah": float(q[-1]), "wall_seconds": time.perf_counter()-began,
              "parameter_sha256": parameter_hash(p), "termination": str(discharge.termination),
              "integrated_discharge_ah": integrated, "all_terminations": terminations,
              "trace": f"candidate_{number:02d}.npz"}
    write(output/f"candidate_{number:02d}.json", result)
    return result, q, v


def score(observed, predicted_q, predicted_v):
    if len(predicted_q)<2 or len(predicted_q)!=len(predicted_v) or not all(
            np.isfinite(a).all() for a in (predicted_q,predicted_v)) or np.any(np.diff(predicted_q)<=0):
        raise ValueError("Invalid model comparison curve")
    mask = (observed["q"]>=predicted_q[0]) & (observed["q"]<=predicted_q[-1])
    if np.count_nonzero(mask)<2:
        raise ValueError("No comparable measured voltage interval")
    residual = np.interp(observed["q"][mask],predicted_q,predicted_v)-observed["v"][mask]
    return {"capacity_error_pct": float(100*(predicted_q[-1]/observed["q"][-1]-1)),
            "voltage_rmse_v": float(np.sqrt(np.mean(residual**2))),
            "voltage_max_error_v": float(np.max(np.abs(residual))),
            "voltage_score_basis": "covered native measured points only; no extrapolation",
            "observed_point_coverage": float(np.mean(mask)),
            "measured_capacity_ah": float(observed["q"][-1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    directory = ROOT/"datasets/m50t_cycling/source/kirkaldy_bol"
    cpath, dpath = [directory/f"cell_{cell}_RPT0_C10_discharge.csv" for cell in ("C","D")]
    base, identity = build_candidate()
    declared = {"fit_cell": "C", "holdout_cell": "D", "source_C_sha256": digest(cpath),
        "source_D_sha256": digest(dpath), "source_doi": "10.5281/zenodo.10637534",
        "model": "DFN two-phase graphite/silicon", "candidate_identity": identity,
        "base_parameter_sha256": parameter_hash(base), "fit_parameter": "effective active interface count and nominal Ah scaled together",
        "scale_bounds": [.8,1.1], "max_model_evaluations":3,
        "fit_objective": "C final C/10 capacity only; voltage and D never select scale",
        "precharge": "nominal -1.5A to4.2V, CV until50mA, rest1h; not formation replay",
        "temperature": "ambient25C; measured specimen temperature not replayed",
        "provisional_engineering_screen_not_standard": {"C_capacity_error_pct":1., "D_capacity_error_pct":2.,
            "voltage_rmse_v":.04, "observed_point_coverage":.99},
        "physical_transport_fit":False, "ageing_validated":False,
        "mesh": MESH, "model_options": OPTIONS, "pybamm_version": pybamm.__version__,
        "solver_settings": {"rtol":1e-7,"atol":1e-8,"num_threads":1},
        "output_period_s":30, "candidate_code_sha256":digest(ROOT/"echem/m50t_candidate.py"),
        "wall_budget_policy": "300s soft between-evaluation bound; individual solver not preempted",
        "native_SEI_plating":False, "code_sha256":digest(Path(__file__))}
    write(out/"declared_fit.json", declared)
    c = measured(cpath)  # Holdout D remains unopened until fit freeze.
    scale, trials = 1., []
    began = time.perf_counter()
    for number in range(1,4):
        result, q, v = evaluate(scale,out,number)
        result["C_score"] = score(c,q,v)
        trials.append(result)
        print(json.dumps(result), flush=True)
        if abs(result["C_score"]["capacity_error_pct"]) < .1:
            break
        scale = float(np.clip(scale*c["q"][-1]/q[-1],.8,1.1))
        if time.perf_counter()-began>300:
            break
    selected = min(trials,key=lambda x:abs(x["C_score"]["capacity_error_pct"]))
    write(out/"frozen_fit.json", {"selected":selected, "D_opened":False,
        "fit_source_sha256":declared["source_C_sha256"], "model_family":"DFN"})
    with np.load(out/selected["trace"]) as trace:
        q,v=trace["q_ah"],trace["voltage_v"]
    d = measured(dpath)
    dscore = score(d,q,v)
    limits=declared["provisional_engineering_screen_not_standard"]
    passed=(abs(selected["C_score"]["capacity_error_pct"])<=limits["C_capacity_error_pct"]
        and abs(dscore["capacity_error_pct"])<=limits["D_capacity_error_pct"]
        and all(s["voltage_rmse_v"]<=limits["voltage_rmse_v"] and
                s["observed_point_coverage"]>=limits["observed_point_coverage"]
                for s in (selected["C_score"],dscore)))
    report={"status":"completed", "BOL_screen_passed":passed, "selected":selected,
        "D_holdout_score":dscore,"trials":trials,"D_used_for_fitting":False,
        "D_opened_only_after_fit_freeze":True,
        "voltage_used_for_fitting":False,"wall_seconds":time.perf_counter()-began,
        "scope":"C/D mild C/10 RPT0 only; same experiment and batch; no vehicle/temperature/lifetime validation",
        "real_vehicle_validated":False,"ageing_validated":False}
    write(out/"report.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if digest(cpath)!=declared["source_C_sha256"] or digest(dpath)!=declared["source_D_sha256"]:
        raise ValueError("Source changed during fit")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
