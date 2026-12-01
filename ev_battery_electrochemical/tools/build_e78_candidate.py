"""Build the E78 candidate provenance artifact; optional short numerical checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pybamm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from echem.e78_parameters import build_e78_candidate, apply_e78_dynamic_fit  # noqa: E402


def short_dfn_check(parameters, identity):
    from echem.engine import DFNCellEngine

    engine = DFNCellEngine(parameters, identity=identity, initial_soc=0.6,
                           initial_temperature_c=20,
                           options={"lithium plating": "partially reversible"},
                           mesh={"x_n": 10, "x_s": 8, "x_p": 10, "r_n": 10, "r_p": 10})
    states = [engine.state]
    for duration, current in ((30, 39), (10, 0), (20, -39)):
        states.append(engine.step(duration, current, 20))
    return {"status": "passed_numerical_smoke_only_not_parameter_validation",
            "protocol": "20 C: 30 s discharge 39 A; 10 s rest; 20 s charge 39 A",
            "time_s": [state["time_s"] for state in states],
            "voltage_v": [state["voltage_v"] for state in states],
            "temperature_c": [state["temperature_c"] for state in states],
            "electrolyte_min_mol_m3": min(state["electrolyte_concentration_min_mol_m3"] for state in states),
            "electrolyte_max_mol_m3": max(state["electrolyte_concentration_max_mol_m3"] for state in states),
            "net_discharge_ah": states[-1]["counters"]["net_discharge_ah"],
            "aging_fitted": False}


def slow_discharge_check(parameters, manifest):
    """C/40 DFN replay of the curve used to construct OCPs: consistency only.

    Aging reactions are disabled here to isolate inventory and near-equilibrium
    OCV. This is one numerical discharge, not a lifetime or held-out validation.
    """
    p = parameters.copy()
    current = 78.0 / 40
    p.update({"Current function [A]": current})
    model = pybamm.lithium_ion.DFN(options={"thermal": "isothermal"})
    mesh = {getattr(pybamm.standard_spatial_vars, key): val
            for key, val in {"x_n": 14, "x_s": 10, "x_p": 14, "r_n": 14, "r_p": 14}.items()}
    simulation = pybamm.Simulation(model, parameter_values=p, var_pts=mesh,
                                   solver=pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-9))
    times = np.linspace(0, 40 * 3600 * 1.01, 401)
    solution = simulation.solve(times, initial_soc=1.0)
    time = solution.t
    voltage = np.asarray(solution["Voltage [V]"].entries, dtype=float)
    capacity = current * time / 3600
    soc = 1 - capacity / 78
    reconstruction = manifest["ocp_reconstruction"]
    reference = np.interp(soc, reconstruction["fullcell_soc_nodes"], reconstruction["fullcell_ocv_v"])
    mask = (soc >= 0.05) & (soc <= 0.95)
    error = voltage[mask] - reference[mask]
    if not np.isfinite(voltage).all() or not np.any(mask):
        raise ValueError("C/40 replay did not produce finite voltage over the required SOC window")
    return {"status": "numerical_construction_curve_replay_not_heldout_validation",
            "model": "DFN isothermal; no SEI or plating in this inventory/OCV consistency check",
            "current_a": current, "temperature_c": 20, "initial_soc": 1.0,
            "termination": str(solution.termination), "delivered_capacity_ah": float(capacity[-1]),
            "final_reference_soc": float(soc[-1]), "comparison_soc_window": [0.05, 0.95],
            "construction_curve_rmse_v": float(np.sqrt(np.mean(error ** 2))),
            "construction_curve_max_abs_error_v": float(np.max(np.abs(error))),
            "sample_time_s": time.tolist(), "sample_voltage_v": voltage.tolist(),
            "sample_reference_soc": soc.tolist(), "heldout_validated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, default=PROJECT_ROOT,
                        help="Source root; defaults to the checksum-verified subset bundled in this new project")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "calibration" / "e78_candidate.json")
    parser.add_argument("--check-dfn", action="store_true", help="Run a 60 s DFN/thermal/SEI/plating numerical smoke")
    parser.add_argument("--slow-discharge", action="store_true", help="Run one non-aging C/40 construction-curve replay")
    parser.add_argument("--dynamic-fit", action="store_true", help="Apply the measured conditional fresh-cell HPPC fit; no aging validation is implied")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != (PROJECT_ROOT / "calibration").resolve() or not output.name.startswith("e78_candidate") or output.suffix != ".json":
        raise ValueError("Candidate tool writes only calibration/e78_candidate*.json inside the new project")
    parameters, identity, manifest = build_e78_candidate(args.legacy_root)
    if args.dynamic_fit:
        parameters, identity, manifest = apply_e78_dynamic_fit(parameters, identity, manifest)
    # Fail before writing a new artifact if a requested numerical solve fails.
    if args.check_dfn:
        manifest["numerical_checks"]["DFN_solve"] = short_dfn_check(parameters, identity)
    if args.slow_discharge:
        manifest["numerical_checks"]["slow_discharge"] = slow_discharge_check(parameters, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(output), "status": manifest["status"],
                      "parameter_sha256": identity["parameter_sha256"],
                      "ocv_construction_max_residual_v": manifest["ocp_reconstruction"]["max_fullcell_construction_residual_v"],
                      "checks": manifest["numerical_checks"] if not args.slow_discharge else {
                          "DFN_solve": manifest["numerical_checks"]["DFN_solve"],
                          "slow_discharge": {k: v for k, v in manifest["numerical_checks"]["slow_discharge"].items() if not k.startswith("sample_")}}},
                     ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
