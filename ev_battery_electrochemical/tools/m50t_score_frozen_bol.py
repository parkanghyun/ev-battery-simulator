"""Score an unchanged, frozen C-only fit against other measured BOL cells.

No optimization or DFN solve. The original40mV screen remains unchanged and may
remain failed. New artifacts describe a research candidate with measured error,
not a newly invented pass threshold or validated vehicle/lifetime model.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY","true")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np

from echem.m50t_candidate import build_candidate
from echem.parameters import parameter_hash
from tools.fit_m50t_bol import digest, measured, score, write


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_pin(path,expected,label):
    actual=digest(path)
    if actual!=expected:raise ValueError(f"{label} hash differs from the frozen fit")
    return actual


def extended_score(observed,q,v):
    result=score(observed,q,v)
    mask=(observed["q"]>=q[0])&(observed["q"]<=q[-1])
    residual=np.interp(observed["q"][mask],q,v)-observed["v"][mask]
    result.update(voltage_mean_bias_v=float(np.mean(residual)),
                  voltage_abs_p95_v=float(np.percentile(np.abs(residual),95)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-folder",type=Path,required=True)
    parser.add_argument("--artifact",type=Path,default=ROOT/"calibration/m50t_initial_state.json")
    args=parser.parse_args()
    folder=args.fit_folder.resolve();artifact=args.artifact.resolve()
    report_path=folder/"fixed_validation.json"
    if report_path.exists() or artifact.exists():
        raise ValueError("New validation and parameter artifact paths must not already exist")
    declaration_path=folder/"declared_fit.json"
    frozen_path=folder/"frozen_fit.json"
    original_report_path=folder/"report.json"
    declaration=read_json(declaration_path)
    frozen=read_json(frozen_path)
    original=read_json(original_report_path)
    selected=frozen["selected"]
    if not frozen.get("C_only_candidate_frozen"):
        raise ValueError("C-only fit has not been frozen")
    if frozen.get("D_used_for_fitting") or frozen.get("new_holdout_numeric_values_read"):
        raise ValueError("Frozen artifact does not preserve the declared holdout ordering")
    if original.get("selected")!=selected:
        raise ValueError("Original report selected candidate differs from frozen candidate")
    if selected.get("status")!="evaluated":
        raise ValueError("Frozen selection is not a successfully evaluated physical candidate")
    # Verify the code actually used for calibration, without importing or
    # re-running that optimizer. A later edited fit cannot certify this result.
    verify_pin(ROOT/"tools/m50t_bol_fit_inventory.py",declaration["code_sha256"],"fit code")
    verify_pin(ROOT/"echem/m50t_candidate.py",declaration["candidate_code_sha256"],"base candidate code")
    verify_pin(ROOT/"tools/fit_m50t_bol.py",declaration["shared_processing_dependency_sha256"],"curve processing code")
    if frozen["code_sha256"]!=declaration["code_sha256"]:
        raise ValueError("Fit declaration and freeze refer to different code")
    base,identity=build_candidate()
    base_sha=parameter_hash(base)
    if base_sha!=declaration["base_parameter_sha256"]:
        raise ValueError("Current base parameter dictionary differs from frozen calibration")
    if float(base["Nominal cell capacity [A.h]"])!=5.:
        raise ValueError("The frozen model requires rated5Ah, not fitted nominal capacity")
    area_key="Number of electrodes connected in parallel to make a cell"
    concentration_key="Initial concentration in positive electrode [mol.m-3]"
    updates={key:float(selected["parameter_updates"][key]) for key in (area_key,concentration_key)}
    if not .7<=selected["area_scale"]<=1.05 or not -.08<=selected["positive_initial_stoichiometry_shift"]<=.08:
        raise ValueError("Frozen selected fit exceeds the declared effective-state bounds")
    if not np.isclose(updates[area_key],float(base[area_key])*selected["area_scale"],rtol=1e-12,atol=1e-12):
        raise ValueError("Frozen effective-area update does not match selected area scale")
    expected_cp=float(base[concentration_key])+selected["positive_initial_stoichiometry_shift"]*float(base["Maximum concentration in positive electrode [mol.m-3]"])
    if not np.isclose(updates[concentration_key],expected_cp,rtol=1e-12,atol=1e-9):
        raise ValueError("Frozen initial-inventory update does not match selected stoichiometry shift")
    calibrated=base.copy();calibrated.update(updates)
    if parameter_hash(calibrated)!=selected["parameter_sha256"]:
        raise ValueError("Rebuilt selected parameter dictionary differs from evaluated fit")
    directory=ROOT/"datasets/m50t_cycling/source/kirkaldy_bol"
    paths={"C":directory/"cell_C_RPT0_C10_discharge.csv",
           "D":directory/"cell_D_RPT0_C10_discharge.csv",
           "newholdout":directory/"Expt4_cell_D_RPT0_C10_discharge_unseen.csv"}
    source_pins={"C":"source_C_sha256","D":"source_D_sha256","newholdout":"source_new_holdout_sha256"}
    hashes={key:verify_pin(path,declaration[source_pins[key]],f"{key} measurement") for key,path in paths.items()}
    trace_path=(folder/selected["trace"]).resolve()
    if trace_path.parent!=folder or trace_path.suffix!=".npz":
        raise ValueError("Frozen selected trace must be an NPZ directly inside the fit folder")
    with np.load(trace_path,allow_pickle=False) as raw:
        q=raw["q_ah"].copy();v=raw["voltage_v"].copy()
        t=raw["time_s"].copy();current=raw["current_a"].copy()
    if not all(np.isfinite(a).all() for a in (q,v,t,current)) or len(q)<2 or not len(q)==len(v)==len(t)==len(current):
        raise ValueError("Frozen DFN trace arrays are invalid")
    if np.any(np.diff(q)<=0) or np.any(np.diff(t)<=0) or np.any(current<=0):
        raise ValueError("Frozen trace is not a monotone discharge")
    integrated=float(np.trapezoid(current,t)/3600)
    if abs(float(q[-1])-selected["capacity_ah"])>1e-9 or abs(integrated-(q[-1]-q[0]))>1e-7+1e-4*q[-1]:
        raise ValueError("Frozen trace capacity disagrees with selected physical run")
    # First re-score C and check agreement with its frozen metrics. Other-cell
    # measurements are parsed only after all pins and C-trace consistency pass.
    c_score=extended_score(measured(paths["C"]),q,v)
    for key in ("capacity_error_pct","voltage_rmse_v","voltage_max_error_v","observed_point_coverage"):
        if not np.isclose(c_score[key],selected["C_score"][key],rtol=1e-10,atol=1e-10):
            raise ValueError("Frozen trace does not reproduce the recorded C score")
    scores={"fit_C":c_score,"previously_revealed_D":extended_score(measured(paths["D"]),q,v),
            "new_curve_Expt4_D":extended_score(measured(paths["newholdout"]),q,v)}
    pins={"declaration_sha256":digest(declaration_path),"fit_frozen_sha256":digest(frozen_path),
          "original_failed_or_passed_report_sha256":digest(original_report_path),
          "selected_trace_sha256":digest(trace_path),"selected_parameter_sha256":selected["parameter_sha256"],
          "base_parameter_sha256":base_sha,"source_files_sha256":hashes,
          "fit_code_sha256":declaration["code_sha256"],"candidate_code_sha256":declaration["candidate_code_sha256"],
          "curve_processing_code_sha256":declaration["shared_processing_dependency_sha256"],
          "scoring_code_sha256":digest(Path(__file__))}
    validation={"schema_version":1,"status":"frozen_candidate_scored_without_refitting",
        "use_scope":"research_candidate_with_documented_error",
        "original_BOL_screen_passed":bool(original["BOL_screen_passed"]),
        "original_provisional_screen_not_standard":declaration["provisional_screen_not_standard"],
        "original_report_modified":False,"new_pass_threshold_defined":False,
        "parameter_refit_performed":False,"DFN_solve_performed":False,
        "selected_call":selected["call"],"area_scale":selected["area_scale"],
        "positive_initial_stoichiometry_shift":selected["positive_initial_stoichiometry_shift"],
        "nominal_rated_capacity_ah":5.,"optimizer_success":bool(frozen.get("optimizer_success",False)),
        "budget_reached":bool(frozen.get("budget_reached",False)),"scores":scores,
        "new_holdout_numeric_curve_parsed_now_after_fit_freeze":True,
        "new_holdout_used_to_select_parameters":False,"previous_D_was_already_revealed":True,
        **pins,"calibration_scope":"C-only mild C/10 RPT0 effective initial state; other fresh cells from same study checked afterward",
        "limitations":["Original40mV provisional criterion is retained even when failed",
            "An optimizer-budget best candidate is not an identified material parameter set",
            "Voltage metrics use covered native measured points; coverage reported separately",
            "Measured temperature history and formation history not replayed",
            "No dynamic driving, broad-temperature, pack, degradation or RUL validation"],
        "real_vehicle_validated":False,"ageing_validated":False,"RUL_validated":False}
    write(report_path,validation)
    initial_state={"schema_version":1,"cell_name":"M50T_target_effective_BOL_candidate",
        "base_parameter_sha256":base_sha,"parameter_updates":updates,"rated_nominal_capacity_ah":5.,
        "source_files_sha256":hashes,"fit_frozen_sha256":pins["fit_frozen_sha256"],
        "validation_report_sha256":digest(report_path),"selected_trace_sha256":pins["selected_trace_sha256"],
        "selected_parameter_sha256":selected["parameter_sha256"],
        "fit_code_sha256":declaration["code_sha256"],"candidate_code_sha256":declaration["candidate_code_sha256"],
        "original_BOL_screen_passed":bool(original["BOL_screen_passed"]),
        "use_scope":"research_candidate_with_documented_error",
        "calibration_scope":validation["calibration_scope"],"limitations":validation["limitations"],
        "optimizer_success":validation["optimizer_success"],"budget_reached":validation["budget_reached"],
        "real_vehicle_validated":False,"ageing_validated":False,"RUL_validated":False}
    artifact.parent.mkdir(parents=True,exist_ok=True)
    write(artifact,initial_state)
    print(json.dumps({"status":validation["status"],"original_BOL_screen_passed":validation["original_BOL_screen_passed"],
                      "scores":scores,"validation":str(report_path),"initial_state_artifact":str(artifact)},ensure_ascii=False),flush=True)
    return 0


if __name__=="__main__":raise SystemExit(main())
