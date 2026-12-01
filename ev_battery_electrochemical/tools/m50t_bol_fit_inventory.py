"""C-only effective area/initial-inventory fit of the composite DFN candidate.

Rated capacity stays5Ah. This is an effective initial-state calibration, not
microscopic electrode identification, cycle/calendar ageing fitting, or vehicle
validation. Previously revealed D is a secondary check. New Expt4_D is parsed
only after the C-only fit is frozen. No existing candidate defaults are changed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pybamm
from scipy.optimize import least_squares

from echem.m50t_candidate import MESH, OPTIONS, build_candidate
from echem.parameters import parameter_hash
from tools.fit_m50t_bol import digest, measured, score, write

BOUNDS=np.array([[.70,-.08],[1.05,.08]],dtype=float)
START=np.array([.852273,0.],dtype=float)
MAX_EVALUATIONS=18
SOFT_SECONDS=120.
CAPACITY_WEIGHT_AH=.02
VOLTAGE_WEIGHT_V=.02
GRID_FRACTIONS=np.linspace(.005,.99,30)


class BudgetReached(RuntimeError):
    pass


def effective_parameters(area_scale,positive_stoichiometry_shift):
    """Scale effective area only; shift positive initial lithium inventory."""
    area_scale=float(area_scale);shift=float(positive_stoichiometry_shift)
    if not math.isfinite(area_scale) or not math.isfinite(shift):
        raise ValueError("Fit parameters must be finite")
    if not BOUNDS[0,0]<=area_scale<=BOUNDS[1,0] or not BOUNDS[0,1]<=shift<=BOUNDS[1,1]:
        raise ValueError("Fit parameters violate declared bounds")
    p,identity=build_candidate()
    cmax=float(p["Maximum concentration in positive electrode [mol.m-3]"])
    concentration=float(p["Initial concentration in positive electrode [mol.m-3]"])+shift*cmax
    if not 0<concentration<cmax:
        raise ValueError("Positive initial lithium concentration outside physical bounds")
    updates={"Number of electrodes connected in parallel to make a cell":
                 float(p["Number of electrodes connected in parallel to make a cell"])*area_scale,
             "Initial concentration in positive electrode [mol.m-3]":concentration,
             "Ambient temperature [K]":298.15,"Initial temperature [K]":298.15}
    p.update(updates)
    if float(p["Nominal cell capacity [A.h]"])!=5.:
        raise ValueError("Declared rated nominal capacity must remain5Ah")
    symbolic=pybamm.LithiumIonParameters(OPTIONS)
    target_li_mol=float(p.evaluate(symbolic.n_Li_particles_init))
    if not math.isfinite(target_li_mol) or target_li_mol<=0:
        raise ValueError("Invalid target particle lithium inventory")
    inventory={"target_initial_particle_lithium_mol":target_li_mol,
        "target_initial_particle_lithium_ah":target_li_mol*96485.33212331/3600,
        "positive_initial_stoichiometry_before_SOC_mapping":concentration/cmax,
        "basis":"effective fitted initial particle inventory; not measured LLI or material identification"}
    return p,identity,updates,inventory


def evaluate(x,out,number):
    p,identity,updates,inventory=effective_parameters(*x)
    model=pybamm.lithium_ion.DFN(options=OPTIONS)
    protocol=[pybamm.step.current(-1.5,duration=20000,termination="4.2 V",skip_ok=False),
              pybamm.step.voltage(4.2,duration=20000,termination="0.05 A",skip_ok=False),
              pybamm.step.rest(3600),
              pybamm.step.current(.5,duration=50000,termination="2.5 V",skip_ok=False)]
    sim=pybamm.Simulation(model,parameter_values=p,
        experiment=pybamm.Experiment(protocol,period="30 seconds"),
        var_pts={getattr(pybamm.standard_spatial_vars,k):v for k,v in MESH.items()},
        solver=pybamm.IDAKLUSolver(rtol=1e-7,atol=1e-8,options={"num_threads":1}))
    began=time.perf_counter()
    solution=sim.solve(initial_soc=.2,calc_esoh=False)
    terminations=[str(step.termination) for cycle in solution.cycles for step in cycle.steps]
    if len(terminations)!=4 or not("event" in terminations[0] and "4.2" in terminations[0]
            and "event" in terminations[1] and "0.05" in terminations[1]
            and terminations[2]=="final time"
            and "event" in terminations[3] and "2.5" in terminations[3]):
        raise ValueError("CC/CV/rest/discharge endpoints not reached: "+str(terminations))
    li=np.asarray(solution["Total lithium in particles [mol]"].entries,dtype=float).reshape(-1)
    if not len(li) or not np.isfinite(li).all():
        raise ValueError("Nonfinite particle lithium inventory")
    initial_li=float(li[0]);target=inventory["target_initial_particle_lithium_mol"]
    inventory_error=abs(initial_li-target)
    if inventory_error>1e-8+1e-5*target:
        raise ValueError(f"SOC initialization reset fitted lithium inventory: target{target}, actual{initial_li}")
    if float(np.ptp(li))>1e-8+1e-5*target:
        raise ValueError("Particle lithium not conserved with native degradation disabled")
    discharge=solution.cycles[-1].steps[-1]
    q=np.asarray(discharge["Discharge capacity [A.h]"].entries,dtype=float).reshape(-1);q=q-q[0]
    v=np.asarray(discharge["Voltage [V]"].entries,dtype=float).reshape(-1)
    t=np.asarray(discharge["Time [s]"].entries,dtype=float).reshape(-1)
    current=np.asarray(discharge["Current [A]"].entries,dtype=float).reshape(-1)
    if not all(np.isfinite(a).all() for a in (q,v,t,current)) or len(q)<2 or np.any(np.diff(q)<=0) or np.any(np.diff(t)<=0):
        raise ValueError("Invalid DFN discharge trajectory")
    integrated=float(np.trapezoid(current,t)/3600)
    if abs(integrated-q[-1])>1e-7+1e-4*q[-1]:
        raise ValueError("DFN capacity/current integral mismatch")
    filename=f"candidate_{number:02d}.npz"
    np.savez_compressed(out/filename,q_ah=q,voltage_v=v,time_s=t-t[0],current_a=current)
    record={"call":number,"status":"evaluated","area_scale":float(x[0]),
        "positive_initial_stoichiometry_shift":float(x[1]),"nominal_rated_capacity_ah":5.,
        "parameter_updates":updates,"parameter_sha256":parameter_hash(p),
        "capacity_ah":float(q[-1]),"integrated_discharge_ah":integrated,
        "all_terminations":terminations,"trace":filename,"wall_seconds":time.perf_counter()-began,
        "initial_inventory":{**inventory,"actual_initial_particle_lithium_mol":initial_li,
            "initial_inventory_error_mol":inventory_error,
            "particle_lithium_span_mol_during_protocol":float(np.ptp(li))}}
    return record,q,v


def declaration(cpath,dpath,hpath):
    base,identity=build_candidate()
    return {"schema_version":1,"fit_cell":"Expt2_2_C",
        "previously_revealed_secondary_check":"Expt2_2_D",
        "new_unseen_cell":"Expt4_D","new_holdout_chosen_by":"different cell,25C RPT0; no curve values inspected before fit freeze",
        "source_C_sha256":digest(cpath),"source_D_sha256":digest(dpath),
        "source_new_holdout_sha256":digest(hpath),"source_doi":"10.5281/zenodo.10637534",
        "candidate_identity":identity,"base_parameter_sha256":parameter_hash(base),
        "model":"DFN graphite/silicon composite","model_options":OPTIONS,"mesh":MESH,
        "rated_nominal_capacity_ah":5.,"rated_nominal_capacity_fitted":False,
        "fit_parameters":["effective electrode-interface area scale","positive initial stoichiometry shift changing initial particle lithium inventory"],
        "bounds":BOUNDS.tolist(),"initial_guess":START.tolist(),
        "objective":{"C_capacity_error_scale_ah":CAPACITY_WEIGHT_AH,
            "C_voltage_error_scale_v":VOLTAGE_WEIGHT_V,"fixed_C_capacity_fractions":GRID_FRACTIONS.tolist(),
            "voltage_normalization":"divide voltage residuals by0.02V*sqrt(30), balance RMSvoltage and capacity residual",
            "missing_grid_coverage":"candidate receives fixed penalty; no voltage extrapolation",
            "D_or_new_holdout_select_parameters":False},
        "maximum_DFN_model_evaluations":MAX_EVALUATIONS,
        "wall_budget_policy":f"{SOFT_SECONDS}s soft between-evaluation bound; individual DFN solve is not preempted",
        "Jacobian_absolute_forward_steps":[.001,.002],
        "precharge":"nominal -1.5A to4.2V,CV50mA,1h rest; original formation sequence not replayed",
        "initial_soc":.2,"initial_inventory_check":"actual initial particle lithium must equal the declared parameter inventory after SOC mapping",
        "temperature":"ambient25C, measured cell temperature histories not replayed",
        "output_period_s":30,"solver_settings":{"rtol":1e-7,"atol":1e-8,"num_threads":1},
        "native_SEI_plating":False,"general_lifetime_fit":False,"physical_material_identification":False,
        "provisional_screen_not_standard":{"C_capacity_error_pct":1.,"other_cell_capacity_error_pct":2.,
            "voltage_rmse_v_on_covered_native_points":.04,"native_point_coverage":.99},
        "pybamm_version":pybamm.__version__,"code_sha256":digest(Path(__file__)),
        "candidate_code_sha256":digest(ROOT/"echem/m50t_candidate.py"),
        "shared_processing_dependency_sha256":digest(ROOT/"tools/fit_m50t_bol.py")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--declare-only",action="store_true")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    directory=ROOT/"datasets/m50t_cycling/source/kirkaldy_bol"
    cpath=directory/"cell_C_RPT0_C10_discharge.csv"
    dpath=directory/"cell_D_RPT0_C10_discharge.csv"
    hpath=directory/"Expt4_cell_D_RPT0_C10_discharge_unseen.csv"
    declared=declaration(cpath,dpath,hpath)
    write(out/"declared_fit.json",declared)
    if args.declare_only:
        print("Declaration written; no measurement curves parsed and no DFN run",flush=True)
        return 0
    c=measured(cpath)
    grid=c["q"][-1]*GRID_FRACTIONS
    observed_v=np.interp(grid,c["q"],c["v"])
    started=time.perf_counter();journal=[];cache={};successful=[];count=0
    def objective(x):
        nonlocal count
        x=np.asarray(x,dtype=float);key=tuple(float(v) for v in x)
        if key in cache:return cache[key]
        if count>=MAX_EVALUATIONS or time.perf_counter()-started>=SOFT_SECONDS:
            raise BudgetReached("Declared model-call or softwall bound reached")
        count+=1
        record={"call":count,"area_scale":float(x[0]),"positive_initial_stoichiometry_shift":float(x[1]),"status":"started"}
        write(out/f"candidate_{count:02d}.json",record)
        try:
            record,q,v=evaluate(x,out,count)
            if q[0]>grid[0] or q[-1]<grid[-1]:
                record["status"]="insufficient_fixed_C_grid_coverage"
                residual=np.full(31,1000.+abs(q[-1]-c["q"][-1])/CAPACITY_WEIGHT_AH)
            else:
                residual=np.r_[(np.interp(grid,q,v)-observed_v)/(VOLTAGE_WEIGHT_V*np.sqrt(len(grid))),
                               (q[-1]-c["q"][-1])/CAPACITY_WEIGHT_AH]
                record["objective_sum_squares"]=float(residual@residual)
                record["C_score"]=score(c,q,v)
                successful.append(record.copy())
        except Exception as exc:
            record.update(status="failed",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
            residual=np.full(31,1000.+float(np.linalg.norm(x)))
        if not np.isfinite(residual).all():raise ValueError("Nonfinite objective")
        journal.append(record);write(out/f"candidate_{count:02d}.json",record);write(out/"candidate_journal.json",journal)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        cache[key]=residual
        return residual
    def jacobian(x):
        baseline=objective(x);jac=np.empty((len(baseline),2))
        for axis,step in enumerate((.001,.002)):
            trial=np.asarray(x,dtype=float).copy()
            if trial[axis]+step>BOUNDS[1,axis]:step=-step
            trial[axis]+=step
            jac[:,axis]=(objective(trial)-baseline)/step
        return jac
    optimizer=None;optimizer_error=None
    try:
        optimizer=least_squares(objective,START,jac=jacobian,bounds=(BOUNDS[0],BOUNDS[1]),
            x_scale=np.array([.1,.02]),max_nfev=MAX_EVALUATIONS,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    except BudgetReached as exc:
        optimizer_error=str(exc)
    if not successful:
        report={"status":"no_valid_candidate","BOL_screen_passed":False,"trials":journal,
                "D_numeric_values_read":False,"new_holdout_numeric_values_read":False,
                "optimizer_success":bool(optimizer.success) if optimizer is not None else False,
                "optimizer_error":optimizer_error,"model_evaluations":count,
                "wall_seconds":time.perf_counter()-started,
                "real_vehicle_validated":False,"ageing_validated":False}
        write(out/"report.json",report);return 2
    selected=min(successful,key=lambda record:record["objective_sum_squares"])
    optimizer_status={"optimizer_success":bool(optimizer.success) if optimizer is not None else False,
        "optimizer_message":str(optimizer.message) if optimizer is not None else None,
        "optimizer_error":optimizer_error,"budget_reached":optimizer_error is not None or (
            optimizer is not None and optimizer.status==0),
        "model_evaluations":count}
    limits=declared["provisional_screen_not_standard"]
    c_checks={"C_capacity":abs(selected["C_score"]["capacity_error_pct"])<=limits["C_capacity_error_pct"],
              "C_voltage":selected["C_score"]["voltage_rmse_v"]<=limits["voltage_rmse_v_on_covered_native_points"],
              "C_coverage":selected["C_score"]["observed_point_coverage"]>=limits["native_point_coverage"]}
    frozen={"selected":selected,"selection":"minimum declared C-only objective over valid evaluated candidates",
            "C_only_candidate_frozen":True,
            "freeze_scope":"best valid evaluated C-only candidate; optimizer convergence is a separate status",
            **optimizer_status,"C_screen_checks":c_checks,
            "D_used_for_fitting":False,"D_previously_revealed":True,
            "new_holdout_numeric_values_read":False,"source_C_sha256":declared["source_C_sha256"],
            "code_sha256":declared["code_sha256"],"nominal_rated_capacity_ah":5.}
    write(out/"frozen_fit.json",frozen)
    if not all(c_checks.values()):
        report={"status":"C_screen_failed_holdouts_preserved","BOL_screen_passed":False,
            "checks":c_checks,"selected":selected,"trials":journal,**optimizer_status,
            "D_previously_revealed":True,"D_used_for_fitting":False,
            "D_numeric_values_read":False,"new_holdout_numeric_values_read":False,
            "holdout_policy":"C self-screen failed; no secondary or new holdout curve parsed",
            "wall_seconds":time.perf_counter()-started,"real_vehicle_validated":False,
            "dynamic_drive_validated":False,"temperature_range_validated":False,
            "physical_material_identification":False,"ageing_validated":False,"RUL_validated":False}
        write(out/"report.json",report)
        print(json.dumps(report,ensure_ascii=False),flush=True)
        return 2
    # No measurement values from either check are parsed until the fit artifact
    # exists and is read back. Digesting files before freeze is only integrity IO.
    frozen_read=json.loads((out/"frozen_fit.json").read_text(encoding="utf-8"))
    if not frozen_read["C_only_candidate_frozen"] or frozen_read["new_holdout_numeric_values_read"]:
        raise ValueError("Invalid fit-freeze ordering")
    with np.load(out/selected["trace"]) as raw:q,v=raw["q_ah"],raw["voltage_v"]
    dscore=score(measured(dpath),q,v)
    hscore=score(measured(hpath),q,v)
    checks={"C_capacity":abs(selected["C_score"]["capacity_error_pct"])<=limits["C_capacity_error_pct"],
            "previous_D_capacity":abs(dscore["capacity_error_pct"])<=limits["other_cell_capacity_error_pct"],
            "new_holdout_capacity":abs(hscore["capacity_error_pct"])<=limits["other_cell_capacity_error_pct"]}
    for name,result in (("C",selected["C_score"]),("previous_D",dscore),("new_holdout",hscore)):
        checks[name+"_voltage"]=result["voltage_rmse_v"]<=limits["voltage_rmse_v_on_covered_native_points"]
        checks[name+"_coverage"]=result["observed_point_coverage"]>=limits["native_point_coverage"]
    stable=all(digest(path)==declared[key] for path,key in (
        (cpath,"source_C_sha256"),(dpath,"source_D_sha256"),(hpath,"source_new_holdout_sha256"),
        (Path(__file__),"code_sha256"),(ROOT/"echem/m50t_candidate.py","candidate_code_sha256"),
        (ROOT/"tools/fit_m50t_bol.py","shared_processing_dependency_sha256")))
    report={"status":"completed" if stable else "source_changed_during_run",
        "BOL_screen_passed":bool(stable and all(checks.values())),"checks":checks,"selected":selected,
        "previously_revealed_D_check":dscore,"new_unseen_Expt4_D_check":hscore,
        "new_holdout_read_only_after_C_fit_freeze":True,"new_holdout_used_for_fitting":False,
        "D_previously_revealed":True,"D_used_for_fitting":False,
        "optimizer_success":bool(optimizer.success) if optimizer is not None else False,
        "optimizer_message":optimizer_status["optimizer_message"],
        "budget_reached":optimizer_status["budget_reached"],
        "optimizer_error":optimizer_error,"model_evaluations":count,"trials":journal,
        "source_hashes_stable":stable,"wall_seconds":time.perf_counter()-started,
        "scope":"mild C/10 RPT0 effective area and initial inventory only; same study, independent fresh cells",
        "real_vehicle_validated":False,"dynamic_drive_validated":False,"temperature_range_validated":False,
        "physical_material_identification":False,"ageing_validated":False,"RUL_validated":False}
    write(out/"report.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return 0 if stable else 2


if __name__=="__main__":raise SystemExit(main())
