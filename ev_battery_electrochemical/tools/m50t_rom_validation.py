"""Independent held-out validation of the experimental LOCAL M50T DFN ROM.

The teacher is the original reference-mesh calibrated composite DFN. The ROM
basis is derived only from its initial state/Jacobians and declared forcing
currents. Validation histories are never supplied as training snapshots. This
cell-only screen cannot approve pack KCL,3456-cell extrema, a CSV pipeline,
real-vehicle accuracy,100cycles, or general driving outside the local domain.
"""
from __future__ import annotations

import argparse
import copy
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

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from m50t_benchmark_parallel import ProcessMeter,stop_tree,runtime_metadata
from m50t_benchmark_spme import json_primitives,write_json,model_receipt

FORCING_CURRENTS=(-3.,-1.,0.,1.,3.)
FAST_MESH=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
PROTOCOLS={
    "signed_unseen":[.5,-1.5,2.,0.,-.75,1.25],
    "memory_a":[1.5,1.5,-1.5,-1.5,0.,0.],
    "memory_b":[-1.5,-1.5,1.5,1.5,0.,0.],
    "step_relaxation":[.5,.5,.5,.5,0.,0.,0.,0.],
    "ambient_shift":[.5,-.5,1.5,-1.5,0.,0.],
    "balanced_54s":([.5]*4+[0.]*10+[-.5]*4+[0.]*10+
                    [1.5]*3+[0.]*10+[-1.5]*3+[0.]*10),
}


def content_hash(value):
    return hashlib.sha256(json.dumps(json_primitives(value),sort_keys=True,separators=(",", ":"),allow_nan=False).encode()).hexdigest()


def protocol(name):
    currents=PROTOCOLS[name]
    ambient=[25.,26.,24.,25.,26.,25.] if name=="ambient_shift" else [25.]*len(currents)
    return [dict(dt_s=1.,current_a=i,ambient_c=t,capacity_retention=1.,extra_resistance_ohm=0.)
            for i,t in zip(currents,ambient,strict=True)]


def assert_holdout_disjoint(training_hashes,validation_hashes):
    overlap=set(training_hashes)&set(validation_hashes)
    if overlap:raise ValueError("Validation trajectory appears in ROM training provenance: "+str(sorted(overlap)))
    return True


def sources():
    files=[SCRIPT,ROOT/"tools/m50t_benchmark_parallel.py",ROOT/"tools/m50t_benchmark_spme.py"]
    for folder,pattern in (("echem","*.py"),("calibration","m50t_*.json")):
        files.extend((ROOT/folder).glob(pattern))
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files)) if p.is_file()}


def brief(state):
    result={k:state[k] for k in ("time_s","cell_current_a","voltage_v","temperature_c","reference_soc","nominal_capacity_ah","counters")}
    for key in ("soc_electrode_reference","rom_scope","inventory_residual","inventory_residual_mol",
                "inventory_residual_relative","inventory_relative_residual","inventory_conservation",
                "lithium_inventory_mol","lithium_inventory_residual_mol",
                "source_evaluated_lithium_inventory_mol","source_evaluated_inventory_residual_mol",
                "rom_reanchor_count","rom_state_basis"):
        if key in state:result[key]=state[key]
    return json_primitives(result)


def snapshot_hash(engine):
    return content_hash(engine.checkpoint())


def noncommitting_warmup(engine):
    """Warm solver/observer/dt caches without accepting a physical interval."""
    origin=engine.runtime_snapshot();before=snapshot_hash(engine)
    tick=time.perf_counter();preview_unchanged=False
    try:
        candidate=engine.preview_step(1.,.25,25.,capacity_retention=1.,extra_resistance_ohm=0.)
        engine.preview_state(candidate)
        preview_unchanged=snapshot_hash(engine)==before
        if not preview_unchanged:raise RuntimeError("Noncommitting warm-up changed accepted engine state")
    finally:
        engine.restore_runtime(origin)
    restored=snapshot_hash(engine)==before
    if not restored:raise RuntimeError("Warm-up origin restore changed accepted engine state")
    return dict(wall_seconds=time.perf_counter()-tick,dt_s=1.,current_a=.25,ambient_c=25.,
        commit_called=False,accepted_state_unchanged_after_preview=preview_unchanged,
        accepted_state_unchanged_after_restore=restored,origin_checkpoint_sha256=before,
        basis_refitted=False,heldout_trajectory_used=False,
        scope="first native solve/observer and dt cache warm-up only; excluded from timed validation cases")


def compare_initial_states(teacher,rom):
    errors={name:abs(teacher[key]-rom[key])*factor for name,key,factor in
        (("voltage_v","voltage_v",1.),("temperature_c","temperature_c",1.),
         ("soc_fraction","reference_soc",1.),("current_a","cell_current_a",1.),("time_s","time_s",1.))}
    limits=dict(voltage_v=1e-6,temperature_c=1e-6,soc_fraction=1e-10,current_a=1e-12,time_s=1e-10)
    return dict(passed=all(math.isfinite(errors[k]) and errors[k]<=v for k,v in limits.items()),
                max_errors=errors,limits=limits,scope="exact same initial physical anchor, not a settling interval")


def compare_traces(teacher,rom):
    if len(teacher)!=len(rom) or not teacher:
        return dict(passed=False,reason="Different or empty accepted trajectory lengths",speedup_comparable=False)
    maxima={k:0. for k in ("voltage_v","temperature_c","soc_pp","charge_ah","discharge_ah",
        "signed_current_a","time_s","charge_energy_j","discharge_energy_j","boundary_heat_j",
        "ROM_reported_inventory_residual_mol","source_evaluated_ROM_inventory_residual_mol")}
    inventory_available=all("lithium_inventory_residual_mol" in row["state"]
        and "source_evaluated_inventory_residual_mol" in row["state"] for row in rom)
    energies=dict(teacher_charge_j=0.,rom_charge_j=0.,teacher_discharge_j=0.,rom_discharge_j=0.,
                  teacher_boundary_heat_j=0.,rom_boundary_heat_j=0.)
    for a,b in zip(teacher,rom,strict=True):
        x,y=a["state"],b["state"]
        for name,key in (("voltage_v","voltage_v"),("temperature_c","temperature_c"),
                         ("signed_current_a","cell_current_a"),("time_s","time_s")):
            maxima[name]=max(maxima[name],abs(x[key]-y[key]))
        maxima["soc_pp"]=max(maxima["soc_pp"],100*abs(x["reference_soc"]-y["reference_soc"]))
        for name in ("charge_ah","discharge_ah"):
            maxima[name]=max(maxima[name],abs(x["counters"][name]-y["counters"][name]))
        if inventory_available:
            maxima["ROM_reported_inventory_residual_mol"]=max(maxima["ROM_reported_inventory_residual_mol"],abs(y["lithium_inventory_residual_mol"]))
            maxima["source_evaluated_ROM_inventory_residual_mol"]=max(maxima["source_evaluated_ROM_inventory_residual_mol"],abs(y["source_evaluated_inventory_residual_mol"]))
        for prefix,row in (("teacher",a),("rom",b)):
            energy=row["state"]["voltage_v"]*row["state"]["cell_current_a"]*row["input"]["dt_s"]
            energies[prefix+"_charge_j"]+=max(-energy,0.)
            energies[prefix+"_discharge_j"]+=max(energy,0.)
            energies[prefix+"_boundary_heat_j"]+=row["mean_heat_to_boundary_w"]*row["input"]["dt_s"]
    for kind in ("charge","discharge"):
        maxima[kind+"_energy_j"]=abs(energies["teacher_"+kind+"_j"]-energies["rom_"+kind+"_j"])
        maxima[kind+"_energy_relative"]=maxima[kind+"_energy_j"]/max(abs(energies["teacher_"+kind+"_j"]),1e-9)
    maxima["boundary_heat_j"]=abs(energies["teacher_boundary_heat_j"]-energies["rom_boundary_heat_j"])
    limits=dict(voltage_v=.01,temperature_c=.25,soc_pp=.05,charge_ah=1e-10,discharge_ah=1e-10,
        signed_current_a=1e-12,time_s=1e-10,charge_energy_relative=.01,discharge_energy_relative=.01,
        boundary_heat_j=.05,ROM_reported_inventory_residual_mol=1e-10,
        source_evaluated_ROM_inventory_residual_mol=1e-10)
    passed=inventory_available and all(math.isfinite(maxima[k]) and maxima[k]<=bound for k,bound in limits.items())
    return dict(passed=passed,max_errors=maxima,engineering_limits=limits,limits_are_external_standard=False,
        inventory_fields_available=inventory_available,inventory_missing_is_not_zero_or_pass=True,
        endpoint_energy_quadrature=True,integrated_totals=energies,speedup_comparable=True,
        teacher_wall_s=sum(s["wall_seconds"] for s in teacher),rom_wall_s=sum(s["wall_seconds"] for s in rom),
        integration_speedup=sum(s["wall_seconds"] for s in teacher)/max(sum(s["wall_seconds"] for s in rom),1e-12))


def atomic_rejection_probe(rom,inputs,label):
    before=snapshot_hash(rom);error=None;returned=False
    started=time.perf_counter()
    try:
        rom.step(inputs["dt_s"],inputs["current_a"],inputs["ambient_c"],
                 capacity_retention=inputs["capacity_retention"],extra_resistance_ohm=inputs["extra_resistance_ohm"])
        returned=True
    except Exception as exc:error=dict(type=type(exc).__name__,message=str(exc))
    unchanged=snapshot_hash(rom)==before
    controlled=bool(error and (error["type"] in ("ROMDomainError","ROMOutOfDomainError","StepRejectedError","ValueError")
                              or error["type"].endswith(("DomainError","RejectedError","LimitError"))))
    return dict(label=label,input=inputs,rejected=not returned,exception=error,state_unchanged=unchanged,
        rejection_is_controlled=controlled,passed=not returned and unchanged and controlled,wall_seconds=time.perf_counter()-started,
        no_DFN_fallback_invoked=True)


def run_child(path):
    spec=json.loads(Path(path).read_text(encoding="utf-8"));out=Path(spec["output"])
    result=dict(status="starting",validation_scope="local_cell_ROM_only",cases=[],
        production_default_changed=False,history_or_public_CSV_written=False,
        pack_KCL_or_extrema_validated=False,real_vehicle_validated=False,
        full_cycle_measured=False,approved_for_production=False)
    write_json(out/"result.json",result);started=time.perf_counter()
    def interrupted(signum,frame):raise TimeoutError("Independent ROM screen wall budget reached")
    signal.signal(signal.SIGINT,interrupted)
    if hasattr(signal,"SIGTERM"):signal.signal(signal.SIGTERM,interrupted)
    try:
        if sources()!=spec["sources"]:raise RuntimeError("Frozen sources changed")
        from echem.m50t_calibrated import build_calibrated_candidate
        from echem.m50t_candidate import OPTIONS,MESH
        from echem.shared_engine import SharedDFNTemplate
        from echem.m50t_rom import LocalDFNROM,ROMDomain
        from echem.m50t_execution import resolve_compile_policy,activate_compile_policy,verify_template_backend
        import numpy as np
        policy=resolve_compile_policy(spec["compile_solver"]);activate_compile_policy(policy)
        parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
        tick=time.perf_counter()
        selected_mesh=MESH if spec["teacher_mesh"]=="reference" else FAST_MESH
        template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=selected_mesh,
            empirical_aging=True,initial_soc=spec["initial_soc"],initial_temperature_c=25.,
            solver_settings={"options":{"num_threads":1,"compile":policy["compile_solver"]}})
        teacher=template.create_cell(capacity_scale=1.)
        result["teacher_construction_wall_seconds"]=time.perf_counter()-tick
        result["teacher_model"]=model_receipt(teacher)
        result["teacher_actual_execution_receipt"]=verify_template_backend(template,policy)
        result["teacher_mesh_profile"]=spec["teacher_mesh"]
        result["teacher_initial_state"]=brief(teacher.state)
        before=snapshot_hash(teacher)
        local_horizon=spec["reanchor_local_horizon"] or 120.
        domain=ROMDomain(current_min_a=-3.,current_max_a=3.,soc_radius_fraction=.02,
                         temperature_radius_c=3.,max_step_s=10.,max_horizon_s=local_horizon)
        tick=time.perf_counter()
        kwargs=dict(order=spec["order"],domain=domain,forcing_currents_a=FORCING_CURRENTS,
                    anchor_current_a=1.,compile_online=spec["compile_rom"])
        if spec["reanchor_local_horizon"]:
            from echem.m50t_rom_reanchor import ReanchoredDFNROM
            rom=ReanchoredDFNROM.from_cell(teacher,global_horizon_s=600.,**kwargs)
            result["ROM_kind"]="fixed_qR_approximate_state_preserving_reanchor"
        else:
            rom=LocalDFNROM.from_cell(teacher,training_snapshots=None,**kwargs)
            result["ROM_kind"]="bounded_local"
        result["ROM_construction_wall_seconds"]=time.perf_counter()-tick
        result["ROM_construction_did_not_advance_teacher"]=snapshot_hash(teacher)==before
        if not result["ROM_construction_did_not_advance_teacher"]:raise RuntimeError("ROM constructor changed its teacher anchor")
        result["ROM_initial_state"]=brief(rom.state)
        result["initial_state_comparison"]=compare_initial_states(teacher.state,rom.state)
        result["ROM_checkpoint_metadata"]=rom.checkpoint()
        result["ROM_operator_diagnostics"]=rom.operator_diagnostics
        result["ROM_basis_diagnostics"]=rom.basis_diagnostics
        result["ROM_actual_online_execution_policy"]=rom.online_execution_policy
        result["noncommitting_warmup"]={"teacher":noncommitting_warmup(teacher),
                                        "ROM":noncommitting_warmup(rom)}
        source_model=teacher.simulation.built_model
        inventory_expression=source_model.get_processed_variable_or_event("Total lithium [mol]")
        def independently_evaluated_inventory(engine):
            active=engine.local if hasattr(engine,"local") else engine
            if hasattr(active,"reconstruct_full_state"):
                y=np.asarray(active.reconstruct_full_state(),float).reshape(-1,1)
            else:y=np.asarray(active._accepted_solution.all_ys[-1],float)[:,-1:]
            value=np.asarray(inventory_expression.evaluate(float(engine.state["time_s"]),y=y,
                inputs=active.checkpoint()["inputs"]),float).reshape(-1)
            return float(value[0])
        initial_inventory=independently_evaluated_inventory(teacher)
        result["training_provenance"]=dict(trajectory_hashes=[],training_snapshots_used=False,
            initial_DFN_anchor_only=True,forcing_currents_a=FORCING_CURRENTS,anchor_current_a=1.,
            basis_is_derived_not_trained_on_holdout=True)
        validation_hashes=[content_hash(protocol(name)) for name in spec["cases"]]
        assert_holdout_disjoint([],validation_hashes)
        result["heldout_protocol_hashes"]=dict(zip(spec["cases"],validation_hashes,strict=True))
        initial_teacher=teacher.runtime_snapshot();initial_rom=rom.runtime_snapshot()
        for name in spec["cases"]:
            teacher.restore_runtime(initial_teacher);rom.restore_runtime(initial_rom)
            steps=protocol(name)
            case=dict(name=name,protocol_sha256=content_hash(steps),teacher=[],rom=[],status="running")
            for engine,key in ((teacher,"teacher"),(rom,"rom")):
                for entry in steps:
                    tick=time.perf_counter()
                    try:
                        candidate=engine.preview_step(entry["dt_s"],entry["current_a"],entry["ambient_c"],
                            capacity_retention=entry["capacity_retention"],extra_resistance_ohm=entry["extra_resistance_ohm"])
                        state=engine.commit_preview(candidate)
                        elapsed=time.perf_counter()-tick
                        oracle=independently_evaluated_inventory(engine)
                        state=dict(state,source_evaluated_lithium_inventory_mol=oracle,
                                   source_evaluated_inventory_residual_mol=oracle-initial_inventory)
                        row=dict(input=entry,state=brief(state),wall_seconds=elapsed,
                            mean_heat_to_boundary_w=float(candidate["mean_heat_to_boundary_w"]))
                        case[key].append(row)
                    except Exception as error:
                        case["status"]=key+"_rejected"
                        case["rejection"]=dict(type=type(error).__name__,message=str(error),attempted_input=entry,
                            time_s=float(engine.state["time_s"]))
                        break
                if case["status"]!="running":break
            if case["status"]=="running":case["status"]="completed"
            case["comparison"]=compare_traces(case["teacher"],case["rom"])
            if hasattr(rom,"_reanchors"):
                case["reanchor_receipts"]=copy.deepcopy(rom._reanchors)
                case["reanchor_count"]=len(rom._reanchors)
                case["reanchor_state_basis"]="decoded_ROM_approximate_not_new_DFN_ground_truth"
            result["cases"].append(case);write_json(out/"result.json",result)
        result["out_of_domain_atomic_rejections"]=[]
        probes=[("current",dict(dt_s=1.,current_a=4.,ambient_c=25.,capacity_retention=1.,extra_resistance_ohm=0.)),
                ("ambient_temperature",dict(dt_s=1.,current_a=.5,ambient_c=30.,capacity_retention=1.,extra_resistance_ohm=0.)),
                ("step_duration",dict(dt_s=11.,current_a=.5,ambient_c=25.,capacity_retention=1.,extra_resistance_ohm=0.)),
                ("unidentified_retention",dict(dt_s=1.,current_a=.5,ambient_c=25.,capacity_retention=.98,extra_resistance_ohm=0.))]
        for label,entry in probes:
            rom.restore_runtime(initial_rom)
            result["out_of_domain_atomic_rejections"].append(atomic_rejection_probe(rom,entry,label))
        by_name={case["name"]:case for case in result["cases"]}
        if all(name in by_name and by_name[name]["status"]=="completed" for name in ("memory_a","memory_b")):
            a,b=by_name["memory_a"],by_name["memory_b"]
            reference=a["teacher"][-1]["state"]["voltage_v"]-b["teacher"][-1]["state"]["voltage_v"]
            predicted=a["rom"][-1]["state"]["voltage_v"]-b["rom"][-1]["state"]["voltage_v"]
            result["memory_pair"]=dict(same_final_current_a=0.,same_signed_charge_Ah=0.,
                teacher_final_voltage_difference_v=reference,ROM_final_voltage_difference_v=predicted,
                memory_difference_error_v=abs(reference-predicted),passed=abs(reference-predicted)<=.002,
                scope="opposite pulse order followed by same zero current; not a static SOC/current lookup")
        result["all_heldout_cases_passed"]=(result["initial_state_comparison"]["passed"] and
            all(c["status"]=="completed" and c["comparison"]["passed"] for c in result["cases"]))
        result["all_out_of_domain_probes_passed"]=all(p["passed"] for p in result["out_of_domain_atomic_rejections"])
        result["status"]="completed"
    except BaseException as error:
        result["status"]="deadline" if isinstance(error,TimeoutError) else "failed"
        result["error"]=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    finally:
        result["total_child_wall_seconds"]=time.perf_counter()-started
        result["source_hashes_unchanged"]=sources()==spec["sources"]
        if not result["source_hashes_unchanged"]:result["status"]="source_changed"
        write_json(out/"result.json",result)
    return 0 if result["status"]=="completed" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child");p.add_argument("--output");p.add_argument("--order",type=int,default=16)
    p.add_argument("--case",choices=("all",*PROTOCOLS),default="all")
    p.add_argument("--initial-soc",type=float,default=.6)
    p.add_argument("--teacher-mesh",choices=("reference","fast"),default="reference")
    p.add_argument("--max-wall-seconds",type=float,default=180.)
    p.add_argument("--compile-solver",choices=("auto","true","false"),default="auto")
    p.add_argument("--compile-rom",choices=("false","true","auto"),default="false")
    p.add_argument("--reanchor-local-horizon",type=float,default=0.,
                   help="0 keeps local ROM; positive seconds force state-preserving reanchors, global horizon600s")
    args=p.parse_args()
    if args.child:return run_child(args.child)
    if not args.output:p.error("--output required")
    if not 20<=args.max_wall_seconds<=180 or not 2<=args.order<=64 or not .12<=args.initial_soc<=.9:
        p.error("wall20..180s,order2..64,initialSOCfraction0.12..0.9")
    if not math.isfinite(args.reanchor_local_horizon) or not 0<=args.reanchor_local_horizon<=120:
        p.error("reanchor local horizon must be0(off)..120seconds")
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    cases=list(PROTOCOLS) if args.case=="all" else [args.case]
    spec=dict(output=str(out),order=args.order,cases=cases,initial_soc=args.initial_soc,
        teacher_mesh=args.teacher_mesh,sources=sources(),
        compile_rom={"auto":"auto","true":True,"false":False}[args.compile_rom],
        reanchor_local_horizon=args.reanchor_local_horizon,
        compile_solver={"auto":"auto","true":True,"false":False}[args.compile_solver])
    write_json(out/"run_spec.json",spec)
    write_json(out/"predeclared_protocols.json",dict(cases={name:protocol(name) for name in cases},
        training_snapshots_used=False,forcing_currents_a=FORCING_CURRENTS,runtime=runtime_metadata(),
        teacher_mesh_profile=args.teacher_mesh,ROM_derived_from_identical_teacher_mesh=True,
        compile_solver_requested=args.compile_solver,compile_ROM_requested=args.compile_rom,
        reanchor_local_horizon_s=args.reanchor_local_horizon,
        global_horizon_s=600. if args.reanchor_local_horizon else 120.,
        reanchor_states_are_approximate=bool(args.reanchor_local_horizon),
        noncommitting_warmup=dict(dt_s=1.,current_a=.25,ambient_c=25.,basis_refitted=False),
        validation_scope="original_reference_DFNversuslocal_cell_ROM; no pack/cycle/vehicle validation",
        prior_cycle_duration_extrapolations_are_not_measured_full_cycle_timings=True))
    env=os.environ.copy();env.pop("M50T_EXPERIMENTAL_SPMe_BENCHMARK_BACKEND",None)
    env.update({k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
        "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS")});env["PYTHONUNBUFFERED"]="1"
    options=dict(start_new_session=True) if os.name=="posix" else dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    started=time.perf_counter();deadline=forced=False
    with (out/"console.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,str(SCRIPT),"--child",str(out/"run_spec.json")],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,**options)
        meter=ProcessMeter(process.pid)
        try:
            while process.poll() is None:
                meter.sample();elapsed=time.perf_counter()-started
                if elapsed>=args.max_wall_seconds-10:
                    deadline=True;stop_tree(process)
                    try:process.wait(timeout=max(.1,args.max_wall_seconds-elapsed))
                    except subprocess.TimeoutExpired:
                        forced=True;stop_tree(process,force=True);process.wait(timeout=5.)
                    break
                time.sleep(.1)
        except BaseException:
            stop_tree(process,force=True);process.wait(timeout=5.);raise
        meter.sample()
    wall=time.perf_counter()-started
    write_json(out/"host_measurement.json",dict(wall_seconds=wall,returncode=process.returncode,
        deadline_reached=deadline,process_tree_force_killed=forced,max_wall_seconds=args.max_wall_seconds,**meter.result(wall)))
    path=out/"result.json"
    result=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(status="deadline" if deadline else "failed_before_result")
    assessment=dict(status=result["status"],all_heldout_cases_passed=result.get("all_heldout_cases_passed",False),
        all_out_of_domain_probes_passed=result.get("all_out_of_domain_probes_passed",False),
        memory_pair=result.get("memory_pair"),source_hashes_unchanged=sources()==spec["sources"],
        initial_state_comparison=result.get("initial_state_comparison"),
        noncommitting_warmup=result.get("noncommitting_warmup"),
        ROM_actual_online_execution_policy=result.get("ROM_actual_online_execution_policy"),
        production_approval=False,full_cycle_measured=False,real_vehicle_validated=False,
        cases=[dict(name=c["name"],status=c["status"],comparison=c["comparison"],rejection=c.get("rejection"),
                    reanchor_count=c.get("reanchor_count"),reanchor_receipts=c.get("reanchor_receipts"))
               for c in result.get("cases",[])],error=result.get("error"))
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if result["status"]=="completed" else 1


if __name__=="__main__":raise SystemExit(main())
