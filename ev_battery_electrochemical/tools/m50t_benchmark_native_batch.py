"""SHORT experimental distinct-state IDAKLU batching; no production patch.

Each row retains its own full accepted y/yp, inputs, counters, adaptive output
and heat quadrature. The private adapter mirrors BaseSolver.step in the pinned
PyBaMM26.10.1.1 runtime; it is not a supported drop-in public API.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from m50t_benchmark_parallel import numeric_comparison, ProcessMeter, stop_tree, write_json

PROTOCOL="M50T_distinct_state_native_batch_8rows_v1"


def source_manifest():
    paths=list((ROOT/"echem").glob("*.py"))
    paths+=list((ROOT/"calibration").glob("m50t_*.json"))
    paths+=[p for p in (ROOT/"datasets/m50t_parallel/source").glob("*") if p.is_file()]
    paths+=[SCRIPT,ROOT/"tools/m50t_benchmark_parallel.py"]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def batch_previews(engines,dt,currents,boundaries,retentions,resistances):
    """Scratch solves only; never accept a partially successful row batch.

    This uses the SAME consistent-IC preparation as public step: accepted
    differential states seed each row, and its derivatives are recomputed for
    the NEW inputs. Saved derivatives are kept/checked independently; ordinary
    public step does not feed the old interval's yp as the new IC derivative.
    """
    import numpy as np
    import pybamm
    from echem.engine import (StepRejectedError,CURRENT_INPUT,AMBIENT_INPUT,
                              AREA_INPUT,CONTACT_INPUT)
    from echem.shared_engine import SharedDFNCellEngine
    if pybamm.__version__!="26.10.1.1":
        raise RuntimeError("Experimental private adapter is pinned to PyBaMM26.10.1.1")
    if not engines or not all(isinstance(e,SharedDFNCellEngine) for e in engines):
        raise ValueError("Batch requires separate shared-graph DFN engines")
    template=engines[0].template
    if any(e.template is not template for e in engines):
        raise ValueError("Batch rows must share one identical processed graph")
    if len({id(e) for e in engines})!=len(engines):
        raise ValueError("Each batch row must own a different engine")
    vectors=[list(v) for v in (currents,boundaries,retentions,resistances)]
    if any(len(v)!=len(engines) for v in vectors):
        raise ValueError("Incomplete batch inputs")
    dt=float(dt)
    if not math.isfinite(dt) or dt<=0:raise ValueError("Positive finite interval required")
    for i in range(len(engines)):
        values=[float(v[i]) for v in vectors]
        if not all(math.isfinite(v) for v in values) or values[1]<=-273.15 or not .1<=values[2]<=1.05 or values[3]<0:
            raise ValueError("Invalid physical batch inputs")
    model=template.prototype.simulation.built_model
    solver=template.prototype.simulation.solver
    if not solver._options["calc_ic"] or model.calculate_sensitivities:
        raise ValueError("Prototype requires original internal IC and no sensitivities")
    saved=[e.runtime_snapshot() for e in engines]
    starts=[float(s[0].t[-1]) for s in saved]
    if any(t!=starts[0] for t in starts):raise ValueError("Batch rows need identical time windows")
    starts_yp=[np.asarray(s[0].all_yps[-1],float)[:,-1].copy() for s in saved]
    start=starts[0];end=start+dt
    shifted=start if start==0 else float(np.nextafter(start,np.inf))
    t_eval=np.array([shifted,end]);t_interp=solver.process_t_interp(None,t_eval=np.array([0.,dt]))+start
    inputs=[]
    for e,current,boundary,q,r in zip(engines,*vectors):
        d=dict(sorted({CURRENT_INPUT:float(current),AMBIENT_INPUT:float(boundary)+273.15,
              AREA_INPUT:e.base_interfaces*float(q),CONTACT_INPUT:e.base_contact_ohm+float(r)}.items()))
        inputs.append(solver._set_up_model_inputs(model,d))
    # Seeding in this benchmark has already exercised public step, setting up
    # the same solver/model. Never silently use a differently built graph.
    if model not in solver._model_set_up:
        raise RuntimeError("Prime the graph using public step before experimental batching")
    scratch_names=("y0_list","y0full","ydot0full")
    scratch={name:getattr(model,name,None) for name in scratch_names}
    started=time.perf_counter()
    try:
        with template.lock:
            model.y0_list=[s[0].last_state.all_ys[0] for s in saved]
            solver._set_consistent_initialization(model,shifted,inputs)
            initial_y=np.vstack(model.y0full).copy()
            initial_yp=np.vstack(model.ydot0full).copy()
            if initial_y.shape[0]!=len(engines) or initial_yp.shape!=initial_y.shape:
                raise RuntimeError("Native batch omitted distinct per-row DAE states")
            # calc_ic=True delegates initial event checks to the SAME native
            # solver path, including post-IC t0 roots in _post_process_solution.
            for y0,d in zip(model.y0full,inputs):
                solver._check_event_violation_on_initialisation(t_eval,model,y0,d)
            solutions=solver._integrate(model,t_eval,inputs,t_interp)
            if len(solutions)!=len(engines):raise RuntimeError("Native batch row count changed")
            candidates=[]
            for e,solution,d,old,boundary,current in zip(engines,solutions,inputs,saved,vectors[1],vectors[0]):
                solver.check_extrapolation(solution,model.events)
                solution,_=solver.get_termination_reason(solution,model.events)
                e._assert_solution(solution)
                if solution.termination!="final time" or abs(float(solution.t[-1])-end)>max(1e-9,abs(end)*1e-12):
                    raise StepRejectedError("Native batch row hit a termination event before its requested endpoint")
                counters=dict(old[2]);ah=float(current)*dt/3600.
                counters["accepted_steps"]+=1;counters["net_discharge_ah"]+=ah
                counters["discharge_ah"]+=max(ah,0.);counters["charge_ah"]+=max(-ah,0.);counters["throughput_ah"]+=abs(ah)
                mean=e._mean_temperature_c(solution,dt)
                candidate=dict(owner=e,start=old[0],solution=solution.last_state,inputs=d,counters=counters,
                    mean_temperature_c=mean,mean_heat_to_boundary_w=e.thermal_boundary_conductance_w_k*(mean-float(boundary)))
                # The same observable validation happens before returning ANY
                # candidate. Accepted states/counters remain untouched here.
                e.preview_state(candidate)
                candidates.append(candidate)
            return candidates,dict(wall_s=time.perf_counter()-started,rows=len(engines),
                distinct_start_y=len({np.asarray(s[0].all_ys[-1],float)[:,-1].tobytes() for s in saved}),
                distinct_saved_yp=len({v.tobytes() for v in starts_yp}),
                distinct_native_y0=len({v.tobytes() for v in initial_y}),
                distinct_native_yp0=len({v.tobytes() for v in initial_yp}),
                native_y0_shape=list(initial_y.shape),native_yp0_shape=list(initial_yp.shape),
                derivative_policy="same_public_step_recompute_for_new_inputs_not_reuse_old_yp")
    except (pybamm.SolverError,ValueError) as error:
        raise StepRejectedError("Native batch interval rejected: "+str(error)) from error
    finally:
        for e,old in zip(engines,saved):e.restore_runtime(old)
        for name,value in scratch.items():setattr(model,name,value)


def capture(engines):
    return [e.checkpoint() for e in engines]


def child(backend,out):
    started=time.perf_counter();result=dict(status="starting",backend=backend,steps=[])
    try:
        import numpy as np
        from echem.m50t_calibrated import build_calibrated_candidate
        from echem.m50t_candidate import MESH,OPTIONS
        from echem.m50t_population import measured_population,group_population,representatives
        from echem.shared_engine import SharedDFNTemplate
        from echem.m50t_execution import resolve_compile_policy,activate_compile_policy,verify_template_backend
        from echem.engine import StepRejectedError
        cohort_path=ROOT/"datasets/m50t_parallel/source/cohort.json"
        cohort=json.loads(cohort_path.read_text());p=cohort["source"]
        assert hashlib.sha256((cohort_path.parent/p["provenance_file"]).read_bytes()).hexdigest()==p["provenance_sha256"]
        population=measured_population(cohort,32,2026,25.,0.);members=group_population(population,8);reps=representatives(population,members)
        parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
        policy=resolve_compile_policy("auto");activate_compile_policy(policy)
        before=time.perf_counter()
        template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=MESH,
            empirical_aging=True,initial_soc=.6,initial_temperature_c=25.,initial_capacity_retention=1.,
            solver_settings={"options":{"num_threads":1,"compile":policy["compile_solver"]}})
        result["backend_receipt"]=verify_template_backend(template,policy)
        engines=[template.create_cell(capacity_scale=r["capacity_scale"]) for r in reps]
        result["build_s"]=time.perf_counter()-before
        resistances=[r["extra_resistance_ohm"] for r in reps];boundary=[25.]*8;retention=[1.]*8
        # Produce eight genuinely different full y/yp histories first. This is
        # independent-cell backend work, NOT a parallel-group circuit trajectory.
        seed_currents=[.75+.11*i for i in range(8)]
        for e,i,r in zip(engines,seed_currents,resistances):e.step(1.,i,25.,capacity_retention=1.,extra_resistance_ohm=r)
        result["seed_cells"]=capture(engines)
        result["seed_distinct_y"]=len({np.asarray(e._accepted_solution.all_ys[-1],float)[:,-1].tobytes() for e in engines})
        result["seed_distinct_yp"]=len({np.asarray(e._accepted_solution.all_yps[-1],float)[:,-1].tobytes() for e in engines})
        assert result["seed_distinct_y"]==result["seed_distinct_yp"]==8
        result["status"]="running";write_json(out/"result.json",result)
        protocols=[("load",[1.1+.07*i for i in range(8)]),
                   ("charge",[-.4-.03*i for i in range(8)]),
                   ("near_zero",[(-1 if i%2 else 1)*(i+1)*1e-4 for i in range(8)])]
        for name,currents in protocols:
            accepted=capture(engines);before=time.perf_counter()
            if backend=="batch":
                candidates,diagnostics=batch_previews(engines,1.,currents,boundary,retention,resistances)
            else:
                candidates=[e.preview_step(1.,i,25.,capacity_retention=1.,extra_resistance_ohm=r)
                            for e,i,r in zip(engines,currents,resistances)];diagnostics={}
            elapsed=time.perf_counter()-before
            assert capture(engines)==accepted,"Scratch previews changed accepted state"
            heat=[c["mean_heat_to_boundary_w"] for c in candidates]
            # Commit all rows only after every preview completed.
            for e,c in zip(engines,candidates):e.commit_preview(c)
            result["steps"].append(dict(name=name,currents_a=currents,dt_s=1.,wall_s=elapsed,
                batch_diagnostics=diagnostics,heat_w=heat,cells=capture(engines)))
            write_json(out/"result.json",result)
        # One high charging row should trip the same immediate voltage guard.
        # Valid rows are also previews; no row may advance after rejection.
        saved=capture(engines);event_currents=[.2]*7+[-100.]
        event_rejected=False;event_message=None
        try:
            if backend=="batch":batch_previews(engines,1.,event_currents,boundary,retention,resistances)
            else:
                [e.preview_step(1.,i,25.,capacity_retention=1.,extra_resistance_ohm=r)
                 for e,i,r in zip(engines,event_currents,resistances)]
        except StepRejectedError as error:event_rejected=True;event_message=str(error)
        assert capture(engines)==saved,"Rejected event batch changed accepted state"
        result.update(status="completed",integration_s=sum(v["wall_s"] for v in result["steps"]),
            event_case_rejected=event_rejected,event_message=event_message,event_accepted_state_unchanged=True,
            final_cells=saved)
    except BaseException as error:result.update(status="failed",error=repr(error),traceback=traceback.format_exc())
    result["total_child_s"]=time.perf_counter()-started;write_json(out/"result.json",result)
    return 0 if result["status"]=="completed" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True)
    p.add_argument("--max-wall-seconds",type=float,default=180.);p.add_argument("--child",choices=("sequential","batch"))
    args=p.parse_args();out=Path(args.output).resolve()
    if args.child:return child(args.child,out)
    if not 1<=args.max_wall_seconds<=180:p.error("Each variant must have1..180s budget")
    out.mkdir(parents=True,exist_ok=False);frozen=source_manifest()
    write_json(out/"protocol.json",dict(protocol=PROTOCOL,sources=frozen,
        versions={n:importlib.metadata.version(n) for n in ("pybamm","pybammsolvers","casadi","numpy")},
        scope="Experimental 8 independent DFNs sharing exact graph; each retains different y/yp. Not fullpack/circuit/cycle/lifetime validation.",
        private_API=["BaseSolver._set_up_model_inputs","IDAKLUSolver._set_consistent_initialization","IDAKLUSolver._integrate"],
        input_policy="samepublicstep derivative consistentinitialization fornewinputs; not averaged/reusedoldyp",
        event_case="one −100A charging row; expect endpoint voltage event rejection and all accepted states unchanged",
        time_budget_per_variant=args.max_wall_seconds))
    runs=[]
    for backend in ("sequential","batch"):
        assert source_manifest()==frozen
        directory=out/backend;directory.mkdir();env=os.environ.copy()
        env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONUNBUFFERED="1")
        options={"start_new_session":True} if os.name=="posix" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
        began=time.perf_counter()
        with (directory/"console.log").open("w",encoding="utf-8") as log:
            proc=subprocess.Popen([sys.executable,str(SCRIPT),"--child",backend,"--output",str(directory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,**options)
            meter=ProcessMeter(proc.pid);timeout=False
            try:
                while proc.poll() is None:
                    meter.sample()
                    if time.perf_counter()-began>args.max_wall_seconds:
                        timeout=True;stop_tree(proc,force=True);proc.wait(timeout=10);break
                    time.sleep(.1)
            except BaseException:stop_tree(proc,force=True);proc.wait(timeout=10);raise
            meter.sample()
        wall=time.perf_counter()-began;measure=dict(variant=backend,wall_s=wall,returncode=proc.returncode,timed_out=timeout,**meter.result(wall))
        write_json(directory/"host_measurement.json",measure)
        rp=directory/"result.json";value=json.loads(rp.read_text()) if rp.exists() else dict(status="failed_before_result")
        runs.append(dict(measurement=measure,result=value));print(json.dumps(dict(variant=backend,status=value["status"],wall_s=wall)),flush=True)
        if timeout or value["status"]!="completed":break
    assessment=dict(status="incomplete_or_failed",sources_unchanged=source_manifest()==frozen,measurements=[r["measurement"] for r in runs])
    if len(runs)==2 and all(r["result"]["status"]=="completed" for r in runs):
        a,b=[r["result"] for r in runs]
        def physical(v):return dict(seed_cells=v["seed_cells"],steps=[{k:s[k] for k in ("name","currents_a","dt_s","heat_w","cells")} for s in v["steps"]],final_cells=v["final_cells"],event_case_rejected=v["event_case_rejected"],event_accepted_state_unchanged=v["event_accepted_state_unchanged"])
        comparison=numeric_comparison(physical(a),physical(b));events=a["event_case_rejected"] and b["event_case_rejected"]
        assessment.update(comparison=comparison,event_rejection_matches=events,sequential_integration_s=a["integration_s"],batch_integration_s=b["integration_s"],integration_speedup=a["integration_s"]/b["integration_s"],distinct_native_rows=[s["batch_diagnostics"] for s in b["steps"]],
            status="passed" if comparison["passed"] and events and assessment["sources_unchanged"] else "failed")
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if assessment["status"]=="passed" else 1


if __name__=="__main__":raise SystemExit(main())
