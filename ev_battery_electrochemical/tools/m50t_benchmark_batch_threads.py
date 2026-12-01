"""SHORT single-process native batch1/2/4/8-thread comparison, no production edit.

Eight rows own distinct y/yp. Only num_threads/num_solvers and their derived
fingerprint seals are excluded; parameters, mesh, tolerances, state and heat
remain compared. This is evidence for inner batch scaling, not a fullpack
4processesx2threads versus8processesx1thread measurement.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import statistics
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from m50t_benchmark_native_batch import batch_previews
from m50t_benchmark_parallel import numeric_comparison,ProcessMeter,stop_tree,write_json

EXCLUDED=["fingerprint.solver_settings.options.num_threads",
          "fingerprint.solver_settings.options.num_solvers",
          "fingerprint.shared_graph_sha256 (derived from execution options)",
          "fingerprint_sha256 and payload_sha256 (derived seals)"]


def sources():
    paths=list((ROOT/"echem").glob("*.py"))+list((ROOT/"calibration").glob("m50t_*.json"))
    paths += [p for p in (ROOT/"datasets/m50t_parallel/source").glob("*") if p.is_file()]
    paths += [SCRIPT,ROOT/"tools/m50t_benchmark_native_batch.py",ROOT/"tools/m50t_benchmark_parallel.py"]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def normalized_cells(engines):
    values=[]
    for engine in engines:
        cell=copy.deepcopy(engine.checkpoint())
        cell.pop("payload_sha256",None);cell.pop("fingerprint_sha256",None)
        cell["fingerprint"].pop("shared_graph_sha256",None)
        options=cell["fingerprint"]["solver_settings"]["options"]
        options.pop("num_threads",None);options.pop("num_solvers",None)
        values.append(cell)
    return values


def child(count,out,repeats):
    began=time.perf_counter();result=dict(status="starting",threads=count,repeats_per_case=repeats,steps=[])
    try:
        import numpy as np
        from echem.m50t_calibrated import build_calibrated_candidate
        from echem.m50t_candidate import MESH,OPTIONS
        from echem.m50t_population import measured_population,group_population,representatives
        from echem.m50t_execution import resolve_compile_policy,activate_compile_policy,verify_template_backend
        from echem.shared_engine import SharedDFNTemplate
        from echem.engine import StepRejectedError
        try:
            from threadpoolctl import threadpool_limits,threadpool_info
            limiter=threadpool_limits(limits=1,user_api="blas")
            result["native_threadpools"]=threadpool_info()
        except ImportError:limiter=None
        policy=resolve_compile_policy(True);activate_compile_policy(policy)
        cohort_path=ROOT/"datasets/m50t_parallel/source/cohort.json"
        cohort=json.loads(cohort_path.read_text());provenance=cohort["source"]
        assert hashlib.sha256((cohort_path.parent/provenance["provenance_file"]).read_bytes()).hexdigest()==provenance["provenance_sha256"]
        population=measured_population(cohort,32,2026,25.,0.)
        members=group_population(population,8);reps=representatives(population,members)
        parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
        before=time.perf_counter()
        template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=MESH,
            empirical_aging=True,initial_soc=.6,initial_temperature_c=25.,initial_capacity_retention=1.,
            solver_settings={"options":{"num_threads":count,"num_solvers":count,"compile":True}})
        result["native_backend"]=verify_template_backend(template,policy)
        result["solver_options"]=template.prototype.simulation.solver.options
        assert result["solver_options"]["num_threads"]==result["solver_options"]["num_solvers"]==count
        engines=[template.create_cell(capacity_scale=r["capacity_scale"]) for r in reps]
        result["build_s"]=time.perf_counter()-before
        result["original_fingerprints"]=[copy.deepcopy(e._fingerprint) for e in engines]
        resistance=[r["extra_resistance_ohm"] for r in reps]
        boundary=[25.]*8;retention=[1.]*8
        for j,(engine,r) in enumerate(zip(engines,resistance)):
            engine.step(1.,.75+.11*j,25.,capacity_retention=1.,extra_resistance_ohm=r)
        result["seed_cells"]=normalized_cells(engines)
        result["seed_distinct_y"]=len({np.asarray(e._accepted_solution.all_ys[-1],float)[:,-1].tobytes() for e in engines})
        result["seed_distinct_yp"]=len({np.asarray(e._accepted_solution.all_yps[-1],float)[:,-1].tobytes() for e in engines})
        assert result["seed_distinct_y"]==result["seed_distinct_yp"]==8
        result["status"]="running";write_json(out/"result.json",result)
        protocols=[("load",[1.1+.07*j for j in range(8)]),
                   ("charge",[-.4-.03*j for j in range(8)]),
                   ("near_zero",[(-1 if j%2 else 1)*(j+1)*1e-4 for j in range(8)])]
        for name,currents in protocols:
            accepted=[e.checkpoint() for e in engines]
            samples=[];cpu_samples=[];reference=None
            def candidate_physics(values):
                return [(np.asarray(c["solution"].all_ys[-1],float)[:,-1].tobytes(),
                         np.asarray(c["solution"].all_yps[-1],float)[:,-1].tobytes(),
                         tuple(sorted(c["inputs"].items())),tuple(sorted(c["counters"].items())),
                         c["mean_temperature_c"],c["mean_heat_to_boundary_w"]) for c in values]
            for repeat in range(repeats):
                before=time.perf_counter();cpu=time.process_time()
                candidates,diagnostics=batch_previews(engines,1.,currents,boundary,retention,resistance)
                cpu_s=time.process_time()-cpu;wall=time.perf_counter()-before
                samples.append(wall);cpu_samples.append(cpu_s)
                physical=candidate_physics(candidates)
                if reference is None:reference=physical
                else:assert physical==reference,"Repeated scratch candidates differ from identical accepted states"
            assert [e.checkpoint() for e in engines]==accepted,"Batch previews modified accepted states"
            heat=[c["mean_heat_to_boundary_w"] for c in candidates]
            for engine,candidate in zip(engines,candidates):engine.commit_preview(candidate)
            result["steps"].append(dict(name=name,currents_a=currents,dt_s=1.,wall_s=sum(samples),
                process_cpu_s=sum(cpu_samples),average_process_cores=sum(cpu_samples)/sum(samples),
                repeated_scratch_calls=repeats,physical_accepted_advances=1,scratch_candidates_identical=True,
                sample_wall_s=samples,sample_process_cpu_s=cpu_samples,median_wall_s=statistics.median(samples),
                batch_diagnostics=diagnostics,heat_w=heat,cells=normalized_cells(engines)))
            write_json(out/"result.json",result)
        saved=[e.checkpoint() for e in engines];event=False;message=None
        try:batch_previews(engines,1.,[.2]*7+[-100.],boundary,retention,resistance)
        except StepRejectedError as error:event=True;message=str(error)
        assert [e.checkpoint() for e in engines]==saved,"Rejected event batch advanced a row"
        result.update(status="completed",integration_s=sum(s["wall_s"] for s in result["steps"]),
            median_protocol_s=sum(s["median_wall_s"] for s in result["steps"]),
            integration_process_cpu_s=sum(s["process_cpu_s"] for s in result["steps"]),
            event_case_rejected=event,event_message=message,event_accepted_state_unchanged=True,
            final_cells=normalized_cells(engines))
        if limiter is not None:result["final_threadpools"]=threadpool_info()
    except BaseException as error:result.update(status="failed",error=repr(error),traceback=traceback.format_exc())
    result["total_child_s"]=time.perf_counter()-began;write_json(out/"result.json",result)
    return 0 if result["status"]=="completed" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True)
    p.add_argument("--max-wall-seconds",type=float,default=180.)
    p.add_argument("--threads",nargs="+",type=int,default=[1,2,4,8])
    p.add_argument("--repeats",type=int,default=20,help="Scratch trials per1s case; commit only once after all repeats")
    p.add_argument("--child",type=int)
    args=p.parse_args();out=Path(args.output).resolve()
    if not 1<=args.repeats<=50:p.error("Use1..50 scratch repeats percase")
    if args.child is not None:return child(args.child,out,args.repeats)
    if len(args.threads)<2 or args.threads[0]!=1 or len(set(args.threads))!=len(args.threads) or any(v not in (1,2,4,8) for v in args.threads):
        p.error("Use distinct counts1/2/4/8 beginning with1")
    if not 1<=args.max_wall_seconds<=180:p.error("Each variant must have1..180s budget")
    out.mkdir(parents=True,exist_ok=False);frozen=sources()
    write_json(out/"protocol.json",dict(sources=frozen,threads=args.threads,physical="same8distinctDFNs,1S32P measured representatives",
        versions={n:importlib.metadata.version(n) for n in ("pybamm","pybammsolvers","casadi","numpy")},
        exclusions=EXCLUDED,OMP_NUM_THREADS="equals_variant",BLAS_threads=1,
        scratch_repeats_per_case=args.repeats,accepted_protocol_seconds=3,
        repeat_policy="Eachcase reruns SAMEacceptedstate; verifiesexactcandidatey/yp/inputs/counters/heat, thencommitslastcandidate ONCE",
        native_thread_API="IDAKLUSolver options.num_threads=num_solvers=N; _integrate forwards8different y0/yp0rows to solver_group.solve",
        saturation_caveat="8rows and3seconds only; CPU/wall observations do not establish fullpack saturation or hybrid-process performance",
        execution="one childprocess variant at a time; never nested8processesx8threads"))
    runs=[]
    for count in args.threads:
        assert sources()==frozen,"Sources changed before next thread variant"
        directory=out/f"threads_{count}";directory.mkdir()
        env=os.environ.copy();env.update(OMP_NUM_THREADS=str(count),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
            BLIS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",PYTHONUNBUFFERED="1")
        popen={"start_new_session":True} if os.name=="posix" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
        began=time.perf_counter()
        with (directory/"console.log").open("w",encoding="utf-8") as log:
            proc=subprocess.Popen([sys.executable,str(SCRIPT),"--child",str(count),"--output",str(directory),"--repeats",str(args.repeats)],cwd=ROOT,
                env=env,stdout=log,stderr=subprocess.STDOUT,**popen)
            meter=ProcessMeter(proc.pid);timed_out=False
            try:
                while proc.poll() is None:
                    meter.sample()
                    if time.perf_counter()-began>=args.max_wall_seconds:
                        timed_out=True;stop_tree(proc,force=True);proc.wait(timeout=10);break
                    time.sleep(.1)
            except BaseException:stop_tree(proc,force=True);proc.wait(timeout=10);raise
            meter.sample()
        wall=time.perf_counter()-began
        measurement=dict(variant_threads=count,wall_s=wall,returncode=proc.returncode,timed_out=timed_out,**meter.result(wall))
        write_json(directory/"host_measurement.json",measurement)
        rp=directory/"result.json";value=json.loads(rp.read_text()) if rp.exists() else dict(status="failed_before_result")
        runs.append(dict(measurement=measurement,result=value))
        print(json.dumps(dict(threads=count,status=value["status"],wall_s=wall)),flush=True)
        if timed_out or value["status"]!="completed":break
    assessment=dict(status="incomplete_or_failed",sources_unchanged=sources()==frozen,measurements=[r["measurement"] for r in runs],comparisons=[])
    if len(runs)==len(args.threads) and all(r["result"]["status"]=="completed" for r in runs):
        baseline=runs[0]["result"]
        def physical(v):return dict(seed_cells=v["seed_cells"],steps=[{k:s[k] for k in ("name","currents_a","dt_s","heat_w","cells")} for s in v["steps"]],
            final_cells=v["final_cells"],event_case_rejected=v["event_case_rejected"],event_accepted_state_unchanged=v["event_accepted_state_unchanged"])
        for run in runs[1:]:
            r=run["result"];comparison=numeric_comparison(physical(baseline),physical(r))
            assessment["comparisons"].append(dict(threads=r["threads"],comparison=comparison,
                integration_s=r["integration_s"],baseline_integration_s=baseline["integration_s"],
                integration_speedup=baseline["integration_s"]/r["integration_s"],
                median_protocol_s=r["median_protocol_s"],baseline_median_protocol_s=baseline["median_protocol_s"],
                median_protocol_speedup=baseline["median_protocol_s"]/r["median_protocol_s"],
                process_cpu_s=r["integration_process_cpu_s"],average_process_cores=r["integration_process_cpu_s"]/r["integration_s"]))
        assessment["status"]="passed" if assessment["sources_unchanged"] and all(c["comparison"]["passed"] for c in assessment["comparisons"]) and all(r["result"]["event_case_rejected"] for r in runs) else "failed"
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if assessment["status"]=="passed" else 1


if __name__=="__main__":raise SystemExit(main())
