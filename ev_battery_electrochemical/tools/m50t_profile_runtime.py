"""Bounded, instrumented216-DFN transition/parking profile; no user histories.

Run the unchanged production guarded/fast adapter at1s40A,1s-20A, then five
1s0.12A intervals. The first tiny-current transition and four subsequent holds
are labelled separately. cProfile timings include instrumentation overhead and
are not an uninstrumented speed benchmark. This tool patches only its own
processes and never edits the production solver or its physical parameters.
"""
from __future__ import annotations

import argparse
import copy
import cProfile
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pstats
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT.parent/"ev_battery_simulator"
SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(APP)]
from m50t_benchmark_parallel import ProcessMeter,stop_tree,write_json

PROFILE_ENV="M50T_RUNTIME_PROFILE_TOOL"
FIELDS=("vehicle_id","cycle_id","timestamp_s","voltage_v","current_a","temperature_c")
COMMANDS=(40.,-20.,.12,.12,.12,.12,.12)
_ORIGINAL_EXECUTE=None
_ORIGINAL_RUN_BATCHES=None
_CAPTURED=[]


def _function_file(filename):
    if filename=="~":return "native"
    p=Path(filename)
    for base,label in ((ROOT,"battery"),(APP,"vehicle")):
        try:return label+"/"+p.resolve().relative_to(base).as_posix()
        except (ValueError,OSError):pass
    parts=p.as_posix().split("site-packages/")
    return "site-packages/"+parts[-1] if len(parts)>1 else p.name


def profile_rows(profile,limit=18):
    """Compact cProfile functions, with nested cumulative times kept distinct."""
    result=[]
    for (filename,line,function),(primitive,total,self_s,cumulative_s,_) in pstats.Stats(profile).stats.items():
        result.append(dict(file=_function_file(filename),line=line,function=function,
            primitive_calls=primitive,total_calls=total,self_seconds=self_s,cumulative_seconds=cumulative_s))
    return sorted(result,key=lambda row:row["cumulative_seconds"],reverse=True)[:limit]


def merge_profiles(profiles,limit=20):
    merged={}
    for rows in profiles:
        for row in rows:
            key=(row["file"],row["line"],row["function"])
            target=merged.setdefault(key,dict(file=key[0],line=key[1],function=key[2],
                primitive_calls=0,total_calls=0,self_seconds=0.,cumulative_seconds=0.))
            for field in ("primitive_calls","total_calls","self_seconds","cumulative_seconds"):
                target[field]+=row[field]
    return sorted(merged.values(),key=lambda row:row["cumulative_seconds"],reverse=True)[:limit]


def _profiled_execute_zone_chunk(request_id,jobs):
    """Spawn-importable wrapper; preserve the original transaction and reply."""
    if _ORIGINAL_EXECUTE is None:raise RuntimeError("Experimental profiling hook was not installed")
    profile=cProfile.Profile();wall=time.perf_counter();cpu=time.process_time()
    try:
        profile.enable()
        reply=_ORIGINAL_EXECUTE(request_id,jobs)
    finally:
        profile.disable()
    elapsed=time.perf_counter()-wall;cpu_elapsed=time.process_time()-cpu
    return dict(reply,experimental_profile=dict(process_cpu_seconds=cpu_elapsed,
        wrapper_wall_seconds=elapsed,zone_ids=[job["zone_id"] for job in jobs],
        hotspots=profile_rows(profile)))


def _profiled_run_batches(self,batches,request_id):
    replies=_ORIGINAL_RUN_BATCHES(self,batches,request_id)
    workers=[]
    for reply in replies:
        profile=reply.get("experimental_profile")
        if not isinstance(profile,dict):raise RuntimeError("A spawned worker omitted its profiling hook")
        workers.append(dict(pid=reply["pid"],compute_wall_seconds=reply["compute_seconds"],**profile))
    _CAPTURED.append(dict(request_id=request_id,workers=workers))
    return replies


def install_hooks():
    """Called in child AND every spawned interpreter, before worker unpickling."""
    global _ORIGINAL_EXECUTE,_ORIGINAL_RUN_BATCHES
    if os.environ.get(PROFILE_ENV)!="1":raise RuntimeError("Explicit experimental environment is required")
    if _ORIGINAL_EXECUTE is not None:return
    import echem.m50t_parallel_worker as worker
    _ORIGINAL_EXECUTE=worker.execute_zone_chunk
    _ORIGINAL_RUN_BATCHES=worker.M50TProcessPool.run_batches
    worker.execute_zone_chunk=_profiled_execute_zone_chunk
    worker.M50TProcessPool.run_batches=_profiled_run_batches


def sources(config_path):
    files={SCRIPT,Path(config_path).resolve(),ROOT/"tools/m50t_benchmark_parallel.py"}
    files.update((ROOT/"echem").glob("*.py"))
    files.update((ROOT/"calibration").glob("m50t_*.json"))
    files.update((APP/"evsim").glob("*.py"))
    files.update((APP/"calibration").glob("m50t_*.json"))
    files.update(p for p in (ROOT/"datasets/m50t_parallel/source").glob("*") if p.is_file())
    files.update((ROOT/"datasets/m50t_cycling").glob("*.json"))
    files.update((ROOT/"datasets/m50t_calendar").glob("*.json"))
    return {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def plan(config_path):
    from evsim.config import read_config
    config=read_config(config_path)
    b=config["battery"]
    if (b.get("dfn_series_grouping"),b.get("dfn_mesh_profile"),b.get("dfn_parallel_workers"),
            b["series_groups"],b["parallel_cells"],b["modules"],b["dfn_parallel_representatives"])!=(
            "guarded_module3","fast",8,108,32,9,8):
        raise ValueError("Use the unchanged production216-DFN guarded/fast/8-worker preset")
    return dict(protocol="M50T_runtime_profile_40_minus20_then5tiny_v1",config=config,
        config_path=str(Path(config_path).resolve()),sources=sources(config_path),
        commands=[dict(step=i+1,dt_s=1.,current_a=current,
            mode="drive" if i<2 else "rest",
            classification=("discharge_pulse" if i==0 else "regen_pulse" if i==1 else
                            "first_nearzero_transition" if i==2 else "subsequent_nearzero_hold"))
                  for i,current in enumerate(COMMANDS)],
        ambient_c=25.,histories_used=False,cycles_started=False,physical_parameter_changes=False,
        power_scope="0.12A is current-driven, approximately50W at400V; not a fixed50W power request",
        timing_scope="InstrumentedcProfile; construction/startup, accepted step and checkpointI/O reported separately")


def state_row(pack):
    state=pack.state
    return dict(timestamp_s=float(state["time_s"]),voltage_v=float(state["pack_voltage_v"]),
        current_a=float(state["pack_current_a"]),soc_reference_pct=float(state["soc_reference_pct"]),
        temperature_c=float(state["modules"][0]["temperature_c"]),
        minimum_cell_temperature_c=float(state["physical_cell_temperature_min_c"]),
        maximum_cell_temperature_c=float(state["physical_cell_temperature_max_c"]),
        charge_ah=float(state["cumulative_charge_ah"]),discharge_ah=float(state["cumulative_discharge_ah"]))


def per_cell(pack):
    return [dict(independent_engine_id=c["independent_engine_id"],
        voltage_v=c["voltage_v"],current_a=c["current_a"],temperature_c=c["temperature_c"],soc_pct=c["soc_pct"],
        represented_physical_cells=c["represented_physical_cells"]) for c in pack.inner.state["cells"]]


def step_profile(pack,command):
    _CAPTURED.clear();profile=cProfile.Profile();started=time.perf_counter();cpu=time.process_time()
    try:
        profile.enable()
        pack.step(command["dt_s"],command["current_a"],25.,mode=command["mode"])
    finally:
        profile.disable()
    wall=time.perf_counter()-started;parent_cpu=time.process_time()-cpu
    core=pack.inner.last_step_diagnostics
    requests=copy.deepcopy(_CAPTURED)
    if not requests:raise RuntimeError("No worker profile requests were captured")
    workers=[worker for request in requests for worker in request["workers"]]
    timing=copy.deepcopy(pack.inner._last_parallel_timing)
    row=dict(command,wall_seconds=wall,parent_cpu_seconds=parent_cpu,
        workers_sum_cpu_seconds=sum(worker["process_cpu_seconds"] for worker in workers),
        workers_max_wall_seconds=max(worker["wrapper_wall_seconds"] for worker in workers),
        workers_sum_wall_seconds=sum(worker["wrapper_wall_seconds"] for worker in workers),
        parallel_dispatch_wall_seconds=timing["dispatch_wall_seconds"],
        core_reported_max_worker_seconds=max(timing["worker_compute_seconds"]),
        worker_requests=[dict(request_id=request["request_id"],workers=[
            {key:value for key,value in worker.items() if key!="hotspots"} for worker in request["workers"]]) for request in requests],
        parent_hotspots=profile_rows(profile,20),
        worker_hotspots=merge_profiles([worker["hotspots"] for worker in workers]),
        state=state_row(pack),thermal_balance=copy.deepcopy(pack.last_thermal_balance),
        zone_statistics=[dict(zone_id=i,**{key:zone.last_diagnostics.get(key) for key in
            ("iterations","preview_integrations","line_search_trials","slope_refreshes","native_batch_calls","native_batch_rows","solve_seconds")})
                         for i,zone in enumerate(pack.inner.zones)])
    row["sum_cpu_seconds"]=parent_cpu+row["workers_sum_cpu_seconds"]
    row["average_cpu_cores_during_step"]=row["sum_cpu_seconds"]/wall
    for key in ("iterations","preview_integrations","max_kcl_residual_a","max_common_voltage_residual_v"):
        row[key]=core.get(key)
    return row


def child(out):
    spec=json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    began=time.perf_counter();pack=None
    result=dict(status="starting",steps=[],checkpoint_write_wall_seconds=0.,
        profiling_overhead_included=True,no_uninstrumented_speedup_claim=True,
        first_transition_is_not_warm_hold=True)
    try:
        if sources(spec["config_path"])!=spec["sources"]:raise RuntimeError("Source/config changed before construction")
        from evsim.m50t_pack import M50TDFNPack
        construction=time.perf_counter();pack=M50TDFNPack(spec["config"],progress=lambda _:None)
        result["construction_wall_seconds"]=time.perf_counter()-construction
        if len(pack.inner.engines)!=216:raise RuntimeError("Unexpected independentDFN count")
        result["initial_state"]=state_row(pack)
        result["execution_policy"]=pack.inner.execution_policy
        result["physical_series_membership"]=pack.inner.zone_series_group_ids
        result["per_cell_states"]=[dict(timestamp_s=0.,cells=per_cell(pack))]
        result["status"]="running";write_json(out/"result.json",result)
        for command in spec["commands"]:
            row=step_profile(pack,command)
            result["steps"].append(row)
            result["per_cell_states"].append(dict(timestamp_s=row["state"]["timestamp_s"],cells=per_cell(pack)))
            checkpoint_started=time.perf_counter()
            write_json(out/"private/last_accepted_app_checkpoint.json",pack.checkpoint())
            result["checkpoint_write_wall_seconds"]+=time.perf_counter()-checkpoint_started
            result["execution_policy"]=pack.inner.execution_policy
            write_json(out/"result.json",result)
        expected_charge=sum(max(-current,0.) for current in COMMANDS)/3600
        expected_discharge=sum(max(current,0.) for current in COMMANDS)/3600
        result["accepted_state_checks"]=dict(steps=len(result["steps"]),final_time_s=pack.inner.time_s,
            independent_DFN_states=len(pack.inner.engines),
            charge_ah_error=pack.inner.charge_ah-expected_charge,
            discharge_ah_error=pack.inner.discharge_ah-expected_discharge)
        if (abs(pack.inner.time_s-7.)>1e-9 or abs(pack.inner.charge_ah-expected_charge)>1e-10
                or abs(pack.inner.discharge_ah-expected_discharge)>1e-10):
            raise RuntimeError("Accepted state/time/Ah continuity differs from the held-current protocol")
        nearzero=result["steps"][2:]
        result["nearzero_summary"]=dict(first_transition=nearzero[0]["wall_seconds"],
            subsequent_holds=[row["wall_seconds"] for row in nearzero[1:]],
            first_transition_previews=nearzero[0]["preview_integrations"],
            subsequent_hold_previews=[row["preview_integrations"] for row in nearzero[1:]],
            interpretation="A measuredfirsttransition is reported separately; persistentparking cost is determined fromfour subsequentholds, notassumed")
        result["status"]="completed"
    except BaseException as error:
        result.update(status="failed",error=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    finally:
        if pack is not None:
            pack.close()
        result["child_wall_seconds"]=time.perf_counter()-began
        result["source_hashes_unchanged"]=sources(spec["config_path"])==spec["sources"]
        write_json(out/"result.json",result)
        states=[result.get("initial_state")]+[row["state"] for row in result["steps"]]
        with (out/"raw_input.csv").open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader()
            for state in filter(None,states):
                writer.writerow(dict(vehicle_id="ISOLATED-RUNTIME-PROFILE",cycle_id=0,
                    **{field:state[field] for field in FIELDS[2:]}))
    return 0 if result["status"]=="completed" and result["source_hashes_unchanged"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--config",default=str(APP/"configs/m50t_dfn.json"))
    parser.add_argument("--max-wall-seconds",type=float,default=180.)
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.child:
        if not args.output or os.environ.get(PROFILE_ENV)!="1":parser.error("Child requires explicit isolatedprofiling environment")
        return child(Path(args.output).resolve())
    if not math.isfinite(args.max_wall_seconds) or not 1<=args.max_wall_seconds<=180:
        parser.error("Wholechildwallbudget mustbe1..180seconds")
    spec=plan(args.config)
    if args.plan_only:
        print(json.dumps({key:value for key,value in spec.items() if key not in ("config","sources")},indent=2));return 0
    if not args.output:parser.error("--output is required")
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/"private").mkdir();write_json(out/"protocol.json",spec)
    env=os.environ.copy();env.update({PROFILE_ENV:"1", "PYTHONUNBUFFERED":"1"})
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[key]="1"
    options={"start_new_session":True} if os.name=="posix" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
    began=time.perf_counter();timed_out=False
    with (out/"console.log").open("w",encoding="utf-8") as log:
        proc=subprocess.Popen([sys.executable,str(SCRIPT),"--child","--output",str(out)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,**options)
        meter=ProcessMeter(proc.pid)
        try:
            while proc.poll() is None:
                meter.sample()
                if time.perf_counter()-began>=args.max_wall_seconds:
                    timed_out=True;stop_tree(proc,force=True);proc.wait(timeout=10);break
                time.sleep(.1)
        except BaseException:
            stop_tree(proc,force=True);proc.wait(timeout=10);raise
        meter.sample()
    elapsed=time.perf_counter()-began
    measurement=dict(wall_seconds=elapsed,returncode=proc.returncode,timed_out=timed_out,
        max_wall_seconds=args.max_wall_seconds,**meter.result(elapsed))
    write_json(out/"host_measurement.json",measurement)
    path=out/"result.json";result=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    status="completed" if not timed_out and proc.returncode==0 and result.get("status")=="completed" else "incomplete_or_failed"
    assessment=dict(status=status,measurement=measurement,steps_completed=len(result.get("steps",[])),
        source_hashes_unchanged=sources(args.config)==spec["sources"],
        nearzero_summary=result.get("nearzero_summary"),
        scope="Instrumentedshortcurrent-drivenDFNprofile only; no unprofiledspeed, fullcycle, vehicle or ageingaccuracyclaim")
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment,indent=2))
    return 0 if status=="completed" and assessment["source_hashes_unchanged"] else 1


# The explicit environment is inherited by multiprocessing's spawn interpreter.
# Installing this at import makes the module-level wrapper pickle/import-safe.
if os.environ.get(PROFILE_ENV)=="1":install_hooks()

if __name__=="__main__":raise SystemExit(main())
