"""Independent, bounded screen of nonuniform guarded series archetypes.

Default12S32P/one module compares96 independent DFNs with24 (weights1/1/10).
--full compares all108 series groups/864 DFNs with27 archetypes/216 DFNs.
Both variants use the SAME selected mesh, same physical population seeds and
initial conditions. Physical-member expansions below are representative-state
PROXIES, not independently measured or independently solved physical cells.
No application history, production raw CSV, calibration or cohort is written.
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
from m50t_benchmark_spme import write_json,endpoint_guard_receipt,initial_algebraic_receipt,model_receipt

FAST_MESH=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
PULSE=[40.,-20.,0.,160.,-80.,0.]
NUMERIC_FIELDS=("time_s","pack_voltage_v","pack_current_a","soc_reference_pct",
    "physical_cell_temperature_min_c","physical_cell_temperature_max_c",
    "physical_cell_soc_min_pct","physical_cell_soc_max_pct","cumulative_charge_ah",
    "cumulative_discharge_ah","efc")


def sources():
    files=[SCRIPT,ROOT/"tools/m50t_benchmark_parallel.py",ROOT/"tools/m50t_benchmark_spme.py"]
    for folder,pattern in (("echem","*.py"),("calibration","m50t_*.json"),
                           ("datasets/m50t_parallel/source","*")):
        files.extend(p for p in (ROOT/folder).glob(pattern) if p.is_file())
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files))}


class _GeneratorProxy:
    def __init__(self,original,schedule,center):
        self.original=original;self.schedule=schedule;self.center=center;self.index=0
    def __getattr__(self,name):return getattr(self.original,name)
    def uniform(self,low=0.,high=1.,size=None):
        import numpy as np
        original=self.original.uniform(low,high,size)
        shape=np.asarray(original).shape
        n=int(np.asarray(original).size)
        requested=self.schedule[self.index:self.index+n]
        if len(requested)!=n:raise RuntimeError("Synthetic SOC schedule exhausted")
        values=np.asarray(requested,dtype=float)/100.-self.center
        if np.any(values<low-1e-12) or np.any(values>high+1e-12):
            raise RuntimeError("Synthetic SOC schedule outside explicitly declared spread")
        self.index+=n
        return float(values[0]) if size is None else values.reshape(shape)


class _RandomProxy:
    def __init__(self,original,seed,schedule,center):
        self.original=original;self.seed=seed;self.schedule=schedule;self.center=center
    def __getattr__(self,name):return getattr(self.original,name)
    def default_rng(self,seed=None):
        generator=self.original.default_rng(seed)
        return _GeneratorProxy(generator,self.schedule,self.center) if seed==self.seed else generator


class _NumpyProxy:
    def __init__(self,original,random):self.original=original;self.random=random
    def __getattr__(self,name):return getattr(self.original,name)


def install_synthetic_challenge(config):
    """Patch only this disposable core module, never NumPy or source files.

    Each12S module has one10%SOC/80%capacity group and a separate19%SOC high-R
    group (+6mOhm contact R), with the other groups at19%SOC. No hot-cell or
    mechanism/ageing validation is implied. The original measured population
    generator keeps its untouched NumPy and seed+physical-index permutations.
    """
    import numpy as np
    import echem.m50t_pack as core
    original_population=core.measured_population
    weak=[12*m+9 for m in range(config["modules"])]
    stress=[12*m+3 for m in range(config["modules"])]
    schedule=[10. if i+1 in weak else 19. for i in range(config["series"])]
    def population(source,count,seed,initial_temperature_c,temperature_spread_c=0.):
        cells=copy.deepcopy(original_population(source,count,seed,initial_temperature_c,temperature_spread_c))
        physical_id=seed-config["seed"]+1
        if physical_id in weak:
            for cell in cells:cell["capacity_scale"]*=.8
        if physical_id in stress:
            for cell in cells:cell["extra_resistance_ohm"]+=.006
        return cells
    core.measured_population=population
    core.np=_NumpyProxy(np,_RandomProxy(np.random,config["seed"],schedule,config["initial_soc_pct"]/100.))
    return dict(synthetic=True,weak_physical_series_ids=weak,high_R_physical_series_ids=stress,
        physical_series_soc_schedule_pct=schedule,weak_capacity_scale_multiplier=.8,
        high_R_contact_resistance_added_ohm=.006,initial_temperature_c=25.,
        no_hot_cell_validation=True,original_population_seeds_preserved=True,
        source_files_or_global_numpy_modified=False,
        scope="known synthetic faults for short guard-retention verification, not measured manufacturing or ageing statistics")


def brief(state):
    result={k:state[k] for k in NUMERIC_FIELDS}
    result["group_voltages_v"]=state["group_voltages_v"]
    result["cells"]=[{k:cell[k] for k in ("voltage_v","current_a","temperature_c","soc_pct")}
                     for cell in state["cells"]]
    return result


def describe_zones(pack,config):
    import echem.m50t_pack as core
    from echem.m50t_population import group_population
    cohort=json.loads(pack.cohort_path.read_text(encoding="utf-8"))
    descriptors=[]
    for zone,physical_ids in enumerate(pack.zone_series_group_ids):
        rows=pack.mapping[zone*pack.parallel_representatives:(zone+1)*pack.parallel_representatives]
        source_id=int(rows[0]["source_physical_series_group_id"])
        if any(int(row["source_physical_series_group_id"])!=source_id for row in rows):
            raise ValueError("A series archetype has inconsistent source IDs")
        pop=core.measured_population(cohort,pack.parallel,pack.seed+source_id-1,
            config["initial_temperature_c"],config.get("initial_temperature_spread_c",0.))
        members=group_population(pop,pack.parallel_representatives)
        if [len(g) for g in members]!=[int(row["parallel_multiplicity"]) for row in rows]:
            raise ValueError("Regenerated parallel membership does not match the actual archetype")
        descriptors.append(dict(zone_id=zone+1,physical_series_group_ids=list(physical_ids),
            source_physical_series_group_id=source_id,serial_multiplicity=len(physical_ids),
            parallel_member_indices=[list(map(int,g)) for g in members],
            parallel_weights=[len(g) for g in members]))
    return descriptors


def expand_proxy(result,state):
    """Reconstruct ordered physical slots while explicitly retaining proxy status."""
    config=result["config"];parallel=config["parallel"];reps=config["parallel_representatives"]
    output=[None]*(config["series"]*parallel)
    for z,descriptor in enumerate(result["zone_descriptors"]):
        representatives=state["cells"][z*reps:(z+1)*reps]
        slots=[None]*parallel
        for representative,members in zip(representatives,descriptor["parallel_member_indices"],strict=True):
            for member in members:
                if slots[member] is not None:raise ValueError("Duplicate parallel member")
                slots[member]=representative
        if any(c is None for c in slots):raise ValueError("Incomplete parallel proxy mapping")
        for physical in descriptor["physical_series_group_ids"]:
            left=(physical-1)*parallel
            if any(c is not None for c in output[left:left+parallel]):raise ValueError("Overlapping physical series archetypes")
            output[left:left+parallel]=slots
    if any(c is None for c in output):raise ValueError("Physical proxy map does not cover the pack")
    return output


def mapping_and_circuit_checks(pack,state):
    ids=[i for group in pack.zone_series_group_ids for i in group]
    complete=sorted(ids)==list(range(1,pack.series+1)) and len(set(ids))==pack.series
    weights=list(map(int,pack.zone_serial_multiplicities))
    parallel_residual=0.
    for z,zone in enumerate(pack.zones):
        currents=[state["cells"][z*pack.parallel_representatives+j]["current_a"]
                  for j in range(pack.parallel_representatives)]
        residual=sum(float(w)*i for w,i in zip(zone.weights,currents,strict=True))-state["pack_current_a"]
        parallel_residual=max(parallel_residual,abs(residual))
    series_sum=sum(state["group_voltages_v"])-state["pack_current_a"]*pack.bus_resistance_ohm
    residual=abs(series_sum-state["pack_voltage_v"])
    archetype_sum=sum(zone.state["pack_voltage_v"]*weight for zone,weight in zip(pack.zones,weights,strict=True))
    archetype_sum-=state["pack_current_a"]*pack.bus_resistance_ohm
    weighted_residual=abs(archetype_sum-state["pack_voltage_v"])
    heat_residual=0.
    if "mean_heat_to_boundary_w_by_engine" in state:
        total=sum(float(m["represented_physical_cells"])*heat for m,heat in
            zip(pack.mapping,state["mean_heat_to_boundary_w_by_engine"],strict=True))
        heat_residual=abs(total-state["mean_heat_to_boundary_w_total"])
    passed=complete and sum(weights)==pack.series and len(state["group_voltages_v"])==pack.series
    passed=passed and residual<1e-8 and weighted_residual<1e-8 and parallel_residual<1e-5 and heat_residual<1e-8
    return dict(passed=passed,physical_series_coverage_complete=complete,
        physical_series_slots=len(state["group_voltages_v"]),archetype_count=len(weights),
        serial_weights=weights,serial_weights_sum=sum(weights),series_voltage_sum_residual_v=residual,
        weighted_archetype_voltage_sum_residual_v=weighted_residual,
        physical_heat_weighting_residual_w=heat_residual,
        max_recomputed_parallel_KCL_residual_a=parallel_residual,
        series_weights_used_in_parallel_KCL=False)


def run_child(path):
    spec=json.loads(Path(path).read_text(encoding="utf-8"));out=Path(spec["output"])
    result=dict(status="starting",config=spec["config"],case=spec["case"],steps=[],
        no_history_or_raw_training_CSV_written=True,independent_physical_cell_histories=False,
        expanded_cells_are_proxy_slots=True)
    write_json(out/"result.json",result)
    pack=None;started=time.perf_counter()
    def interrupted(signum,frame):raise TimeoutError("Bounded guarded-archetype screen stopped")
    signal.signal(signal.SIGINT,interrupted)
    if hasattr(signal,"SIGTERM"):signal.signal(signal.SIGTERM,interrupted)
    try:
        if sources()!=spec["sources"]:raise RuntimeError("Frozen source files changed")
        from echem.m50t_pack import M50TPack
        from echem.engine import StepRejectedError
        challenge=install_synthetic_challenge(spec["config"]) if spec["case"]=="weak_cutoff" else dict(synthetic=False)
        result["challenge"]=challenge
        construct=time.perf_counter();pack=M50TPack(spec["config"],progress=lambda s:print(s,flush=True))
        result["construction_wall_seconds"]=time.perf_counter()-construct
        result["model_receipt"]=model_receipt(pack.engines[0])
        result["initial_algebraic_consistency"]=initial_algebraic_receipt(pack)
        if not result["initial_algebraic_consistency"]["passed"]:raise RuntimeError("Inconsistent initial DFN state")
        result["parameter_identity"]=pack._metadata["parameter_identity"]
        result["series_selection_metadata"]=pack.series_selection_metadata
        result["zone_descriptors"]=describe_zones(pack,spec["config"])
        result["independently_solved_DFNs"]=len(pack.engines)
        result["represented_physical_cells"]=pack.physical_cell_count
        result["mapping"]=pack.mapping
        result["initial_state"]=brief(pack.state)
        if spec["case"]=="weak_cutoff":
            initial_minimum=min(c["voltage_v"] for c in pack.state["cells"])
            result["initial_soft_guard_check"]=dict(minimum_cell_voltage_v=initial_minimum,
                threshold_v=spec["guard_voltage_v"],margin_v=initial_minimum-spec["guard_voltage_v"],
                above_threshold=initial_minimum>spec["guard_voltage_v"])
            if initial_minimum<=spec["guard_voltage_v"]:
                write_json(out/"result.json",result)
                raise RuntimeError("Weak-case initial voltage is already below soft guard; no crossing test is possible")
        result["initial_mapping_checks"]=mapping_and_circuit_checks(pack,pack.state)
        if not result["initial_mapping_checks"]["passed"]:raise RuntimeError("Initial mapping/circuit identity failed")
        result["status"]="running";write_json(out/"result.json",result)
        for index in range(spec["seconds"]):
            current=spec["weak_current_a"] if spec["case"]=="weak_cutoff" else PULSE[index%len(PULSE)]
            t0=pack.time_s;tick=time.perf_counter()
            try:state=pack.step_current(1.,current,25.)
            except StepRejectedError as error:
                result["cutoff"]=dict(kind="native_physics_rejection",last_accepted_time_s=t0,
                    attempted_interval_s=[t0,t0+1.],no_manual_crossing_time_inferred=True,
                    error_type=type(error).__name__,message=str(error),
                    state_rollback_verified=abs(pack.time_s-t0)<1e-12)
                raise
            wall=time.perf_counter()-tick
            row=dict(step_index=index+1,dt_s=1.,requested_current_a=current,wall_seconds=wall,
                state=brief(state),mean_voltage_v=pack.mean_voltage_v,
                signed_interval_energy_wh=pack.mean_voltage_v*current/3600,
                endpoint_guards=endpoint_guard_receipt(pack,state),
                mapping_checks=mapping_and_circuit_checks(pack,state))
            for key in ("max_kcl_residual_a","max_common_voltage_residual_v","preview_integrations",
                "iterations","parallel_timing","mean_heat_to_boundary_w_by_engine","mean_heat_to_boundary_w_total"):
                if key in state:row[key]=state[key]
            if not row["mapping_checks"]["passed"]:raise RuntimeError("Accepted mapping/KCL identity failed")
            result["steps"].append(row);write_json(out/"result.json",result)
            if spec["case"]=="weak_cutoff":
                cells=expand_proxy(result,row["state"])
                minimum=min(c["voltage_v"] for c in cells)
                if minimum<=spec["guard_voltage_v"]:
                    weakest=[j+1 for j,c in enumerate(cells) if abs(c["voltage_v"]-minimum)<1e-8]
                    result["cutoff"]=dict(kind="manual_soft_cell_voltage_guard",time_s=pack.time_s,
                        crossing_interval_s=[t0,pack.time_s],threshold_v=spec["guard_voltage_v"],
                        minimum_proxy_cell_voltage_v=minimum,
                        weakest_physical_series_ids=sorted({(i-1)//pack.parallel+1 for i in weakest}),
                        weakest_proxy_cell_ids=weakest,
                        known_weak_series_retained=any((i-1)//pack.parallel+1 in challenge["weak_physical_series_ids"] for i in weakest))
                    break
        result["integration_wall_seconds"]=sum(s["wall_seconds"] for s in result["steps"])
        result["warm_wall_seconds"]=sum(s["wall_seconds"] for s in result["steps"][1:])
        result["execution_policy"]=pack.execution_policy
        result["weak_cutoff_reached"]=bool(result.get("cutoff",{}).get("kind")=="manual_soft_cell_voltage_guard")
        result["status"]="completed"
    except BaseException as error:
        result["status"]="deadline" if isinstance(error,TimeoutError) else "failed"
        result["error"]=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    finally:
        if pack is not None:
            try:pack.close(terminate=result["status"]!="completed")
            except BaseException as error:result.update(status="failed",close_error=str(error))
        result["total_child_wall_seconds"]=time.perf_counter()-started
        result["source_hashes_unchanged"]=sources()==spec["sources"]
        if not result["source_hashes_unchanged"]:result["status"]="source_changed"
        write_json(out/"result.json",result)
    return 0 if result["status"]=="completed" else 1


def run_variant(out,config,frozen,args):
    out.mkdir();spec=dict(output=str(out),config=config,sources=frozen,case=args.case,seconds=args.seconds,
                         guard_voltage_v=args.guard_voltage_v,weak_current_a=args.weak_current_a)
    write_json(out/"run_spec.json",spec)
    env=os.environ.copy();env.pop("M50T_EXPERIMENTAL_SPMe_BENCHMARK_BACKEND",None)
    env.update({k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
        "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")});env["PYTHONUNBUFFERED"]="1"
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
    measurement=dict(wall_seconds=wall,returncode=process.returncode,deadline_reached=deadline,
        process_tree_force_killed=forced,max_wall_seconds=args.max_wall_seconds,**meter.result(wall))
    write_json(out/"host_measurement.json",measurement)
    path=out/"result.json"
    result=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(status="deadline" if deadline else "failed_before_result")
    return dict(result=result,measurement=measurement)


def compare(reference,candidate,case):
    a,b=reference["result"],candidate["result"]
    if a["parameter_identity"]!=b["parameter_identity"]:raise ValueError("Calibrated parameter identities differ")
    if a["config"]["mesh"]!=b["config"]["mesh"]:raise ValueError("Mesh differs; cannot isolate series grouping")
    maxima={k:0. for k in ("pack_voltage_abs_v","pack_voltage_relative","physical_proxy_voltage_abs_v",
        "physical_proxy_current_abs_a","physical_proxy_soc_abs_pp","physical_proxy_temperature_abs_c",
        "minimum_cell_voltage_abs_v","maximum_cell_voltage_abs_v","maximum_temperature_abs_c",
        "mean_soc_abs_pp","charge_abs_ah","discharge_abs_ah","parallel_KCL_residual_a",
        "series_voltage_sum_residual_v","boundary_heat_total_abs_w")}
    pairs=[(dict(state=a["initial_state"]),dict(state=b["initial_state"]))]
    by_time={s["state"]["time_s"]:s for s in b["steps"]}
    pairs.extend((s,by_time[s["state"]["time_s"]]) for s in a["steps"] if s["state"]["time_s"] in by_time)
    if len(pairs)<2:raise ValueError("No accepted shared physical endpoint")
    peak=max(abs(c["current_a"]) for s in a["steps"] for c in s["state"]["cells"])
    energies={"charge_wh":[0.,0.],"discharge_wh":[0.,0.],"boundary_heat_j":[0.,0.]}
    for sa,sb in pairs:
        x,y=sa["state"],sb["state"]
        def update(name,value):maxima[name]=max(maxima[name],abs(value))
        update("pack_voltage_abs_v",x["pack_voltage_v"]-y["pack_voltage_v"])
        update("pack_voltage_relative",(x["pack_voltage_v"]-y["pack_voltage_v"])/max(abs(x["pack_voltage_v"]),1e-12))
        update("mean_soc_abs_pp",x["soc_reference_pct"]-y["soc_reference_pct"])
        update("charge_abs_ah",x["cumulative_charge_ah"]-y["cumulative_charge_ah"])
        update("discharge_abs_ah",x["cumulative_discharge_ah"]-y["cumulative_discharge_ah"])
        px,py=expand_proxy(a,x),expand_proxy(b,y)
        for key,name in (("voltage_v","physical_proxy_voltage_abs_v"),("current_a","physical_proxy_current_abs_a"),
                         ("soc_pct","physical_proxy_soc_abs_pp"),("temperature_c","physical_proxy_temperature_abs_c")):
            update(name,max(abs(cx[key]-cy[key]) for cx,cy in zip(px,py,strict=True)))
        update("minimum_cell_voltage_abs_v",min(c["voltage_v"] for c in px)-min(c["voltage_v"] for c in py))
        update("maximum_cell_voltage_abs_v",max(c["voltage_v"] for c in px)-max(c["voltage_v"] for c in py))
        update("maximum_temperature_abs_c",max(c["temperature_c"] for c in px)-max(c["temperature_c"] for c in py))
        if "dt_s" in sa:
            for j,step in enumerate((sa,sb)):
                energy=step["signed_interval_energy_wh"]
                energies["charge_wh"][j]+=max(-energy,0.);energies["discharge_wh"][j]+=max(energy,0.)
                energies["boundary_heat_j"][j]+=step["mean_heat_to_boundary_w_total"]*step["dt_s"]
                update("parallel_KCL_residual_a",step["mapping_checks"]["max_recomputed_parallel_KCL_residual_a"])
                update("series_voltage_sum_residual_v",step["mapping_checks"]["weighted_archetype_voltage_sum_residual_v"])
            update("boundary_heat_total_abs_w",sa["mean_heat_to_boundary_w_total"]-sb["mean_heat_to_boundary_w_total"])
    maxima["physical_proxy_current_relative_peak"]=maxima["physical_proxy_current_abs_a"]/max(peak,1e-12)
    for name,pair in energies.items():
        maxima[name+"_relative_error"]=abs(pair[0]-pair[1])/max(abs(pair[0]),1e-12)
    limits=dict(pack_voltage_relative=.005,minimum_cell_voltage_abs_v=.02,maximum_cell_voltage_abs_v=.02,
        maximum_temperature_abs_c=.5,mean_soc_abs_pp=.1,charge_abs_ah=1e-9,discharge_abs_ah=1e-9,
        charge_wh_relative_error=.01,discharge_wh_relative_error=.01,
        parallel_KCL_residual_a=1e-5,series_voltage_sum_residual_v=1e-8)
    # Per-slot errors disclose every unresolved source-cohort substitution;
    # the safety screen separately requires protected extrema/cutoff fidelity.
    numerical_pass=all(maxima[k]<=v for k,v in limits.items())
    cutoff=None
    if case=="weak_cutoff":
        ca,cb=a.get("cutoff",{}),b.get("cutoff",{})
        both=bool(a.get("weak_cutoff_reached") and b.get("weak_cutoff_reached"))
        initially_safe=bool(a.get("initial_soft_guard_check",{}).get("above_threshold")
                            and b.get("initial_soft_guard_check",{}).get("above_threshold"))
        delta=cb.get("time_s",math.inf)-ca.get("time_s",0.) if both else None
        cutoff=dict(both_reached=both,reference=ca,candidate=cb,time_difference_s=delta,
            both_initially_above_soft_guard=initially_safe,
            passed=bool(both and initially_safe and len(a["steps"])>=1 and len(b["steps"])>=1
                        and abs(delta)<=1. and ca.get("known_weak_series_retained") and cb.get("known_weak_series_retained")),
            time_resolution_s=1.,not_reached_is_inconclusive_not_pass=True,
            hot_cell_or_temperature_guard_tested=False)
    return dict(screen_passed=numerical_pass and (cutoff is None or cutoff["passed"]),
        numerical_screen_passed=numerical_pass,max_errors=maxima,engineering_limits=limits,
        limits_are_external_standard=False,cutoff_check=cutoff,shared_endpoints_including_t0=len(pairs),
        integrated_totals_at_shared_endpoints=energies,
        reference_independent_DFNs=a["independently_solved_DFNs"],candidate_independent_DFNs=b["independently_solved_DFNs"],
        integration_speedup=a["integration_wall_seconds"]/b["integration_wall_seconds"],
        warm_speedup=(a["warm_wall_seconds"]/b["warm_wall_seconds"] if b["warm_wall_seconds"]>0 else None),
        total_process_speedup=reference["measurement"]["wall_seconds"]/candidate["measurement"]["wall_seconds"],
        timing_comparable_protocol_length=len(a["steps"])==len(b["steps"]),
        proxy_note="Physical slots share selected series and parallel archetype states; these are not3456 independently solved cells",
        energy_basis="held-current endpoint pack.mean_voltage_v quadrature, same as existing simulator",
        scope="short numerical and synthetic soft-guard screen, not real vehicle/lifetime/thermal-extreme validation")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child");p.add_argument("--output");p.add_argument("--full",action="store_true")
    p.add_argument("--case",choices=("pulse","weak_cutoff"),default="pulse")
    p.add_argument("--seconds",type=int,default=6);p.add_argument("--workers",type=int)
    p.add_argument("--mesh",choices=("fast","reference"),default="fast")
    p.add_argument("--compile-solver",choices=("auto","true","false"),default="auto")
    p.add_argument("--max-wall-seconds",type=float,default=180.)
    p.add_argument("--guard-voltage-v",type=float,default=3.2)
    p.add_argument("--weak-current-a",type=float,default=160.)
    args=p.parse_args()
    if args.child:return run_child(args.child)
    if not args.output:p.error("--output required")
    if not 1<=args.seconds<=30 or not 20<=args.max_wall_seconds<=180:p.error("seconds1..30, wall20..180s pervariant")
    if not 2.7<=args.guard_voltage_v<=3.6 or not 10<=args.weak_current_a<=232.8:p.error("Guard2.7..3.6V, weak current10..232.8A")
    from echem.m50t_candidate import MESH
    series,modules=(108,9) if args.full else (12,1)
    workers=args.workers if args.workers is not None else (8 if args.full else 1)
    if not 1<=workers<=32:p.error("workers1..32 required")
    config=dict(series=series,parallel=32,modules=modules,series_zones=series,parallel_representatives=8,
        series_grouping="independent",seed=2026,initial_soc_pct=14.5 if args.case=="weak_cutoff" else 60.,
        initial_soc_spread_pct=4.5 if args.case=="weak_cutoff" else 0.,
        initial_temperature_c=25.,initial_temperature_spread_c=0.,max_abs_cell_current_a=12.,bus_resistance_ohm=0.,
        parallel_workers=workers,compile_solver={"auto":"auto","true":True,"false":False}[args.compile_solver],
        native_batch=True,mesh=FAST_MESH if args.mesh=="fast" else MESH)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False);frozen=sources()
    write_json(out/"protocol.json",dict(config=config,case=args.case,seconds=args.seconds,dt_s=1.,
        pulse_currents_a=PULSE,weak_current_a=args.weak_current_a,guard_voltage_v=args.guard_voltage_v,
        mesh_same_in_both_variants=True,runtime=runtime_metadata(),sources=frozen,
        synthetic_weak_case_only=args.case=="weak_cutoff",no_histories_or_production_CSV=True,
        scope="guarded nonuniform1/1/10 series archetypes with8parallel reps, fixed boundary25C"))
    runs=[]
    for name,grouping,zones in (("independent","independent",series),("guarded","guarded_module3",modules*3)):
        if sources()!=frozen:raise RuntimeError("Frozen sources changed between variants")
        branch=copy.deepcopy(config);branch.update(series_grouping=grouping,series_zones=zones)
        run=run_variant(out/name,branch,frozen,args);runs.append(run)
        print(json.dumps(dict(variant=name,status=run["result"]["status"],wall_s=run["measurement"]["wall_seconds"],
            integration_s=run["result"].get("integration_wall_seconds"),cutoff=run["result"].get("cutoff"))),flush=True)
    complete=all(r["result"]["status"]=="completed" for r in runs)
    assessment=dict(status="completed" if complete else "incomplete",source_hashes_unchanged=sources()==frozen,
        comparison=compare(*runs,args.case) if complete else None,
        runs=[dict(measurement=r["measurement"],status=r["result"]["status"],error=r["result"].get("error")) for r in runs])
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if complete else 1


if __name__=="__main__":raise SystemExit(main())
