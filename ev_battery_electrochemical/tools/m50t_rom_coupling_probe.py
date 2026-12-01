"""Bounded real-DFN parallel-circuit comparison with a ROM current predictor.

Default is one measured8-representative/32P group; --full-pack selects the
108S32P virtual pack with27guarded archetypes/216fullDFNs/8workers. BOTH paths retain full DFN
states and the same circuit tolerances. The ROM suggests an initial guess only;
its state/output is never a physical accepted observation. Build, warm-up,
predictor work and ALL full-DFN trial rows (including failed seeds) are separate.
This is not a drive cycle, lifetime or real-vehicle validation.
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

ROOT=Path(__file__).resolve().parents[1];SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from m50t_benchmark_parallel import ProcessMeter,stop_tree,runtime_metadata
from m50t_benchmark_spme import json_primitives,write_json

FAST_MESH=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
CURRENTS=[40.,-20.,.1,0.,-.1,80.,.2,-.2,40.,-20.]


def digest(value):
    return hashlib.sha256(json.dumps(json_primitives(value),sort_keys=True,separators=(",", ":"),allow_nan=False).encode()).hexdigest()


def physical_checkpoint(group):
    if hasattr(group,"zones"):
        return dict(cells=[e.checkpoint() for e in group.engines],time_s=group.time_s,current_a=group.current_a,
            charge_ah=group.charge_ah,discharge_ah=group.discharge_ah,
            accepted_steps=[zone.accepted_steps for zone in group.zones],
            last_currents_a=[zone._last_currents.tolist() for zone in group.zones],
            mapping_sha256=group.mapping_sha256)
    return dict(cells=[e.checkpoint() for e in group.engines],time_s=group.time_s,current_a=group.current_a,
        charge_ah=group.charge_ah,discharge_ah=group.discharge_ah,accepted_steps=group.accepted_steps,
        last_currents_a=group._last_currents.tolist())


def sources():
    files=[SCRIPT,ROOT/"tools/m50t_benchmark_parallel.py",ROOT/"tools/m50t_benchmark_spme.py"]
    for folder,pattern in (("echem","*.py"),("calibration","m50t_*.json"),("datasets/m50t_parallel/source","*")):
        files.extend(p for p in (ROOT/folder).glob(pattern) if p.is_file())
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}


def warm_full_DFN_previews(group,retentions,resistances,boundaries):
    """Warm the actual native/sequential preview path, never commit a cell."""
    before=digest(physical_checkpoint(group));start=time.perf_counter()
    cells=group.engines;current=.25/group.physical_cell_count
    eligible=getattr(type(cells[0]),"batch_eligible",None)
    native=bool(group.use_native_batch and eligible and eligible(cells))
    if native:
        candidates=type(cells[0]).preview_batch(cells,1.,[current]*len(cells),boundaries,retentions,resistances)
        for cell,candidate in zip(cells,candidates,strict=True):cell.preview_state(candidate)
    else:
        for cell,q,r,t in zip(cells,retentions,resistances,boundaries,strict=True):
            candidate=cell.preview_step(1.,current,t,capacity_retention=q,extra_resistance_ohm=r)
            cell.preview_state(candidate)
    unchanged=digest(physical_checkpoint(group))==before
    if not unchanged:raise RuntimeError("Noncommitting full-DFN warm-up advanced accepted source state")
    return dict(wall_seconds=time.perf_counter()-start,accepted_full_DFN_checkpoint_unchanged=unchanged,
        actual_native_batch_path=native,commit_called=False,current_per_cell_a=current,dt_s=1.)


def _build_source(spec):
    from echem.m50t_calibrated import build_calibrated_candidate
    from echem.m50t_candidate import OPTIONS,MESH
    from echem.m50t_population import measured_population,group_population,representatives
    from echem.shared_engine import SharedDFNTemplate
    from echem.m50t_execution import resolve_compile_policy,activate_compile_policy,verify_template_backend
    policy=resolve_compile_policy(spec["compile_source"]);activate_compile_policy(policy)
    parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
    path=ROOT/"datasets/m50t_parallel/source/cohort.json";cohort=json.loads(path.read_text(encoding="utf-8"))
    source=cohort["source"];provenance=path.parent/source["provenance_file"]
    if hashlib.sha256(provenance.read_bytes()).hexdigest()!=source["provenance_sha256"]:
        raise ValueError("Measured cohort extraction provenance changed")
    spread=.2 if spec["heterogeneous"] else 0.
    population=measured_population(cohort,32,2026,25.,spread)
    grouping={};members=group_population(population,8,metadata=grouping);reps=representatives(population,members)
    mesh=FAST_MESH if spec["mesh"]=="fast" else MESH
    templates={};engines=[];backend=[];initial=[]
    for j,rep in enumerate(reps):
        soc=.6+(.0002 if j%2 else -.0002) if spec["heterogeneous"] else .6
        key=(soc,rep["initial_temperature_c"])
        if key not in templates:
            templates[key]=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=mesh,
                empirical_aging=True,initial_soc=soc,initial_temperature_c=key[1],
                solver_settings={"options":{"num_threads":1,"compile":policy["compile_solver"]}})
            backend.append(verify_template_backend(templates[key],policy))
        engines.append(templates[key].create_cell(capacity_scale=rep["capacity_scale"]))
        initial.append(dict(rep,initial_soc_fraction=soc))
    base_R=[rep["extra_resistance_ohm"] for rep in reps];q=[1.]*8;boundary=[25.]*8
    tick=time.perf_counter()
    # Real1ms preparation, not a forged checkpoint/material snap. It is outside
    # the held-current comparison and is identical on both fresh branches.
    for cell,retention,resistance,t in zip(engines,q,base_R,boundary,strict=True):
        cell.step(.001,0.,t,capacity_retention=retention,extra_resistance_ohm=resistance)
    preparation=time.perf_counter()-tick
    return engines,[len(g) for g in members],q,base_R,boundary,dict(
        cohort_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),grouping=grouping,
        initial_representatives=initial,original_parallel_member_indices=[list(map(int,g)) for g in members],
        source_backend=backend,source_template_count=len(templates),actual_material_preparation_s=.001,
        preparation_wall_seconds=preparation,heterogeneous_SOC_T_are_declared_synthetic_offsets=spec["heterogeneous"])


def inventory(group):
    import numpy as np
    values=[]
    for cell in group.engines:
        solution=cell._accepted_solution;model=cell.simulation.built_model
        y=np.asarray(solution.all_ys[-1],float)[:,-1:]
        v=np.asarray(model.get_processed_variable_or_event("Total lithium [mol]").evaluate(
            float(solution.t[-1]),y=y,inputs=cell._inputs),float).reshape(-1)
        values.append(float(v[0]))
    weights=([m["represented_physical_cells"] for m in group.mapping] if hasattr(group,"mapping") else group.weights)
    return dict(per_representative_mol=values,weighted_group_mol=sum(w*v for w,v in zip(weights,values,strict=True)),
        scope="original full-DFN accessible inventory; effective-area input changes may change this property projection")


def run_child(path):
    spec=json.loads(Path(path).read_text(encoding="utf-8"));out=Path(spec["output"])
    if spec.get("full_pack"):return run_full_pack_child(spec,out)
    result=dict(status="starting",variant=spec["variant"],steps=[],single_parallel_group_only=True,
        represented_physical_cells=32,physical_series_groups=1,independent_accepted_DFNs=8,ROM_is_initial_guess_only=True,
        history_or_production_CSV_written=False,full_cycle_or_real_vehicle_validated=False)
    write_json(out/"result.json",result);started=time.perf_counter()
    def interrupted(signum,frame):raise TimeoutError("Bounded full-DFN coupling probe stopped")
    signal.signal(signal.SIGINT,interrupted)
    if hasattr(signal,"SIGTERM"):signal.signal(signal.SIGTERM,interrupted)
    try:
        if sources()!=spec["sources"]:raise RuntimeError("Frozen sources changed")
        from echem.weighted_parallel import WeightedParallelPack
        from echem.shared_engine import SharedDFNCellEngine
        from echem.engine import StepRejectedError
        tick=time.perf_counter();engines,weights,q,base_R,boundary,metadata=_build_source(spec)
        result["source_build_and_preparation_wall_seconds"]=time.perf_counter()-tick;result["source"]=metadata
        options=dict(max_abs_cell_current_a=12.,use_native_batch=True)
        if spec["variant"]=="assisted":
            from echem.m50t_rom_coupling import ROMAssistedParallelPack
            predictor=None
            if spec["prediction_policy"]!="equal_current_transition":
                from echem.m50t_rom_predictor import ROMCurrentPredictor
                tick=time.perf_counter()
                predictor=ROMCurrentPredictor(engines,weights,current_bound=12.,voltage_tolerance_v=1e-6,
                    current_tolerance_a=1e-7,compile_online=spec["compile_ROM"])
                result["predictor_constructor_wall_seconds"]=time.perf_counter()-tick
            else:
                result["predictor_constructor_wall_seconds"]=0.
                result["ROM_predictor_not_constructed_for_uniform_seed"]=True
            group=ROMAssistedParallelPack(engines,weights,predictor=predictor,
                prediction_policy=spec["prediction_policy"],**options)
        else:group=WeightedParallelPack(engines,weights,**options)
        result["initial_physical_checkpoint"]=physical_checkpoint(group)
        result["initial_physical_checkpoint_sha256"]=digest(result["initial_physical_checkpoint"])
        result["full_DFN_noncommitting_warmup"]=warm_full_DFN_previews(group,q,base_R,boundary)
        if spec["variant"]=="assisted" and predictor is not None:
            before=digest(physical_checkpoint(group));tick=time.perf_counter()
            receipt=predictor.warmup(max_wall_seconds=spec["predictor_warmup_seconds"])
            result["predictor_warmup"]=dict(wall_seconds=time.perf_counter()-tick,receipt=receipt,
                accepted_source_unchanged=digest(physical_checkpoint(group))==before)
            if not result["predictor_warmup"]["accepted_source_unchanged"]:raise RuntimeError("Predictor warm-up advanced full DFN state")
        counts=dict(full_DFN_trial_rows=0,native_batch_calls=0,sequential_calls=0,full_DFN_preview_wall_seconds=0.)
        for cell in engines:
            original=cell.preview_step
            def counted(*args,_original=original,**kwargs):
                counts["full_DFN_trial_rows"]+=1;counts["sequential_calls"]+=1;tick=time.perf_counter()
                try:return _original(*args,**kwargs)
                finally:counts["full_DFN_preview_wall_seconds"]+=time.perf_counter()-tick
            cell.preview_step=counted
        original_batch=SharedDFNCellEngine.preview_batch
        def counted_batch(cells,*args,**kwargs):
            counts["full_DFN_trial_rows"]+=len(cells);counts["native_batch_calls"]+=1;tick=time.perf_counter()
            try:return original_batch(cells,*args,**kwargs)
            finally:counts["full_DFN_preview_wall_seconds"]+=time.perf_counter()-tick
        SharedDFNCellEngine.preview_batch=staticmethod(counted_batch)
        initial_inventory=inventory(group);result["initial_inventory"]=initial_inventory
        initial_steps=[cell.state["counters"]["accepted_steps"] for cell in engines]
        origin=group.time_s
        result["status"]="running";write_json(out/"result.json",result)
        for index,current in enumerate(CURRENTS[:spec["steps"]]):
            requested_q=[1. if index<6 else .9995 if index==6 else .98]*8
            requested_R=[r+(0. if index<7 else .002) for r in base_R]
            before=counts.copy();tick=time.perf_counter()
            state=group.step_current(1.,current,25.,capacity_retention=requested_q,
                extra_resistance_ohm=requested_R,boundary_temperatures_c=boundary)
            wall=time.perf_counter()-tick
            accepted=physical_checkpoint(group)
            if not all(cell.state["counters"]["accepted_steps"]==n+index+1 for cell,n in zip(engines,initial_steps,strict=True)):
                raise AssertionError("Full-DFN trials committed more than one physical interval")
            if abs(group.time_s-(origin+index+1))>1e-9:raise AssertionError("Accepted group clock changed unexpectedly")
            row=dict(step_index=index+1,elapsed_s=group.time_s-origin,dt_s=1.,requested_current_a=current,
                requested_capacity_retention=requested_q,requested_extra_resistance_ohm=requested_R,
                state=state,wall_seconds=wall,actual_full_DFN_work={k:counts[k]-before[k] for k in counts},
                physical_checkpoint=accepted,inventory=inventory(group),
                signed_endpoint_energy_j=state["pack_voltage_v"]*current,
                material_step_is_synthetic_contract_probe=index>=6)
            result["steps"].append(row);write_json(out/"result.json",result)
        # A physically impossible pack-current request must preserve the entire
        # already accepted full-DFN prefix, not merely its six public scalars.
        timed_work=counts.copy();before=digest(physical_checkpoint(group));rejected=False
        try:group.step_current(1.,32*12.+1.,25.,capacity_retention=[.98]*8,
                               extra_resistance_ohm=[r+.002 for r in base_R])
        except (ValueError,StepRejectedError) as error:
            rejected=True;rejection=dict(type=type(error).__name__,message=str(error))
        result["invalid_request_rollback"]=dict(rejected=rejected,error=rejection if rejected else None,
            complete_accepted_checkpoint_unchanged=digest(physical_checkpoint(group))==before)
        if not rejected or not result["invalid_request_rollback"]["complete_accepted_checkpoint_unchanged"]:
            raise AssertionError("Rejected request corrupted accepted full-DFN prefix")
        result["timed_full_DFN_work"]=timed_work
        result["invalid_request_full_DFN_work"]={k:counts[k]-timed_work[k] for k in counts}
        result["integration_wall_seconds"]=sum(row["wall_seconds"] for row in result["steps"])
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


def run_full_pack_child(spec,out):
    result=dict(status="starting",variant=spec["variant"],steps=[],single_parallel_group_only=False,
        represented_physical_cells=3456,physical_series_groups=108,independent_accepted_DFNs=216,
        series_archetypes=27,series_weights_per_module=[1,1,10],parallel_representatives_per_archetype=8,
        ROM_is_initial_guess_only=True,history_or_production_CSV_written=False,
        full_cycle_or_real_vehicle_validated=False,predictor_cold_work_included_in_timed_near_zero_steps=True)
    write_json(out/"result.json",result);started=time.perf_counter();pack=None
    def interrupted(signum,frame):raise TimeoutError("Bounded216DFN coupling probe stopped")
    signal.signal(signal.SIGINT,interrupted)
    if hasattr(signal,"SIGTERM"):signal.signal(signal.SIGTERM,interrupted)
    try:
        if sources()!=spec["sources"]:raise RuntimeError("Frozen sources changed")
        from echem.m50t_pack import M50TPack
        from echem.m50t_candidate import MESH
        from echem.engine import StepRejectedError
        config=dict(series=108,parallel=32,modules=9,series_zones=27,parallel_representatives=8,
            series_grouping="guarded_module3",parallel_workers=8,native_batch=True,
            rom_current_predictor=spec["variant"]=="assisted",compile_solver=spec["compile_source"],
            current_seed_policy=spec["prediction_policy"],
            seed=2026,initial_soc_pct=60.,initial_soc_spread_pct=0.,initial_temperature_c=25.,
            initial_temperature_spread_c=0.,bus_resistance_ohm=0.,max_abs_cell_current_a=12.,
            mesh=FAST_MESH if spec["mesh"]=="fast" else MESH)
        tick=time.perf_counter();pack=M50TPack(config,progress=lambda s:print(s,flush=True))
        result["source_parent_construction_wall_seconds"]=time.perf_counter()-tick
        tick=time.perf_counter();pack.step_current(.001,0.,25.)
        result["source_worker_startup_and_actual1ms_preparation_seconds"]=time.perf_counter()-tick
        result["execution_policy"]=pack.execution_policy
        result["initial_physical_checkpoint"]=physical_checkpoint(pack)
        result["initial_physical_checkpoint_sha256"]=digest(result["initial_physical_checkpoint"])
        origin_snapshot=pack.runtime_snapshot();before=digest(physical_checkpoint(pack))
        tick=time.perf_counter()
        warm_state=pack.step_current(1.,40.,25.)
        pack.restore_runtime(origin_snapshot)
        unchanged=digest(physical_checkpoint(pack))==before
        result["full_DFN_worker_warmup"]=dict(wall_seconds=time.perf_counter()-tick,
            method="isolated trial interval then exact accepted-state rollback; workers reset from parent on next request",
            accepted_checkpoint_prefix_unchanged=unchanged,
            predictor_seeded_zones=warm_state.get("current_seeded_zones",warm_state.get("ROM_seeded_zones",0)),
            predictor_worker_seconds=warm_state.get("ROM_predictor_worker_seconds",0.))
        if not unchanged:raise AssertionError("Full-pack warm-up changed accepted prefix")
        result["initial_inventory"]=inventory(pack)
        initial_steps=[e.state["counters"]["accepted_steps"] for e in pack.engines];origin=pack.time_s
        counts=dict(full_DFN_trial_rows=0,worker_reported_counts=True,current_seeded_zones=0,ROM_seeded_zones=0,ROM_baseline_retries=0,
                    ROM_predictor_worker_seconds=0.)
        result["status"]="running";write_json(out/"result.json",result)
        for index,current in enumerate(CURRENTS[:spec["steps"]]):
            retention=1. if index<6 else .9995 if index==6 else .98
            growth=0. if index<7 else .002
            tick=time.perf_counter()
            raw=pack.step_current(1.,current,25.,capacity_retention=retention,extra_resistance_ohm=growth)
            wall=time.perf_counter()-tick
            state=dict(raw,cells=[e.state for e in pack.engines],
                kcl_residual_a=raw["max_kcl_residual_a"],common_voltage_residual_v=raw["max_common_voltage_residual_v"],
                mean_heat_to_boundary_w=raw["mean_heat_to_boundary_w_total"],
                full_dfn_corrector=True,predictor_seed_used=bool(raw.get("current_seeded_zones",raw.get("ROM_seeded_zones",0))),
                predictor_retry_baseline=bool(raw.get("ROM_baseline_retries",0)))
            if any(e.state["counters"]["accepted_steps"]!=n+index+1 for e,n in zip(pack.engines,initial_steps,strict=True)):
                raise AssertionError("Worker predictions/correction committed more than one interval")
            work=dict(full_DFN_trial_rows=raw["preview_integrations"],
                current_seeded_zones=raw.get("current_seeded_zones",raw.get("ROM_seeded_zones",0)),
                ROM_seeded_zones=raw.get("ROM_seeded_zones",0),ROM_baseline_retries=raw.get("ROM_baseline_retries",0),
                ROM_predictor_worker_seconds=raw.get("ROM_predictor_worker_seconds",0.))
            for key,value in work.items():counts[key]+=value
            row=dict(step_index=index+1,elapsed_s=pack.time_s-origin,dt_s=1.,requested_current_a=current,
                requested_capacity_retention=[retention]*len(pack.engines),
                requested_extra_resistance_ohm=(pack.base_extra_resistance_ohm+growth).tolist(),
                state=state,wall_seconds=wall,actual_full_DFN_work=work,physical_checkpoint=physical_checkpoint(pack),
                inventory=inventory(pack),signed_endpoint_energy_j=pack.mean_voltage_v*current,
                material_step_is_synthetic_contract_probe=index>=6)
            result["steps"].append(row);write_json(out/"result.json",result)
        before=digest(physical_checkpoint(pack));rejected=False
        try:pack.step_current(1.,32*12.+1.,25.,capacity_retention=.98,extra_resistance_ohm=.002)
        except (ValueError,StepRejectedError) as error:
            rejected=True;rejection=dict(type=type(error).__name__,message=str(error))
        result["invalid_request_rollback"]=dict(rejected=rejected,error=rejection if rejected else None,
            complete_accepted_checkpoint_unchanged=digest(physical_checkpoint(pack))==before)
        if not rejected or not result["invalid_request_rollback"]["complete_accepted_checkpoint_unchanged"]:
            raise AssertionError("Invalid worker request changed accepted prefix")
        result["timed_full_DFN_work"]=counts
        result["integration_wall_seconds"]=sum(s["wall_seconds"] for s in result["steps"])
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


def compare(reference,assisted):
    a,b=reference["result"],assisted["result"]
    prefix=a["initial_physical_checkpoint_sha256"]==b["initial_physical_checkpoint_sha256"]
    errors={key:0. for key in ("group_voltage_v","cell_voltage_v","cell_current_a","temperature_c","SOC_pp",
        "cell_charge_Ah","cell_discharge_Ah","group_charge_Ah","group_discharge_Ah","boundary_heat_J",
        "weighted_inventory_mol","KCL_A","common_voltage_V","scaled_full_DFN_state")}
    energies=dict(reference_charge_J=0.,assisted_charge_J=0.,reference_discharge_J=0.,assisted_discharge_J=0.)
    import numpy as np
    for sa,sb in zip(a["steps"],b["steps"],strict=True):
        x,y=sa["state"],sb["state"]
        if sa["requested_current_a"]!=sb["requested_current_a"] or sa["requested_capacity_retention"]!=sb["requested_capacity_retention"] or sa["requested_extra_resistance_ohm"]!=sb["requested_extra_resistance_ohm"]:
            raise ValueError("Different physical input sequence")
        def update(name,value):errors[name]=max(errors[name],abs(value))
        update("group_voltage_v",x["pack_voltage_v"]-y["pack_voltage_v"])
        update("group_charge_Ah",x["cumulative_charge_ah"]-y["cumulative_charge_ah"])
        update("group_discharge_Ah",x["cumulative_discharge_ah"]-y["cumulative_discharge_ah"])
        update("boundary_heat_J",x["mean_heat_to_boundary_w"]-y["mean_heat_to_boundary_w"])
        update("weighted_inventory_mol",sa["inventory"]["weighted_group_mol"]-sb["inventory"]["weighted_group_mol"])
        for cx,cy in zip(x["cells"],y["cells"],strict=True):
            for name,key,factor in (("cell_voltage_v","voltage_v",1.),("cell_current_a","cell_current_a",1.),
                ("temperature_c","temperature_c",1.),("SOC_pp","reference_soc",100.)):
                update(name,(cx[key]-cy[key])*factor)
            for name,key in (("cell_charge_Ah","charge_ah"),("cell_discharge_Ah","discharge_ah")):
                update(name,cx["counters"][key]-cy["counters"][key])
        for ca,cb in zip(sa["physical_checkpoint"]["cells"],sb["physical_checkpoint"]["cells"],strict=True):
            va,vb=np.asarray(ca["y"]),np.asarray(cb["y"])
            update("scaled_full_DFN_state",float(np.max(np.abs(va-vb)/np.maximum(np.abs(va),1.))))
        for prefix_,step in (("reference",sa),("assisted",sb)):
            energy=step["signed_endpoint_energy_j"]
            energies[prefix_+"_charge_J"]+=max(-energy,0.);energies[prefix_+"_discharge_J"]+=max(energy,0.)
            update("KCL_A",step["state"]["kcl_residual_a"])
            update("common_voltage_V",step["state"]["common_voltage_residual_v"])
    for kind in ("charge","discharge"):
        errors[kind+"_energy_relative"]=abs(energies["reference_"+kind+"_J"]-energies["assisted_"+kind+"_J"])/max(abs(energies["reference_"+kind+"_J"]),1e-12)
    limits=dict(group_voltage_v=5e-6,cell_voltage_v=5e-6,cell_current_a=.001,temperature_c=.001,SOC_pp=.002,
        cell_charge_Ah=1e-5,cell_discharge_Ah=1e-5,group_charge_Ah=1e-12,group_discharge_Ah=1e-12,
        boundary_heat_J=.0001,weighted_inventory_mol=1e-8,KCL_A=1e-7,common_voltage_V=1e-6,
        charge_energy_relative=1e-5,discharge_energy_relative=1e-5)
    series=a.get("physical_series_groups",1)
    for key in ("group_voltage_v","boundary_heat_J","weighted_inventory_mol"):
        limits[key]*=series
    rollback=all(r["invalid_request_rollback"]["rejected"] and r["invalid_request_rollback"]["complete_accepted_checkpoint_unchanged"] for r in (a,b))
    return dict(screen_passed=prefix and rollback and all(errors[k]<=v for k,v in limits.items()),
        exact_initial_full_DFN_checkpoint_prefix=prefix,all_rejection_rollbacks_exact=rollback,
        errors=errors,engineering_limits=limits,limits_are_external_standard=False,
        full_DFN_corrector_for_every_assisted_step=all(s["state"].get("full_dfn_corrector") for s in b["steps"]),
        physical_online_speedup_including_predictor_and_failed_correctors=a["integration_wall_seconds"]/b["integration_wall_seconds"],
        total_process_speedup=reference["measurement"]["wall_seconds"]/assisted["measurement"]["wall_seconds"],
        timing_caveat="fixed baseline-first order, shared AOT cache and no timing repetitions; primary ratio uses source-warmed physical online work",
        reference_full_DFN_work=a["timed_full_DFN_work"],assisted_full_DFN_work=b["timed_full_DFN_work"],
        predictor_seeded_steps=sum(bool(s["state"].get("predictor_seed_used")) for s in b["steps"]),
        predictor_retry_steps=sum(bool(s["state"].get("predictor_retry_baseline")) for s in b["steps"]),
        integrated_endpoint_energies=energies,
        physical_series_groups=series,
        scope="short held-current virtualpack/group only; every accepted cell state fullDFN, not drivecycle/100cycle validation")


def run_variant(folder,spec,args):
    folder.mkdir();spec=dict(spec,output=str(folder));write_json(folder/"run_spec.json",spec)
    env=os.environ.copy();env.pop("M50T_EXPERIMENTAL_SPMe_BENCHMARK_BACKEND",None)
    env.update({key:"1" for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
        "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")});env["PYTHONUNBUFFERED"]="1"
    options=dict(start_new_session=True) if os.name=="posix" else dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    start=time.perf_counter();deadline=forced=False
    with (folder/"console.log").open("w",encoding="utf-8") as log:
        child=subprocess.Popen([sys.executable,str(SCRIPT),"--child",str(folder/"run_spec.json")],cwd=ROOT,
            env=env,stdout=log,stderr=subprocess.STDOUT,**options);meter=ProcessMeter(child.pid)
        try:
            while child.poll() is None:
                meter.sample();elapsed=time.perf_counter()-start
                if elapsed>=args.max_wall_seconds-10:
                    deadline=True;stop_tree(child)
                    try:child.wait(timeout=max(.1,args.max_wall_seconds-elapsed))
                    except subprocess.TimeoutExpired:forced=True;stop_tree(child,force=True);child.wait(timeout=5.)
                    break
                time.sleep(.1)
        except BaseException:stop_tree(child,force=True);child.wait(timeout=5.);raise
        meter.sample()
    wall=time.perf_counter()-start
    measurement=dict(wall_seconds=wall,returncode=child.returncode,deadline_reached=deadline,
        force_killed=forced,**meter.result(wall));write_json(folder/"host_measurement.json",measurement)
    path=folder/"result.json"
    result=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(status="deadline" if deadline else "failed_before_result")
    return dict(result=result,measurement=measurement)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--child");p.add_argument("--output")
    p.add_argument("--steps",type=int,default=8);p.add_argument("--heterogeneous",action="store_true")
    p.add_argument("--full-pack",action="store_true",help="108S32P,27guardedzones/216fullDFNs,8workers; adaptive or uniform seed policy")
    p.add_argument("--mesh",choices=("fast","reference"),default="fast")
    p.add_argument("--policy",choices=("adaptive","always","uniform"),default="adaptive")
    p.add_argument("--compile-source",choices=("auto","true","false"),default="auto")
    p.add_argument("--compile-rom",choices=("auto","true","false"),default="auto")
    p.add_argument("--predictor-warmup-seconds",type=float,default=10.)
    p.add_argument("--max-wall-seconds",type=float,default=180.)
    args=p.parse_args()
    if args.child:return run_child(args.child)
    if not args.output:p.error("--output required")
    if not 6<=args.steps<=10 or not 20<=args.max_wall_seconds<=180 or not 0<args.predictor_warmup_seconds<=30:
        p.error("steps6..10,wall20..180s pervariant,predictorwarmup0..30s")
    if args.full_pack and (args.heterogeneous or args.policy=="always" or args.compile_rom!="auto"):
        p.error("Fullpack permits adaptive/uniform policies and automatic ROM backend; heterogeneous/always/specificROMcompile are single-group probes")
    folder=Path(args.output).resolve();folder.mkdir(parents=True,exist_ok=False)
    convert={"auto":"auto","true":True,"false":False}
    spec=dict(steps=args.steps,full_pack=args.full_pack,heterogeneous=args.heterogeneous,mesh=args.mesh,
        prediction_policy={"adaptive":"near_zero_expensive","always":"always","uniform":"equal_current_transition"}[args.policy],
        compile_source=convert[args.compile_source],compile_ROM=convert[args.compile_rom],
        predictor_warmup_seconds=args.predictor_warmup_seconds,sources=sources())
    write_json(folder/"protocol.json",dict(spec,currents_a=CURRENTS[:args.steps],dt_s=1.,runtime=runtime_metadata(),
        material_case="step7q=.9995withinseedonlyenvelope; step8q=.98/R+2mOhmoutsidefallback; bothfullDFNcorrected",
        scope=("108S32Pvirtualpack,27guardedseriesarchetypes/216fullDFNs/8workers" if args.full_pack else
               "single32Pgroup, real8measuredcohortrepresentatives")+"; no histories/publicCSV/fullcycles"))
    runs=[]
    for name in ("baseline","assisted"):
        if sources()!=spec["sources"]:raise RuntimeError("Sources changed between fresh variants")
        run=run_variant(folder/name,dict(spec,variant=name),args);runs.append(run)
        print(json.dumps(dict(variant=name,status=run["result"]["status"],integration_s=run["result"].get("integration_wall_seconds"),
            full_DFN_work=run["result"].get("timed_full_DFN_work"))),flush=True)
    complete=all(r["result"]["status"]=="completed" for r in runs)
    assessment=dict(status="completed" if complete else "incomplete",comparison=compare(*runs) if complete else None,
        sources_unchanged=sources()==spec["sources"],runs=[dict(status=r["result"]["status"],measurement=r["measurement"],
            error=r["result"].get("error")) for r in runs])
    write_json(folder/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if complete else 1


if __name__=="__main__":raise SystemExit(main())
