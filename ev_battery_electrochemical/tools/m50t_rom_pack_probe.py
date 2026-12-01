"""Bounded whole-pack local-ROM versus original DFN experiment, never production.

Both branches start at the same actual1ms full-DFN prefix:108S32P,27guarded
series archetypes,216distinct representative states and unchanged1/1/10weights.
ROM runs first without advancing its source; teacher follows from that prefix.
Setup, cold/warm preparation, online calls and diagnostic extraction are
separate. This is6..8simulatedseconds, not a cycle/lifetime/vehicle validation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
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
from m50t_rom_coupling_probe import physical_checkpoint,inventory

FAST_MESH=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
CURRENTS=(40.,-20.,.1,0.,60.,-.2,40.,-20.)
LIMITS=dict(pack_voltage_v=.54,cell_voltage_v=.005,cell_current_a=.02,
    temperature_c=.05,SOC_pp=.01,cell_charge_Ah=1e-5,cell_discharge_Ah=1e-5,
    cell_throughput_Ah=2e-5,pack_charge_Ah=1e-12,pack_discharge_Ah=1e-12,
    pack_throughput_Ah=2e-12,weighted_cell_throughput_Ah=.06912,weighted_lithium_mol=1e-8,
    KCL_A=1e-7,common_voltage_v=1e-6,pack_voltage_reconstruction_v=1e-8,
    absolute_energy_relative=.002)


def digest(value):
    data=json.dumps(json_primitives(value),sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def sources():
    files={SCRIPT,ROOT/"tools/m50t_rom_coupling_probe.py",ROOT/"tools/m50t_benchmark_parallel.py",
           ROOT/"tools/m50t_benchmark_spme.py"}
    for folder,pattern in (("echem","*.py"),("calibration","m50t_*.json"),
                           ("datasets/m50t_parallel/source","*")):
        files.update(p for p in (ROOT/folder).glob(pattern) if p.is_file())
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def protocol(args):
    if args.current_csv:
        path=Path(args.current_csv).resolve()
        with path.open(encoding="utf-8-sig",newline="") as handle:
            reader=csv.DictReader(handle)
            if not {"timestamp_s","current_a"}.issubset(reader.fieldnames or ()):
                raise ValueError("Current trace needs timestamp_s,current_a in pack A")
            selected=[]
            for row in reader:
                selected.append((float(row["timestamp_s"]),float(row["current_a"])))
                if len(selected)==args.steps:break
        if (len(selected)!=args.steps or not all(math.isfinite(v) for row in selected for v in row)
                or any(abs(b[0]-a[0]-1.)>1e-8 for a,b in zip(selected,selected[1:]))):
            raise ValueError("Trace must supply6..8consecutive1Hz pack-current samples; no interpolation")
        provenance=dict(kind="user_supplied_1Hz_current_trace",path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        original_first_timestamp_s=selected[0][0],real_vehicle_provenance_verified=False)
        currents=[row[1] for row in selected]
    else:
        currents=list(CURRENTS[:args.steps]);provenance=dict(kind="synthetic_held_pack_current",
            real_drive_or_speed_profile=False)
    if any(abs(current)>80. for current in currents):
        raise ValueError("This short anchored-ROM probe is limited to|packI|<=80A")
    return dict(currents_a=currents,dt_s=1.,ambient_c=25.,input_provenance=provenance,
        steps=args.steps,backend=args.backend,workers=args.workers,order=16,
        compile_source={"auto":"auto","true":True,"false":False}[args.compile_source],
        limits=LIMITS,limits_are_external_standard=False,
        scope="short whole-pack ROM approximation versus original fullDFN; not100cycles/realvehicle validation")


def observed(pack,state,*,kind,mapping,parallel,bus_resistance,initial=False):
    """Diagnostic extraction is outside timed step calls on both branches."""
    import numpy as np
    cells=state["cells"]
    if len(cells)!=216 or len(mapping)!=216:raise ValueError("Probe must retain216distinct rows")
    voltage=np.array([c["voltage_v"] for c in cells],float)
    current=np.array([c["current_a"] for c in cells],float)
    temperature=np.array([c["temperature_c"] for c in cells],float)
    soc=np.array([c["soc_pct"] for c in cells],float)
    diagnostics=dict(getattr(pack,"last_step_diagnostics",{}));diagnostics.update(state)
    if kind=="original_full_DFN":
        rowstates=[e.state for e in pack.engines]
        lithium=np.array(inventory(pack)["per_representative_mol"])
        counters={key:np.array([s["counters"][key] for s in rowstates],float)
                  for key in ("charge_ah","discharge_ah","throughput_ah","net_discharge_ah")}
    else:
        batch=pack.batch.state;lithium=np.asarray(batch["lithium_inventory_mol"],float)
        counters={key:np.asarray(batch["counters"][key],float) for key in
                  ("charge_ah","discharge_ah","throughput_ah","net_discharge_ah")}
    physical=np.array([m["represented_physical_cells"] for m in mapping],float)
    weights=np.array([m["parallel_multiplicity"] for m in mapping],float)
    ids=np.array([m["zone_id"] for m in mapping],int)
    kcl=max(abs(float(weights[ids==zone]@current[ids==zone])-state["pack_current_a"])
            for zone in set(ids))
    spread=max(float(np.ptp(voltage[ids==zone])) for zone in set(ids))
    reconstructed=float(physical@voltage/parallel-state["pack_current_a"]*bus_resistance)
    if not initial and any(key not in diagnostics for key in ("max_kcl_residual_a",
        "max_common_voltage_residual_v","mean_heat_to_boundary_w_total")):
        raise ValueError("Accepted step omitted required circuit/heat diagnostics")
    result=dict(runtime_model=kind,time_s=state["time_s"],pack_voltage_v=state["pack_voltage_v"],
        pack_current_a=state["pack_current_a"],soc_reference_pct=state["soc_reference_pct"],
        pack_charge_Ah=state["cumulative_charge_ah"],pack_discharge_Ah=state["cumulative_discharge_ah"],
        pack_throughput_Ah=state["cumulative_charge_ah"]+state["cumulative_discharge_ah"],
        cell_voltage_v=voltage,cell_current_a=current,temperature_c=temperature,cell_SOC_pct=soc,
        counters=counters,per_representative_lithium_mol=lithium,weighted_lithium_mol=float(physical@lithium),
        weighted_cell_throughput_Ah=float(physical@counters["throughput_ah"]),
        reconstructed_pack_voltage_v=reconstructed,
        pack_voltage_reconstruction_error_v=abs(reconstructed-state["pack_voltage_v"]),
        direct_KCL_A=kcl,direct_common_voltage_v=spread,
        reported_KCL_A=diagnostics.get("max_kcl_residual_a",kcl),
        reported_common_voltage_v=diagnostics.get("max_common_voltage_residual_v",spread),
        mean_heat_to_boundary_w_total=diagnostics.get("mean_heat_to_boundary_w_total",0.),
        initial_state_has_no_ROM_interval_heat=initial and kind!="original_full_DFN")
    arrays=(voltage,current,temperature,soc,lithium,*counters.values())
    if any(a.shape!=(216,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Missing, nonfinite or wrong-sized per-row observations")
    return json_primitives(result)


def restart_and_rejection(rom):
    """Only the isolated experimental ROM is advanced, restored and replayed."""
    import numpy as np
    saved=rom.checkpoint();before=digest(saved);rejected=[]
    for name,call in (
        ("invalid_pack_current",lambda:rom.step(1.,385.,25.)),
        ("invalid_interval",lambda:rom.step(-1.,.1,25.))):
        try:call()
        except (ValueError,RuntimeError):rejected.append(name)
        else:raise AssertionError("Invalid ROM request was accepted: "+name)
        if digest(rom.checkpoint())!=before:raise AssertionError("Rejected whole-pack ROM advanced accepted state")
    batch=rom.batch;rowcurrents=np.asarray(batch.state["cell_current_a"],float).copy()
    rowcurrents[-1]=float(batch._domain_current_max_a[-1])+1.
    try:batch.preview_step(1.,rowcurrents,25.,capacity_retention=batch._anchor_retention,
                           extra_resistance_ohm=batch._anchor_extra_r)
    except (ValueError,RuntimeError):rejected.append("one_row_preview_outside_domain")
    else:raise AssertionError("An out-of-domain representative preview was accepted")
    if digest(rom.checkpoint())!=before:raise AssertionError("One rejected row changed another accepted row")
    rom.restore_checkpoint(saved)
    if digest(rom.checkpoint())!=before:raise AssertionError("Checkpoint round-trip changed accepted ROM state")
    first=rom.step(1.,.1,25.);first_checkpoint=rom.checkpoint()
    rom.restore_checkpoint(saved);second=rom.step(1.,.1,25.)
    # Step timing/kernel diagnostics may differ; compare accepted battery data.
    for field in ("time_s","pack_voltage_v","pack_current_a","soc_reference_pct",
                  "cumulative_charge_ah","cumulative_discharge_ah"):
        if not math.isclose(first[field],second[field],rel_tol=0,abs_tol=1e-10):
            raise AssertionError("Restart replay differs: "+field)
    def accepted_payload(checkpoint):
        saved=copy.deepcopy(checkpoint);saved.pop("payload_sha256",None)
        # Wall timing is execution provenance, not a reproducible battery state.
        saved["state"]["diagnostics"].pop("solve_seconds",None)
        return saved
    if digest(accepted_payload(first_checkpoint))!=digest(accepted_payload(rom.checkpoint())):
        raise AssertionError("Restart replay differs in accepted checkpoint, not only observations")
    rom.restore_checkpoint(saved)
    return dict(rejected_requests=rejected,complete_checkpoint_unchanged_after_each_rejection=True,
                exact_checkpoint_roundtrip=True,exact_accepted_checkpoint_replay_excluding_wall_timing=True,
                final_standard_protocol_state_restored=digest(rom.checkpoint())==before)


def compare(reference,approximate,limits):
    import numpy as np
    if len(reference)!=len(approximate):raise AssertionError("Different sample counts")
    errors={key:0. for key in limits};reference_energy=rom_energy=0.
    heat_reference=heat_rom=0.
    for left,right in zip(reference,approximate,strict=True):
        if (left["dt_s"],left["requested_current_a"])!=(right["dt_s"],right["requested_current_a"]):
            raise AssertionError("Different physical current sequences")
        a,b=left["observations"],right["observations"]
        for name in ("pack_voltage_v","pack_charge_Ah","pack_discharge_Ah","pack_throughput_Ah",
                     "weighted_cell_throughput_Ah","weighted_lithium_mol"):
            errors[name]=max(errors[name],abs(a[name]-b[name]))
        for name,key in (("cell_voltage_v","cell_voltage_v"),("cell_current_a","cell_current_a"),
                         ("temperature_c","temperature_c"),("SOC_pp","cell_SOC_pct")):
            errors[name]=max(errors[name],float(np.max(np.abs(np.array(a[key])-np.array(b[key])))))
        for name,key in (("cell_charge_Ah","charge_ah"),("cell_discharge_Ah","discharge_ah"),
                         ("cell_throughput_Ah","throughput_ah")):
            errors[name]=max(errors[name],float(np.max(np.abs(np.array(a["counters"][key])-np.array(b["counters"][key])))))
        for obs in (a,b):
            errors["KCL_A"]=max(errors["KCL_A"],obs["direct_KCL_A"],abs(obs["reported_KCL_A"]))
            errors["common_voltage_v"]=max(errors["common_voltage_v"],obs["direct_common_voltage_v"],abs(obs["reported_common_voltage_v"]))
            errors["pack_voltage_reconstruction_v"]=max(errors["pack_voltage_reconstruction_v"],obs["pack_voltage_reconstruction_error_v"])
        reference_energy+=abs(a["pack_voltage_v"]*left["requested_current_a"]*left["dt_s"])
        rom_energy+=abs(b["pack_voltage_v"]*right["requested_current_a"]*right["dt_s"])
        heat_reference+=a["mean_heat_to_boundary_w_total"]*left["dt_s"]
        heat_rom+=b["mean_heat_to_boundary_w_total"]*right["dt_s"]
    errors["absolute_energy_relative"]=abs(reference_energy-rom_energy)/max(reference_energy,1e-12)
    return dict(screen_passed=all(errors[k]<=limit for k,limit in limits.items()),errors=errors,
        passed_except_lithium_inventory_screen=all(errors[k]<=limit for k,limit in limits.items()
                                                  if k!="weighted_lithium_mol"),
        lithium_inventory_screen_passed=errors["weighted_lithium_mol"]<=limits["weighted_lithium_mol"],
        partial_screen_is_not_full_approval=True,
        engineering_limits=limits,limits_are_external_standard=False,
        absolute_charge_plus_discharge_endpoint_energy_J=dict(full_DFN=reference_energy,ROM=rom_energy),
        total_boundary_heat_J=dict(full_DFN=heat_reference,ROM=heat_rom),
        heat_error_J=abs(heat_reference-heat_rom),
        scope="short pack approximation screen; no long-horizon/ageing/real-vehicle accuracy claim")


def lithium_inventory_audit(initial_DFN,initial_ROM,DFN_steps,ROM_steps):
    """Attribute each model's own-prefix drift; never modify a pass threshold."""
    import numpy as np
    left=np.asarray(initial_DFN["per_representative_lithium_mol"],float)
    right=np.asarray(initial_ROM["per_representative_lithium_mol"],float)
    if left.shape!=right.shape or left.ndim!=1 or not len(left):
        raise ValueError("Li audit requires matching nonempty per-row initial inventories")

    def relative(value,initial):
        return float(value/abs(initial)) if initial else (0. if not value else None)

    def trajectory(initial,steps):
        start=np.asarray(initial["per_representative_lithium_mol"],float)
        weighted=float(initial["weighted_lithium_mol"])
        records=[]
        for row in steps:
            obs=row["observations"]
            values=np.asarray(obs["per_representative_lithium_mol"],float)
            if values.shape!=start.shape or not np.isfinite(values).all():
                raise ValueError("Li audit row count or finite-state contract differs")
            drift=values-start;absolute=np.abs(drift);index=int(absolute.argmax())
            rel=np.divide(absolute,np.abs(start),out=np.zeros_like(start),where=start!=0)
            undefined=bool(np.any((start==0)&(absolute!=0)))
            rel_index=int(rel.argmax())
            delta=float(obs["weighted_lithium_mol"]-weighted)
            records.append(dict(step=row["step"],time_s=obs["time_s"],requested_current_a=row["requested_current_a"],
                weighted_drift_from_own_prefix_mol=delta,
                weighted_relative_drift_from_own_prefix=relative(delta,weighted),
                max_abs_per_row_drift_from_own_prefix_mol=float(absolute[index]),
                worst_absolute_engine_1based=index+1,
                max_abs_per_row_relative_drift_from_own_prefix=None if undefined else float(rel[rel_index]),
                worst_relative_engine_1based=None if undefined else rel_index+1))
        worst_weighted=max(records,key=lambda r:abs(r["weighted_drift_from_own_prefix_mol"]),default=None)
        worst_row=max(records,key=lambda r:r["max_abs_per_row_drift_from_own_prefix_mol"],default=None)
        relatives=[r["max_abs_per_row_relative_drift_from_own_prefix"] for r in records]
        return dict(initial_weighted_lithium_mol=weighted,
            initial_per_row_lithium_min_mol=float(start.min()),initial_per_row_lithium_max_mol=float(start.max()),
            initial_per_row_lithium_sha256=digest(start.tolist()),steps=records,
            max_abs_weighted_drift_from_own_prefix_mol=0. if worst_weighted is None else abs(worst_weighted["weighted_drift_from_own_prefix_mol"]),
            max_abs_weighted_relative_drift_from_own_prefix=None if worst_weighted is None else
                relative(abs(worst_weighted["weighted_drift_from_own_prefix_mol"]),weighted),
            worst_weighted_step=None if worst_weighted is None else worst_weighted["step"],
            max_abs_per_row_drift_from_own_prefix_mol=0. if worst_row is None else worst_row["max_abs_per_row_drift_from_own_prefix_mol"],
            worst_per_row_step=None if worst_row is None else worst_row["step"],
            worst_per_row_engine_1based=None if worst_row is None else worst_row["worst_absolute_engine_1based"],
            max_abs_per_row_relative_drift_from_own_prefix=None if any(v is None for v in relatives) else max(relatives,default=0.))

    initial_weighted_difference=float(initial_ROM["weighted_lithium_mol"]-initial_DFN["weighted_lithium_mol"])
    return dict(quantity="original_model_Total_lithium_mol; physical_series_and_parallel_multiplicities_applied_once",
        fixed_anchored_q_R_no_native_SEI_or_plating=True,
        initial_ROM_minus_DFN_weighted_mol=initial_weighted_difference,
        initial_abs_weighted_relative_difference=relative(abs(initial_weighted_difference),initial_DFN["weighted_lithium_mol"]),
        initial_max_abs_per_row_ROM_minus_DFN_mol=float(np.max(np.abs(right-left))),
        original_full_DFN=trajectory(initial_DFN,DFN_steps),local_batched_ROM=trajectory(initial_ROM,ROM_steps),
        same_number_of_recorded_steps=len(DFN_steps)==len(ROM_steps),
        cross_model_absolute_screen_unchanged=True,
        source_semidiscrete_conservation_investigation="external_pending; trajectories_do_not_establish_the_cause",
        interpretation="Relative quantities attribute drift only; they do not justify relaxing the unchanged absolute gate or approve accuracy")


def child(folder):
    spec=json.loads((folder/"protocol.json").read_text(encoding="utf-8"));started=time.perf_counter()
    result=dict(status="starting",scope=spec["scope"],backend=spec["backend"],ROM_steps=[],DFN_steps=[],
        independently_integrated_DFN_rows_in_ROM=0,independent_ROM_rows=216,
        physical_cells=3456,series_archetypes=27,series_weights_per_module=[1,1,10],
        fixed_boundary_temperature_c=25.,thermal_scope="cell_lumped_temperatures_and_weighted_boundary_heat_only",
        outer_cooling_or_9node_thermal_jig_or_vehicle_load_simulated=False,
        material_scope="fixed_actual_DFN_anchor_q_and_contact_R; no_ageing_updates",
        production_history_or_CSV_written=False,source_accepted_DFN_state_owner="original_source_pack")
    source=None;write_json(folder/"result.json",result)
    def interrupt(signum,frame):raise TimeoutError("Whole-pack ROM probe reached bounded stop")
    signal.signal(signal.SIGINT,interrupt)
    if hasattr(signal,"SIGTERM"):signal.signal(signal.SIGTERM,interrupt)
    try:
        if sources()!=spec["sources"]:raise RuntimeError("Frozen sources changed before experiment")
        from echem.m50t_pack import M50TPack
        from echem.m50t_rom_pack import BatchedROMPack
        configuration=dict(series=108,parallel=32,modules=9,series_zones=27,parallel_representatives=8,
            series_grouping="guarded_module3",parallel_workers=spec["workers"],native_batch=True,
            rom_current_predictor=True,current_seed_policy="equal_current_transition",
            compile_solver=spec["compile_source"],seed=2026,initial_soc_pct=60.,
            initial_soc_spread_pct=0.,initial_temperature_c=25.,initial_temperature_spread_c=0.,
            bus_resistance_ohm=0.,max_abs_cell_current_a=12.,mesh=FAST_MESH)
        tick=time.perf_counter();source=M50TPack(configuration,progress=lambda s:print(s,flush=True))
        result["source_parent_build_seconds"]=time.perf_counter()-tick
        tick=time.perf_counter();source.step_current(.001,0.,25.)
        result["source_worker_startup_and_actual1ms_preparation_seconds"]=time.perf_counter()-tick
        result["source_execution_policy"]=source.execution_policy
        prefix=digest(physical_checkpoint(source));source_origin=source.runtime_snapshot()
        result["same_actual_full_DFN_prefix_sha256"]=prefix
        write_json(folder/"source_initial_checkpoint.json",source.checkpoint())
        tick=time.perf_counter();rom=BatchedROMPack.from_pack(source,backend=spec["backend"],order=spec["order"])
        result["ROM_from_source_build_seconds"]=time.perf_counter()-tick
        if digest(physical_checkpoint(source))!=prefix:raise AssertionError("ROM construction changed accepted full DFN state")
        result["from_pack_source_unchanged"]=True
        result["ROM_identity"]=copy.deepcopy(rom.batch.identity)
        result["ROM_build_statistics"]=copy.deepcopy(rom.build_statistics)
        rom_prefix=rom.checkpoint();rom_origin=rom.runtime_snapshot()
        mapping=copy.deepcopy(source.mapping);parallel=source.parallel;bus=source.bus_resistance_ohm
        result["initial_ROM_observations"]=observed(rom,rom.state,kind="local_batched_ROM",
            mapping=mapping,parallel=parallel,bus_resistance=bus,initial=True)
        result["initial_DFN_observations"]=observed(source,source.state,kind="original_full_DFN",
            mapping=mapping,parallel=parallel,bus_resistance=bus,initial=True)
        # Warm both actual call paths then roll back every accepted state. Work
        # caches are intentionally retained but are not battery history.
        tick=time.perf_counter();rom.step(1.,40.,25.);rom.restore_runtime(rom_origin)
        result["ROM_first_step_compile_and_warmup_seconds"]=time.perf_counter()-tick
        if digest(rom.checkpoint())!=digest(rom_prefix):raise AssertionError("ROM warmup rollback changed accepted prefix")
        tick=time.perf_counter();source.step_current(1.,40.,25.);source.restore_runtime(source_origin)
        result["DFN_first_step_and_worker_warmup_seconds"]=time.perf_counter()-tick
        if digest(physical_checkpoint(source))!=prefix:raise AssertionError("DFN warmup rollback changed accepted prefix")
        result["warmup_both_accepted_prefixes_unchanged"]=True
        result["status"]="running";write_json(folder/"result.json",result)
        for kind,pack,method,key in (("local_batched_ROM",rom,rom.step,"ROM_steps"),
                                     ("original_full_DFN",source,source.step_current,"DFN_steps")):
            for index,current in enumerate(spec["currents_a"]):
                tick=time.perf_counter();state=method(spec["dt_s"],current,spec["ambient_c"])
                online=time.perf_counter()-tick;tick=time.perf_counter()
                obs=observed(pack,state,kind=kind,mapping=mapping,parallel=parallel,bus_resistance=bus)
                row=dict(step=index+1,dt_s=spec["dt_s"],requested_current_a=current,
                         online_wall_seconds=online,diagnostic_extraction_seconds=time.perf_counter()-tick,observations=obs)
                result[key].append(row);write_json(folder/"result.json",result)
            if kind=="local_batched_ROM":
                if digest(physical_checkpoint(source))!=prefix:raise AssertionError("ROM execution advanced its full DFN source")
                result["ROM_execution_source_unchanged"]=True
                tick=time.perf_counter();result["ROM_rejection_and_restart"]=restart_and_rejection(rom)
                result["ROM_contract_check_seconds"]=time.perf_counter()-tick
                write_json(folder/"ROM_final_checkpoint.json",rom.checkpoint())
        before=digest(physical_checkpoint(source))
        try:source.step_current(1.,385.,25.)
        except (ValueError,RuntimeError):pass
        else:raise AssertionError("Invalid DFN pack request was accepted")
        if digest(physical_checkpoint(source))!=before:raise AssertionError("Rejected DFN request changed full accepted prefix")
        result["DFN_invalid_request_checkpoint_unchanged"]=True
        write_json(folder/"DFN_final_checkpoint.json",source.checkpoint())
        result["comparison"]=compare(result["DFN_steps"],result["ROM_steps"],spec["limits"])
        result["lithium_inventory_audit"]=lithium_inventory_audit(result["initial_DFN_observations"],
            result["initial_ROM_observations"],result["DFN_steps"],result["ROM_steps"])
        a=sum(r["online_wall_seconds"] for r in result["DFN_steps"])
        b=sum(r["online_wall_seconds"] for r in result["ROM_steps"])
        result["timing"]=dict(full_DFN_online_seconds=a,ROM_online_seconds=b,measured_online_speedup=a/b,
            includes_27_weighted_circuits_cell_lumped_observations_weighted_heat_and_commit=True,
            outer_cooling_or_9node_thermal_jig_or_vehicle_load_included=False,
            excludes_build_warmup_diagnostic_extraction_checkpoint_IO=True,
            fixed_ROM_first_order_no_repeated_timing=True,not_a_100_cycle_ETA=True)
        result["status"]="completed"
    except BaseException as error:
        result["status"]="deadline" if isinstance(error,TimeoutError) else "failed"
        result["error"]=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    finally:
        if source is not None:
            try:source.close(terminate=result["status"]!="completed")
            except BaseException as error:result.update(status="failed",close_error=str(error))
        result["whole_child_seconds"]=time.perf_counter()-started
        result["sources_unchanged"]=sources()==spec["sources"]
        if not result["sources_unchanged"]:result["status"]="source_changed"
        write_json(folder/"result.json",result)
    return 0 if result["status"]=="completed" and result.get("comparison",{}).get("screen_passed") else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True);parser.add_argument("--backend",choices=("casadi","jax_cpu"),default="casadi")
    parser.add_argument("--steps",type=int,default=6);parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--compile-source",choices=("auto","true","false"),default="auto")
    parser.add_argument("--current-csv");parser.add_argument("--max-wall-seconds",type=float,default=180.)
    parser.add_argument("--plan-only",action="store_true");parser.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args();folder=Path(args.output).resolve()
    if args.child:return child(folder)
    if not 6<=args.steps<=8 or not 1<=args.workers<=8 or not 20<=args.max_wall_seconds<=180:
        parser.error("steps6..8,workers1..8,wholechildwall20..180s")
    spec=protocol(args);spec.update(sources=sources(),runtime=runtime_metadata())
    spec["runtime"]["optional_packages"]={}
    for name in ("jax","jaxlib"):
        try:spec["runtime"]["optional_packages"][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:spec["runtime"]["optional_packages"][name]=None
    folder.mkdir(parents=True,exist_ok=False);write_json(folder/"protocol.json",spec)
    if args.plan_only:return 0
    env=os.environ.copy();env.pop("M50T_EXPERIMENTAL_SPMe_BENCHMARK_BACKEND",None)
    env.update({name:"1" for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
        "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")});env["PYTHONUNBUFFERED"]="1"
    options=dict(start_new_session=True) if os.name=="posix" else dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    began=time.perf_counter();deadline=forced=False
    with (folder/"console.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,str(SCRIPT),"--child","--output",str(folder)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,**options);meter=ProcessMeter(process.pid)
        try:
            while process.poll() is None:
                meter.sample();elapsed=time.perf_counter()-began
                if elapsed>=args.max_wall_seconds-8:
                    deadline=True;stop_tree(process)
                    try:process.wait(timeout=max(.1,args.max_wall_seconds-elapsed))
                    except subprocess.TimeoutExpired:forced=True;stop_tree(process,force=True);process.wait(timeout=5)
                    break
                time.sleep(.1)
        except BaseException:stop_tree(process,force=True);process.wait(timeout=5);raise
        meter.sample()
    elapsed=time.perf_counter()-began
    measurement=dict(wall_seconds=elapsed,returncode=process.returncode,deadline_reached=deadline,
        force_killed=forced,**meter.result(elapsed));write_json(folder/"host_measurement.json",measurement)
    path=folder/"result.json";result=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    summary=dict(status=result.get("status","failed_before_result"),comparison=result.get("comparison"),
        timing=result.get("timing"),measurement=measurement,gpu_executed=False,
        production_changed=False,history_or_CSV_written=False)
    write_json(folder/"assessment.json",summary)
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False))
    return process.returncode or (0 if summary["status"]=="completed" else 1)


if __name__=="__main__":raise SystemExit(main())
