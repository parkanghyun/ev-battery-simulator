"""Bounded batch-vs-individual LOCAL-ROM experiment; no production pack use.

Default8 rows, optionally32/216, each with distinct capacity/retention/contact-R
anchors and six1s mixed current commands. Source-DFN tiny anchor solves/builds,
ROM builds, transition-cache builds and online timings are reported separately.
Passing proves batching equivalence to the same ROM, not DFN/vehicle accuracy.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from m50t_benchmark_parallel import ProcessMeter,stop_tree,write_json

FAST_MESH=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
BASE_CURRENTS=(.5,-1.5,2.,0.,-.75,1.25)


def sources():
    files={SCRIPT,ROOT/"tools/m50t_benchmark_parallel.py"}
    files.update((ROOT/"echem").glob("*.py"));files.update((ROOT/"calibration").glob("m50t_*.json"))
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def maximum_error(batch,references,heat,reference_heat):
    import numpy as np
    fields=("time_s","cell_current_a","voltage_v","temperature_c","reference_soc",
        "electrolyte_concentration_min_mol_m3","electrolyte_concentration_max_mol_m3",
        "lithium_inventory_mol","lithium_inventory_residual_mol","negative_lithium_inventory_mol",
        "positive_lithium_inventory_mol","electrolyte_lithium_inventory_mol")
    errors={name:float(np.max(np.abs(batch[name]-np.array([state[name] for state in references])))) for name in fields}
    for name,values in batch["counters"].items():
        errors["counter_"+name]=float(np.max(np.abs(values-np.array([state["counters"][name] for state in references]))))
    errors["mean_heat_to_boundary_w"]=float(np.max(np.abs(heat-reference_heat)))
    if bool(np.all(batch["electrode_SOC_available"])):
        errors["soc_electrode_reference"]=float(np.max(np.abs(batch["soc_electrode_reference"]-
            np.array([state["soc_electrode_reference"] for state in references]))))
    return errors


def child(folder):
    spec=json.loads((folder/"protocol.json").read_text(encoding="utf-8"));began=time.perf_counter()
    result=dict(status="starting",rows=[],scope=spec["scope"],teacher_online_comparison_executed=spec["teacher"],
        source_DFN_anchor_rows=spec["cells"])
    teachers=[]
    try:
        if sources()!=spec["sources"]:raise RuntimeError("Frozen sources changed before experiment")
        import numpy as np
        from echem.m50t_calibrated import build_calibrated_candidate
        from echem.m50t_candidate import OPTIONS
        from echem.shared_engine import SharedDFNTemplate
        from echem.m50t_rom import LocalDFNROM,ROMDomainError,zoh_transition
        from echem.m50t_rom_batch import BatchedLocalDFNROM,batch_zoh_transition
        from echem.m50t_execution import resolve_compile_policy,activate_compile_policy,verify_template_backend
        from echem.checkpoint import content_hash
        count=spec["cells"]
        capacities=np.linspace(.99,1.01,count);retentions=np.linspace(1.,.99,count)
        resistances=np.linspace(0.,.0005,count);offsets=np.linspace(-.1,.1,count)
        result["row_inputs"]=dict(capacity_scale=capacities.tolist(),anchor_retention=retentions.tolist(),
            anchor_extra_resistance_ohm=resistances.tolist(),current_offsets_a=offsets.tolist())
        start=time.perf_counter();parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
        compile_source={"vm":False,"native":True,"auto":"auto"}[spec["compile_source"]]
        policy=resolve_compile_policy(compile_source);activate_compile_policy(policy)
        template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=FAST_MESH,
            empirical_aging=True,initial_soc=.6,initial_temperature_c=25.,
            solver_settings={"options":{"num_threads":1,"compile":policy["compile_solver"]}})
        result["source_backend"]=verify_template_backend(template,policy)
        result["source_template_build_seconds"]=time.perf_counter()-start
        start=time.perf_counter()
        for scale,q,r in zip(capacities,retentions,resistances):
            cell=template.create_cell(capacity_scale=float(scale))
            # Establish each material input in an actual accepted DFN state;
            # never edit a saved source input to pretend it was anchored.
            cell.step(.001,0.,25.,capacity_retention=float(q),extra_resistance_ohm=float(r))
            teachers.append(cell)
        result["source_rows_and_actual1ms_anchors_seconds"]=time.perf_counter()-start
        start=time.perf_counter();online={"vm":False,"native":True,"auto":"auto"}[spec["compile_online"]]
        roms=[LocalDFNROM.from_cell(cell,order=spec["order"],compile_online=online) for cell in teachers]
        result["individual_ROM_build_seconds"]=time.perf_counter()-start
        before=[content_hash(rom.checkpoint()) for rom in roms]
        start=time.perf_counter();batch=BatchedLocalDFNROM(roms)
        result["batch_validation_map_build_seconds"]=time.perf_counter()-start
        if before!=[content_hash(rom.checkpoint()) for rom in roms]:raise AssertionError("Batch construction changed a source ROM")
        result["identity"]=batch.identity
        initial=maximum_error(batch.state,[rom.state for rom in roms],np.zeros(count),np.zeros(count))
        result["initial_state_errors"]=initial
        # Cache construction is separated equally on both paths, not hidden in
        # an integration-speed ratio. Input-forcing caches remain initially cold.
        start=time.perf_counter();batch._transitions[1.]=batch_zoh_transition(batch._a,1.)
        result["batch_transition_cache_build_seconds"]=time.perf_counter()-start
        start=time.perf_counter()
        for rom in roms:rom._transitions[1.]=zoh_transition(rom._a,1.)
        result["individual_transition_cache_build_seconds"]=time.perf_counter()-start
        individual_total=batch_total=teacher_total=0.
        for index,base in enumerate(BASE_CURRENTS):
            currents=base+offsets;reference=[];reference_heat=[]
            start=time.perf_counter()
            for rom,current,q,r in zip(roms,currents,retentions,resistances):
                candidate=rom.preview_step(1.,float(current),25.,capacity_retention=float(q),extra_resistance_ohm=float(r))
                reference_heat.append(candidate["mean_heat_to_boundary_w"])
                reference.append(rom.commit_preview(candidate))
            individual_s=time.perf_counter()-start;individual_total+=individual_s
            start=time.perf_counter()
            candidate=batch.preview_step(1.,currents,25.,capacity_retention=retentions,extra_resistance_ohm=resistances)
            heat=candidate["mean_heat_to_boundary_w"].copy();state=batch.commit_preview(candidate)
            batch_s=time.perf_counter()-start;batch_total+=batch_s
            errors=maximum_error(state,reference,heat,np.array(reference_heat))
            errors["latent_state"]=float(np.max(np.abs(batch._z-np.stack([rom._z for rom in roms]))))
            row=dict(step=index+1,dt_s=1.,base_current_a=base,individual_seconds=individual_s,batch_seconds=batch_s,
                max_errors=errors,minimum_voltage_v=float(state["voltage_v"].min()),maximum_voltage_v=float(state["voltage_v"].max()),
                per_row_voltage_v=state["voltage_v"].tolist(),per_row_current_a=state["cell_current_a"].tolist(),
                kernel_statistics=batch.last_kernel_statistics)
            if spec["teacher"]:
                start=time.perf_counter()
                teacher_states=[cell.step(1.,float(current),25.,capacity_retention=float(q),extra_resistance_ohm=float(r))
                    for cell,current,q,r in zip(teachers,currents,retentions,resistances)]
                teacher_s=time.perf_counter()-start;teacher_total+=teacher_s
                row["optional_teacher_seconds"]=teacher_s
                row["optional_teacher_voltage_max_error_v"]=float(np.max(np.abs(state["voltage_v"]-np.array([value["voltage_v"] for value in teacher_states]))))
            result["rows"].append(row);result["status"]="running";write_json(folder/"result.json",result)
        full=batch.reconstruct_full_states();ref_full=np.stack([rom.reconstruct_full_state() for rom in roms])
        result["final_reconstructed_source_state_max_abs_error"]=float(np.max(np.abs(full-ref_full)))
        result["distinct_latent_states_retained"]=bool(np.max(np.ptp(batch._z,axis=0))>1e-12)
        saved=batch.checkpoint();hash_before=content_hash(saved)
        rejected=[]
        for name in ("one_row_current","one_row_retention","one_row_contact_R"):
            current=offsets.copy();q=retentions.copy();r=resistances.copy()
            if name=="one_row_current":current[-1]=4.
            elif name=="one_row_retention":q[-1]-=.001
            else:r[-1]+=.001
            try:batch.step(1.,current,25.,capacity_retention=q,extra_resistance_ohm=r)
            except ROMDomainError:rejected.append(name)
            else:raise AssertionError("Out-of-domain row was accepted: "+name)
            if content_hash(batch.checkpoint())!=hash_before:raise AssertionError("Rejected batch advanced another row")
        candidate=batch.preview_step(1.,offsets,25.,capacity_retention=retentions,extra_resistance_ohm=resistances)
        candidate["z"][0,0]+=1e-12
        try:batch.commit_preview(candidate)
        except ValueError:pass
        else:raise AssertionError("Modified latent-state trial accepted")
        if content_hash(batch.checkpoint())!=hash_before:raise AssertionError("Tampered trial changed accepted rows")
        batch.restore_checkpoint(saved)
        result["transaction_checks"]=dict(all_row_atomic_rejections=rejected,modified_candidate_rejected=True,
            exact_checkpoint_restart=content_hash(batch.checkpoint())==hash_before)
        write_json(folder/"private/batch_ROM_checkpoint.json",batch.checkpoint())
        result["max_errors"]={name:max([initial.get(name,0.)]+[row["max_errors"].get(name,0.) for row in result["rows"]])
            for name in result["rows"][0]["max_errors"]}
        limits={name:(1e-7 if name.startswith("electrolyte_concentration") else 1e-9) for name in result["max_errors"]}
        result["equivalence_screen"]=dict(limits=limits,
            reconstructed_full_state_abs_limit=1e-7,
            passed=all(result["max_errors"][name]<=bound for name,bound in limits.items()) and result["final_reconstructed_source_state_max_abs_error"]<=1e-7,
            scope="Numericalbatch equivalence to sameindividualROMs only; not sourceDFN/vehicle accuracy")
        result.update(individual_online_seconds=individual_total,batch_online_seconds=batch_total,
            measured_online_speedup=individual_total/batch_total,teacher_online_seconds=teacher_total,
            online_timing_includes_inputforcing_cache_misses=True,
            local_ROM_rows=count,teacher_online_DFN_rows=count if spec["teacher"] else 0,
            optional_teacher_to_batch_online_speedup=teacher_total/batch_total if spec["teacher"] else None,
            full_DFN_teacher_accuracy_approved=False,production_default_changed=False)
        result["status"]="batch_matches_individual_ROM" if result["equivalence_screen"]["passed"] else "batch_mismatch"
    except BaseException as error:
        result.update(status="failed",error=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    finally:
        for cell in teachers:
            close=getattr(cell,"close",None)
            if close:close()
        result["whole_child_seconds"]=time.perf_counter()-began
        result["sources_unchanged"]=sources()==spec["sources"]
        write_json(folder/"result.json",result)
    return 0 if result["status"]=="batch_matches_individual_ROM" and result["sources_unchanged"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output")
    parser.add_argument("--cells",type=int,choices=(8,32,216),default=8)
    parser.add_argument("--order",type=int,default=16)
    parser.add_argument("--compile-source",choices=("vm","native","auto"),default="auto")
    parser.add_argument("--compile-online",choices=("vm","native","auto"),default="vm")
    parser.add_argument("--teacher",action="store_true",help="Also run realDFN rows through all6 intervals; comparison remains localonly")
    parser.add_argument("--max-wall-seconds",type=float,default=180.)
    parser.add_argument("--plan-only",action="store_true");parser.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.child:
        if not args.output:parser.error("Child needs output")
        return child(Path(args.output).resolve())
    if not math.isfinite(args.max_wall_seconds) or not 1<=args.max_wall_seconds<=180:parser.error("Budget mustbe1..180seconds")
    spec=dict(cells=args.cells,order=args.order,compile_source=args.compile_source,compile_online=args.compile_online,
        teacher=args.teacher,dt_s=1.,base_currents_a=BASE_CURRENTS,mesh=FAST_MESH,sources=sources(),
        source_SOC_fraction=.6,source_temperature_c=25.,anchor_time_s=.001,
        scope="ExperimentalindependentlocalROMbatch math only; no packcoupling, no userhistory, no productiondefaults")
    if args.plan_only:
        print(json.dumps({key:value for key,value in spec.items() if key!="sources"},indent=2));return 0
    if not args.output:parser.error("--output is required")
    folder=Path(args.output).resolve();folder.mkdir(parents=True,exist_ok=False);(folder/"private").mkdir()
    write_json(folder/"protocol.json",spec);env=os.environ.copy();env["PYTHONUNBUFFERED"]="1"
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[name]="1"
    options={"start_new_session":True} if os.name=="posix" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
    started=time.perf_counter();timed_out=False
    with (folder/"console.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,str(SCRIPT),"--child","--output",str(folder)],cwd=ROOT,env=env,
            stdout=log,stderr=subprocess.STDOUT,**options);meter=ProcessMeter(process.pid)
        try:
            while process.poll() is None:
                meter.sample()
                if time.perf_counter()-started>=args.max_wall_seconds:
                    timed_out=True;stop_tree(process,force=True);process.wait(timeout=10);break
                time.sleep(.1)
        except BaseException:
            stop_tree(process,force=True);process.wait(timeout=10);raise
        meter.sample()
    elapsed=time.perf_counter()-started
    measurement=dict(wall_seconds=elapsed,timed_out=timed_out,returncode=process.returncode,**meter.result(elapsed))
    write_json(folder/"host_measurement.json",measurement)
    path=folder/"result.json";result=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status":"no_result"}
    summary=dict(status=result["status"],cells=args.cells,teacher=args.teacher,timed_out=timed_out,
        source_hashes_unchanged=sources()==spec["sources"],measurement=measurement,
        equivalence_screen=result.get("equivalence_screen"),measured_online_speedup=result.get("measured_online_speedup"),
        scope=spec["scope"])
    write_json(folder/"assessment.json",summary);print(json.dumps(summary,indent=2))
    return 0 if process.returncode==0 and not timed_out and summary["source_hashes_unchanged"] else 1


if __name__=="__main__":raise SystemExit(main())
