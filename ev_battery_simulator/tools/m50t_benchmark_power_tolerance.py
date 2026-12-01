"""Bounded actual M50T adapter/power-controller screen, no histories or cycles.

By default only the outer power-search stopping tolerance changes (1e-6
versus1e-3). Optional candidate mesh and guarded-series flags explicitly
compare the combined approximation with the independent reference. DFN
equations, solver tolerance, circuit KCL, thermal splitting and predictive
voltage guards stay fixed. Default is a tool-only1S32P/8DFN probe; --full
retains physical108S32P and compares864 reference states with864 or216 states.
Powers scale by series/108 to preserve physical branch-current load in tiny
probes. This is a deterministic held-power protocol, not a taxi drive cycle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
LIBRARY=ROOT.parent/"ev_battery_electrochemical"
SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(LIBRARY),str(LIBRARY/"tools")]
from m50t_benchmark_parallel import ProcessMeter,stop_tree,runtime_metadata,brief
from m50t_benchmark_spme import write_json,model_receipt,endpoint_guard_receipt,compare as physical_compare

POWERS=[5000.,15000.,30000.,60000.,15000.,-10000.,-30000.,50.,
        20000.,40000.,-20000.,50.,10000.,25000.,50000.,-10000.,-25000.,1000.,20000.,50.]


def frozen_sources():
    files=[SCRIPT,LIBRARY/"tools/m50t_benchmark_parallel.py",LIBRARY/"tools/m50t_benchmark_spme.py",
           ROOT/"configs/m50t_dfn.json"]
    for project,folder,pattern in ((ROOT,"evsim","*.py"),(LIBRARY,"echem","*.py"),
            (ROOT,"calibration","m50t_*.json"),(LIBRARY,"calibration","m50t_*.json"),
            (LIBRARY,"datasets/m50t_parallel/source","*")):
        files.extend(p for p in (project/folder).glob(pattern) if p.is_file())
    return {p.relative_to(ROOT.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files))}


def run_child(path):
    spec=json.loads(Path(path).read_text(encoding="utf-8"));out=Path(spec["output"])
    result=dict(status="starting",config=spec["config"],steps=[],
        experimental_only=True,history_or_raw_csv_written=False,
        scope="actual M50TDFNPack outer power controller; fixed electrical load protocol, not route validation")
    write_json(out/"result.json",result)
    pack=None;started=time.perf_counter()
    def interrupt(signum,frame):raise TimeoutError("Bounded power-controller screen stopped")
    signal.signal(signal.SIGINT,interrupt)
    if hasattr(signal,"SIGTERM"):signal.signal(signal.SIGTERM,interrupt)
    try:
        if frozen_sources()!=spec["sources"]:raise RuntimeError("Frozen sources changed")
        from evsim.m50t_pack import M50TDFNPack
        from evsim.signals import M50TObservationLayer
        config=spec["config"]
        before=time.perf_counter();pack=M50TDFNPack(config,progress=lambda s:print(s,flush=True))
        result["construction_wall_seconds"]=time.perf_counter()-before
        result["parameter_identity"]=pack.inner._metadata["parameter_identity"]
        result["mapping_sha256"]=pack.inner.mapping_sha256
        result["representative_capacity_ah"]=[e.nominal_capacity_ah for e in pack.inner.engines]
        result["model_receipts"]=[model_receipt(e) for e in pack.inner.engines]
        result["initial_state"]=brief(pack.state)
        result["initial_guards"]=endpoint_guard_receipt(pack.inner,pack.state)
        observer=M50TObservationLayer(config,pack,origin_pack_id="isolated-power-tolerance-probe")
        phase=dict(name="isolated_power_protocol",mode="drive",ambient_temperature_c=25.)
        observer.observe(pack,0.,phase)
        trials=dict(held_current_trials=0,native_preview_integrations=0)
        original=pack._held_interval
        def measured_interval(*args,**kwargs):
            trials["held_current_trials"]+=1
            try:return original(*args,**kwargs)
            finally:
                trials["native_preview_integrations"]+=pack.inner.last_step_diagnostics.get("preview_integrations",0)
        pack._held_interval=measured_interval
        result["status"]="running";write_json(out/"result.json",result)
        power_scale=config["battery"]["series_groups"]/108.
        for index,power in enumerate(spec["production_pack_powers_w"]):
            requested=power*power_scale
            trial_start=trials.copy();before=time.perf_counter()
            command=pack.step_power(1.,requested,25.,mode="drive",voltage_ceiling_v=4.18)
            wall=time.perf_counter()-before
            state=pack.state
            observed=observer.observe(pack,index+1.,phase,dt=1.,requested_power_w=requested,
                                      power_limited=command["power_limited"])
            row=dict(step_index=index+1,dt_s=1.,requested_power_w=requested,
                requested_current_a=command["current_a"],wall_seconds=wall,state=brief(state),
                mean_voltage_v=pack.mean_voltage_v,command=command,
                endpoint_guards=endpoint_guard_receipt(pack.inner,state),
                power_error_relative=abs(command["power_error_w"])/max(abs(requested),1e-9),
                held_current_trials=trials["held_current_trials"]-trial_start["held_current_trials"],
                native_preview_integrations_all_trials=trials["native_preview_integrations"]-trial_start["native_preview_integrations"],
                observed={k:observed[k] for k in ("timestamp_s","pack_voltage_v","pack_current_a",
                    "soc_bms_pct","battery_temp_min_c","battery_temp_max_c","cumulative_charge_ah",
                    "cumulative_discharge_ah","cumulative_charge_kwh","cumulative_discharge_kwh")},
                thermal_balance=pack.last_thermal_balance)
            row.update(pack.inner.last_step_diagnostics)
            result["steps"].append(row);write_json(out/"result.json",result)
        result["integration_wall_seconds"]=sum(s["wall_seconds"] for s in result["steps"])
        result["warm_transition_wall_seconds"]=sum(s["wall_seconds"] for s in result["steps"][1:])
        result["first_step_wall_seconds"]=result["steps"][0]["wall_seconds"]
        result["trial_totals"]=trials
        result["controller_iterations"]=sum(s["command"]["iterations"] for s in result["steps"])
        result["execution_policy"]=pack.inner.execution_policy
        result["status"]="completed"
    except BaseException as error:
        result["status"]="deadline" if isinstance(error,TimeoutError) else "failed"
        result["error"]=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    finally:
        if pack is not None:
            try:pack.close()
            except BaseException as error:result.update(status="failed",close_error=str(error))
        result["total_child_wall_seconds"]=time.perf_counter()-started
        result["source_hashes_unchanged"]=frozen_sources()==spec["sources"]
        if not result["source_hashes_unchanged"]:result["status"]="source_changed"
        write_json(out/"result.json",result)
    return 0 if result["status"]=="completed" else 1


def run_variant(out,config,powers,frozen,args):
    out.mkdir();spec=dict(output=str(out),config=config,production_pack_powers_w=powers,sources=frozen)
    write_json(out/"run_spec.json",spec)
    env=os.environ.copy()
    env.pop("M50T_EXPERIMENTAL_SPMe_BENCHMARK_BACKEND",None)
    env.update({k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                                "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS")})
    env["PYTHONUNBUFFERED"]="1"
    options=dict(start_new_session=True) if os.name=="posix" else dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    started=time.perf_counter();expired=forced=False
    with (out/"console.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,str(SCRIPT),"--child",str(out/"run_spec.json")],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,**options)
        meter=ProcessMeter(process.pid)
        try:
            while process.poll() is None:
                meter.sample();elapsed=time.perf_counter()-started
                if elapsed>=args.max_wall_seconds-10.:
                    expired=True;stop_tree(process)
                    try:process.wait(timeout=max(.1,args.max_wall_seconds-elapsed))
                    except subprocess.TimeoutExpired:
                        forced=True;stop_tree(process,force=True);process.wait(timeout=5.)
                    break
                time.sleep(.1)
        except BaseException:
            stop_tree(process,force=True);process.wait(timeout=5.);raise
        meter.sample()
    wall=time.perf_counter()-started
    measurement=dict(wall_seconds=wall,returncode=process.returncode,deadline_reached=expired,
        process_tree_force_killed=forced,max_wall_seconds=args.max_wall_seconds,**meter.result(wall))
    write_json(out/"host_measurement.json",measurement)
    result_path=out/"result.json"
    result=json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else dict(status="deadline" if expired else "failed_before_result")
    return dict(measurement=measurement,result=result)


def compare(a,b,candidate_mesh="reference"):
    # The common comparator checks same physical population/parameters/options.
    # Held current is intentionally allowed to differ in a power search.
    ra,rb=a["result"],b["result"]
    saved=[]
    for xa,xb in zip(ra["steps"],rb["steps"],strict=True):
        if xa["requested_power_w"]!=xb["requested_power_w"]:raise ValueError("Power protocols differ")
        saved.append((xa["requested_current_a"],xb["requested_current_a"]))
        # The common comparison uses this key only to establish identical
        # protocol and compute signed energy: temporarily use the reference
        # current, then replace energies below with each branch's actual I.
        xb["requested_current_a"]=xa["requested_current_a"]
    try:comparison=physical_compare(a,b)
    finally:
        for xa,xb,pair in zip(ra["steps"],rb["steps"],saved,strict=True):
            xa["requested_current_a"],xb["requested_current_a"]=pair
    errors=comparison["max_errors"]
    totals={name:[0.,0.] for name in ("net_electrical_j","discharge_electrical_j","charge_electrical_j")}
    for j,run in enumerate((ra,rb)):
        for step in run["steps"]:
            energy=step["mean_voltage_v"]*step["command"]["current_a"]*step["dt_s"]
            totals["net_electrical_j"][j]+=energy
            totals["discharge_electrical_j"][j]+=max(energy,0.)
            totals["charge_electrical_j"][j]+=max(-energy,0.)
    for name,pair in totals.items():
        comparison["integrated_totals"][name]=pair
        errors[name+"_absolute_error"]=abs(pair[0]-pair[1])
        errors[name+"_relative_error"]=abs(pair[0]-pair[1])/max(abs(pair[0]),1e-9)
    peak=max(abs(s["command"]["current_a"]) for s in ra["steps"])
    errors["pack_current_relative_peak"]=errors["pack_current_abs_a"]/max(peak,1e-12)
    errors["max_candidate_unlimited_power_error_relative"]=max(
        s["power_error_relative"] for s in rb["steps"] if not s["command"]["power_limited"])
    errors["observed_soc_abs_pp"]=max(abs(x["observed"]["soc_bms_pct"]-y["observed"]["soc_bms_pct"])
                                        for x,y in zip(ra["steps"],rb["steps"],strict=True))
    limits=dict(initial_pack_voltage_relative=.0005,initial_cell_voltage_abs_v=.005,
        initial_cell_soc_abs_pp=.01,initial_cell_temperature_abs_c=.1,
        pack_voltage_relative=.0005,pack_current_relative_peak=.002,soc_abs_pp=.01,
        observed_soc_abs_pp=.01,temperature_abs_c=.1,cell_voltage_abs_v=.005,
        cell_current_relative_peak=.005,cell_soc_abs_pp=.01,cell_temperature_abs_c=.1,
        discharge_electrical_j_relative_error=.0011,charge_electrical_j_relative_error=.0011,
        charge_abs_ah=.001,discharge_abs_ah=.001,kcl_residual_a=1e-5,common_voltage_residual_v=1e-4,
        max_candidate_unlimited_power_error_relative=.0010001)
    if candidate_mesh=="fast":
        limits.update(initial_pack_voltage_relative=.005,
            initial_cell_soc_abs_pp=.1,initial_cell_temperature_abs_c=.5,
            pack_voltage_relative=.005,pack_current_relative_peak=.01,soc_abs_pp=.1,
            observed_soc_abs_pp=.1,temperature_abs_c=.5,cell_current_relative_peak=.01,
            cell_soc_abs_pp=.1,cell_temperature_abs_c=.5,
            discharge_electrical_j_relative_error=.01,charge_electrical_j_relative_error=.01)
    comparison.update(screening_limits=limits,screen_passed=all(errors[k]<=v for k,v in limits.items()),
        screening_policy="engineering bounds declared for mesh+outer power tolerance" if candidate_mesh=="fast" else "engineering bounds for outer power tolerance only",
        screening_bounds_are_external_standard=False,candidate_mesh_profile=candidate_mesh,
        strict_controller_iterations=ra["controller_iterations"],fast_controller_iterations=rb["controller_iterations"],
        strict_trial_totals=ra["trial_totals"],fast_trial_totals=rb["trial_totals"],
        held_trial_reduction=ra["trial_totals"]["held_current_trials"]/rb["trial_totals"]["held_current_trials"],
        conclusion="Short held-power outer-controller screen only; no drive-cycle, accumulated error or lifetime guarantee")
    return comparison


def compare_grouped(reference,candidate):
    """Compare pack observables without pretending unequal state sets align."""
    a,b=reference["result"],candidate["result"]
    if a["parameter_identity"]!=b["parameter_identity"]:
        raise ValueError("Calibrated chemistry identities differ")
    if len(a["steps"])!=len(b["steps"]):
        raise ValueError("Compared accepted interval counts differ")
    errors={name:0. for name in ("pack_voltage_relative","pack_voltage_abs_v",
        "pack_current_abs_a","soc_abs_pp","temperature_abs_c","minimum_cell_voltage_abs_v",
        "maximum_cell_voltage_abs_v","charge_abs_ah","discharge_abs_ah",
        "kcl_residual_a","common_voltage_residual_v","power_error_relative")}
    totals={name:[0.,0.] for name in ("charge_j","discharge_j","boundary_heat_j")}
    states=[(a["initial_state"],b["initial_state"])]
    for sa,sb in zip(a["steps"],b["steps"],strict=True):
        if sa["state"]["time_s"]!=sb["state"]["time_s"] or sa["requested_power_w"]!=sb["requested_power_w"]:
            raise ValueError("Input loads or physical times differ")
        states.append((sa["state"],sb["state"]))
        for j,s in enumerate((sa,sb)):
            energy=s["mean_voltage_v"]*s["command"]["current_a"]*s["dt_s"]
            totals["charge_j"][j]+=max(-energy,0.)
            totals["discharge_j"][j]+=max(energy,0.)
            totals["boundary_heat_j"][j]+=s["mean_heat_to_boundary_w_total"]*s["dt_s"]
            errors["kcl_residual_a"]=max(errors["kcl_residual_a"],s["max_kcl_residual_a"])
            errors["common_voltage_residual_v"]=max(errors["common_voltage_residual_v"],s["max_common_voltage_residual_v"])
        errors["power_error_relative"]=max(errors["power_error_relative"],sb["power_error_relative"])
    for x,y in states:
        def update(name,value):errors[name]=max(errors[name],abs(value))
        delta=x["pack_voltage_v"]-y["pack_voltage_v"]
        update("pack_voltage_abs_v",delta)
        update("pack_voltage_relative",delta/max(abs(x["pack_voltage_v"]),1e-12))
        for name,key in (("pack_current_abs_a","pack_current_a"),("soc_abs_pp","soc_reference_pct"),
            ("charge_abs_ah","cumulative_charge_ah"),("discharge_abs_ah","cumulative_discharge_ah")):
            update(name,x[key]-y[key])
        for key in ("physical_cell_temperature_min_c","physical_cell_temperature_max_c"):
            update("temperature_abs_c",x[key]-y[key])
        update("minimum_cell_voltage_abs_v",min(c["voltage_v"] for c in x["cells"])-min(c["voltage_v"] for c in y["cells"]))
        update("maximum_cell_voltage_abs_v",max(c["voltage_v"] for c in x["cells"])-max(c["voltage_v"] for c in y["cells"]))
    peak=max(abs(s["state"]["pack_current_a"]) for s in a["steps"])
    errors["pack_current_relative_peak"]=errors["pack_current_abs_a"]/max(peak,1e-12)
    for name,pair in totals.items():
        errors[name+"_relative_error"]=abs(pair[0]-pair[1])/max(abs(pair[0]),1e-12)
    limits=dict(pack_voltage_relative=.005,pack_current_relative_peak=.01,soc_abs_pp=.1,
        temperature_abs_c=.5,minimum_cell_voltage_abs_v=.005,maximum_cell_voltage_abs_v=.005,
        charge_abs_ah=.001,discharge_abs_ah=.001,kcl_residual_a=1e-5,common_voltage_residual_v=1e-4,
        charge_j_relative_error=.01,discharge_j_relative_error=.01,power_error_relative=.0010001)
    return dict(screen_passed=all(errors[k]<=limit for k,limit in limits.items()),max_errors=errors,
        screening_limits=limits,screening_bounds_are_external_standard=False,integrated_totals=totals,
        reference_independent_DFNs=len(a["initial_state"]["cells"]),
        candidate_independent_DFNs=len(b["initial_state"]["cells"]),
        integration_speedup=a["integration_wall_seconds"]/b["integration_wall_seconds"],
        total_process_speedup=reference["measurement"]["wall_seconds"]/candidate["measurement"]["wall_seconds"],
        strict_controller_iterations=a["controller_iterations"],fast_controller_iterations=b["controller_iterations"],
        per_cell_histories_aligned=False,per_cell_current_error_not_screened_here=True,
        energy_basis="existing endpoint-voltage held-current quadrature",
        scope="paired actual app8s electrical/thermal/controller pack-output screen; no cycle/long-term accuracy guarantee")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child");p.add_argument("--output");p.add_argument("--full",action="store_true")
    p.add_argument("--workers",type=int);p.add_argument("--seconds",type=int,default=8)
    p.add_argument("--candidate-mesh",choices=("reference","fast"),default="reference",
                   help="Fast branch mesh only; strict baseline always reference")
    p.add_argument("--candidate-series-grouping",choices=("independent","guarded_module3"),default="independent")
    p.add_argument("--max-wall-seconds",type=float,default=180.)
    p.add_argument("--compile-solver",choices=("auto","true","false"),default="auto")
    args=p.parse_args()
    if args.child:return run_child(args.child)
    if args.candidate_series_grouping!="independent" and not args.full:
        p.error("Guarded app comparison requires --full")
    if not args.output:p.error("--output required")
    if not 8<=args.seconds<=20 or not 20<=args.max_wall_seconds<=180:p.error("seconds8..20 and per-variant wall20..180s required")
    workers=args.workers if args.workers is not None else (8 if args.full else 1)
    if not 1<=workers<=32:p.error("workers1..32 required")
    from evsim.config import read_config
    config=read_config(ROOT/"configs/m50t_dfn.json")
    config.pop("lifetime",None);config.pop("cycling",None);config.pop("cycle_context",None)
    config["sensors"]["enabled"]=False
    config["battery"].update(dfn_series_grouping="independent",dfn_parallel_workers=workers,
        dfn_solver_compile={"auto":"auto","true":True,"false":False}[args.compile_solver],
        dfn_mesh_profile="reference")
    if not args.full:
        config["battery"].update(series_groups=1,modules=1,dfn_series_zones=1)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    frozen=frozen_sources();powers=POWERS[:args.seconds]
    write_json(out/"protocol.json",dict(config=config,powers_w_at108series=powers,dt_s=1.,sources=frozen,
        runtime=runtime_metadata(),tolerances=[1e-6,1e-3],full=args.full,candidate_mesh=args.candidate_mesh,
        candidate_series_grouping=args.candidate_series_grouping,
        default_tiny_topology_is_tool_only=True,history_or_raw_csv_written=False,
        scope="actual M50T adapter and thermal/controller path; no vehicle-speed-demand or complete cycle validation"))
    runs=[]
    for name,tolerance in (("strict",1e-6),("fast",1e-3)):
        if frozen_sources()!=frozen:raise RuntimeError("Sources changed between fresh variants")
        branch=json.loads(json.dumps(config));branch["battery"]["dfn_power_tolerance_relative"]=tolerance
        branch["battery"]["dfn_mesh_profile"]="reference" if name=="strict" else args.candidate_mesh
        branch["battery"]["dfn_series_grouping"]="independent" if name=="strict" else args.candidate_series_grouping
        run=run_variant(out/name,branch,powers,frozen,args);runs.append(run)
        print(json.dumps(dict(variant=name,status=run["result"]["status"],wall_s=run["measurement"]["wall_seconds"],
            integration_s=run["result"].get("integration_wall_seconds"),trials=run["result"].get("trial_totals"))),flush=True)
    complete=all(r["result"]["status"]=="completed" for r in runs)
    assessment=dict(status="completed" if complete else "incomplete",source_hashes_unchanged=frozen_sources()==frozen,
        comparison=(compare_grouped(*runs) if args.candidate_series_grouping!="independent" else
                    compare(*runs,candidate_mesh=args.candidate_mesh)) if complete else None,
        runs=[dict(measurement=r["measurement"],status=r["result"]["status"],error=r["result"].get("error")) for r in runs])
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if complete else 1


if __name__=="__main__":raise SystemExit(main())
