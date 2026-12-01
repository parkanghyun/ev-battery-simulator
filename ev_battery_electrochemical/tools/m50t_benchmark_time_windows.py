"""Bounded, event-preserving coarse-window DFN experiment (never user history).

Default is one actual1S32P group/8DFNs for120s; --full explicitly uses the
production108S32P/864DFN pack for30s. Fixed25C boundary and fresh retention1;
this isolates electrical window/circuit error, not the vehicle thermal loop.
Raw CSVs contain only native solver-window endpoints. A common1s interpolated
grid is used ONLY for comparison and is never described as1Hz observations.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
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
from m50t_benchmark_parallel import ProcessMeter,stop_tree,write_json,source_manifest as base_sources

FIELDS=("vehicle_id","cycle_id","timestamp_s","voltage_v","current_a","temperature_c")
VARIANTS={"reference1s":(1.,False),"event5s":(5.,False),"event10s":(10.,False),
          "fast_mesh_event10s":(10.,True)}
FAST_MESH={"x_n":4,"x_s":4,"x_p":4,"r_n":6,"r_n_prim":6,"r_n_sec":6,"r_p":6}
SCALARS=("pack_voltage_v","soc_reference_pct","temperature_c","temperature_min_c",
         "temperature_max_c","cell_voltage_min_v","cell_voltage_max_v")


def manifest():
    return dict(base_sources(),**{SCRIPT.relative_to(ROOT).as_posix():hashlib.sha256(SCRIPT.read_bytes()).hexdigest()})


def protocol(full):
    if full:
        points=[(0.,40.),(3.,80.),(4.,40.),(22.,-20.),(24.,40.),(28.,0.),(30.,0.)]
    else:
        points=[(0.,40.),(10.,80.),(12.,40.),(70.,-20.),(72.,40.),(100.,0.),(120.,0.)]
    end=points[-1][0]
    # The first nonzero command is itself a transient from the equilibrium
    # initial state. Retain the first two actual1s observations as well.
    guards=[[0.,min(2.,end)]]
    for (before,current),(at,after) in zip(points,points[1:]):
        if at>=end or after==current:continue
        left,right=max(0.,at-2.),min(end,at+2.)
        if guards and left<=guards[-1][1]:guards[-1][1]=max(guards[-1][1],right)
        else:guards.append([left,right])
    left,right=max(0.,end-2.),end
    if left<=guards[-1][1]:guards[-1][1]=right
    else:guards.append([left,right])
    return dict(current_knots=points,end_s=end,protected_windows_s=guards,event_guard_s=2.,
        command_transition_times_s=[points[i][0] for i in range(1,len(points)-1)
                                    if points[i][1]!=points[i-1][1]],
        scope="fixed25C boundary; retention1; current-held commands, not vehiclepowercontroller/ageing/cooling validation")


def schedule(p,max_step):
    """Every command knot is explicit; no endpoint-only cancellation detection."""
    t=0.;result=[];knots=p["current_knots"];times=[v[0] for v in knots]
    boundaries=sorted(set(times+[x for interval in p["protected_windows_s"] for x in interval]))
    while t<p["end_s"]-1e-9:
        protected=any(a-1e-9<=t<b-1e-9 for a,b in p["protected_windows_s"])
        index=min(len(knots)-2,bisect.bisect_right(times,t+1e-9)-1)
        after=[b for b in boundaries if b>t+1e-9]
        dt=min(1. if protected else max_step,p["end_s"]-t,after[0]-t if after else math.inf)
        if dt<=1e-9:raise RuntimeError("Window planner failed to advance")
        result.append(dict(start_s=t,end_s=t+dt,dt_s=dt,current_a=knots[index][1],protected=protected))
        t+=dt
    for event in p["command_transition_times_s"]:
        assert any(abs(w["start_s"]-event)<1e-9 for w in result)
    return result


def row(pack):
    s=pack.state
    return dict(time_s=s["time_s"],pack_voltage_v=s["pack_voltage_v"],current_a=s["pack_current_a"],
        soc_reference_pct=s["soc_reference_pct"],temperature_c=s["modules"][0]["temperature_c"],
        temperature_min_c=s["physical_cell_temperature_min_c"],temperature_max_c=s["physical_cell_temperature_max_c"],
        cell_voltage_min_v=min(c["voltage_v"] for c in s["cells"]),
        cell_voltage_max_v=max(c["voltage_v"] for c in s["cells"]),
        native_cell_voltages_v=[c["voltage_v"] for c in s["cells"]],
        charge_ah=s["cumulative_charge_ah"],discharge_ah=s["cumulative_discharge_ah"])


def child(out):
    spec=json.loads((out/"run_spec.json").read_text());began=time.perf_counter();pack=None
    r=dict(status="starting",rows=[],windows=spec["windows"],integration_s=0.)
    try:
        assert manifest()==spec["sources"],"Source changed before child"
        from echem.m50t_pack import M50TPack
        from echem.checkpoint import write_checkpoint
        construction=time.perf_counter();pack=M50TPack(spec["config"],progress=lambda _:None)
        r["construction_s"]=time.perf_counter()-construction
        r["actual_mesh"]=pack.engines[0].mesh;r["series_groups"]=pack.series
        r["execution_policy"]=pack.execution_policy;r["rows"].append(row(pack))
        r["charge_kwh"]=r["discharge_kwh"]=0.;r["max_kcl_residual_a"]=r["max_voltage_residual_v"]=0.
        r["status"]="running";write_json(out/"result.json",r)
        for window in spec["windows"]:
            t=time.perf_counter();state=pack.step_current(window["dt_s"],window["current_a"],25.,capacity_retention=1.)
            r["integration_s"]+=time.perf_counter()-t
            energy=window["current_a"]*pack.mean_voltage_v*window["dt_s"]/3600000
            r["charge_kwh"]+=max(-energy,0.);r["discharge_kwh"]+=max(energy,0.)
            r["max_kcl_residual_a"]=max(r["max_kcl_residual_a"],state["max_kcl_residual_a"])
            r["max_voltage_residual_v"]=max(r["max_voltage_residual_v"],state["max_common_voltage_residual_v"])
            r["rows"].append(row(pack));write_json(out/"result.json",r)
        write_checkpoint(out/"last_accepted_checkpoint.json",pack.checkpoint())
        with (out/"raw_input.csv").open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader()
            for v in r["rows"]:
                writer.writerow(dict(vehicle_id="WINDOW-PROBE",cycle_id=0,timestamp_s=v["time_s"],
                    voltage_v=v["pack_voltage_v"],current_a=v["current_a"],temperature_c=v["temperature_c"]))
        write_json(out/"metadata.json",dict(schema="raw6_native_variable_windows_v1",full=spec["full"],
            physical_cells=pack.physical_cell_count,independent_DFNs=len(pack.engines),sample_source="actual_native_window_endpoints",
            actual_mesh=pack.engines[0].mesh,series_groups=pack.series,
            native_intervals_s=[w["dt_s"] for w in spec["windows"]],has_interpolated_rows=False,
            current_sign="positive discharge, negative charge/regen",temperature_scope="module1 weightedtemperature",
            comparison_grid="ONLY metrics use1s linearV/SOC/T interpolation; current uses intervalhold, not generatedsensorrows",
            protocol=spec["protocol"],limitations=["No vehiclepowercontrol or coupledjigcooling; no ageing orRULtruth", "Onegroup proxy doesnotvalidate productionpack scaling"] if not spec["full"] else ["No vehiclepowercontrol/coupledjigcooling/ageing validation"]))
        r["status"]="completed"
    except BaseException as error:r.update(status="failed",error=repr(error),traceback=traceback.format_exc())
    finally:
        if pack is not None:pack.close()
        r["wall_s"]=time.perf_counter()-began;r["source_hashes_unchanged"]=manifest()==spec["sources"]
        write_json(out/"result.json",r)
    return 0 if r["status"]=="completed" else 1


def current_at(windows,t):
    for w in windows:
        if w["start_s"]<t+1e-10<=w["end_s"]+1e-9:return w["current_a"]
    return windows[-1]["current_a"]


def compare(base,candidate,p):
    import numpy as np
    grid=np.arange(0.,p["end_s"]+1.)
    bt=np.array([r["time_s"] for r in base["rows"]]);ct=np.array([r["time_s"] for r in candidate["rows"]])
    errors={}
    for key in SCALARS:
        a=np.interp(grid,bt,[v[key] for v in base["rows"]]);b=np.interp(grid,ct,[v[key] for v in candidate["rows"]])
        errors[key]=dict(max_absolute=float(max(abs(a-b))),rmse=float(np.sqrt(np.mean((a-b)**2))),
            max_relative=float(max(abs(a-b)/np.maximum(abs(a),1e-12))))
    currents_base=[current_at(base["windows"],t) for t in grid[1:]]
    currents_candidate=[current_at(candidate["windows"],t) for t in grid[1:]]
    max_current=max(abs(a-b) for a,b in zip(currents_base,currents_candidate))
    counters={k:abs(base["rows"][-1][k]-candidate["rows"][-1][k]) for k in ("charge_ah","discharge_ah")}
    energy={k:dict(absolute_kwh=abs(base[k]-candidate[k]),relative=abs(base[k]-candidate[k])/max(abs(base[k]),1e-12)) for k in ("charge_kwh","discharge_kwh")}
    events=[w["start_s"] for i,w in enumerate(candidate["windows"]) if i and w["current_a"]!=candidate["windows"][i-1]["current_a"]]
    def observed_changes(run):
        return [b["time_s"] for a,b in zip(run["rows"],run["rows"][1:]) if abs(a["current_a"]-b["current_a"])>1e-8]
    reference_observed,candidate_observed=observed_changes(base),observed_changes(candidate)
    cell_v_error=0.
    ncell=len(base["rows"][0]["native_cell_voltages_v"])
    if ncell!=len(candidate["rows"][0]["native_cell_voltages_v"]):
        raise ValueError("Compared runs must preserve every independent cell")
    for index in range(ncell):
        va=np.interp(grid,bt,[r["native_cell_voltages_v"][index] for r in base["rows"]])
        vb=np.interp(grid,ct,[r["native_cell_voltages_v"][index] for r in candidate["rows"]])
        cell_v_error=max(cell_v_error,float(max(abs(va-vb))))
    screen=dict(voltage_max_relative=errors["pack_voltage_v"]["max_relative"]<=.005,
        SOC_max_pp=errors["soc_reference_pct"]["max_absolute"]<=.2,
        temperature_max_C=max(errors[k]["max_absolute"] for k in ("temperature_c","temperature_min_c","temperature_max_c"))<=.5,
        current_peak_and_sign_preserved=max_current==0.,command_events_preserved=events==p["command_transition_times_s"],
        observed_current_event_times_preserved=candidate_observed==reference_observed,
        every_cell_voltage_max_5mV=cell_v_error<=.005,
        signed_Ah=max(counters.values())<=1e-9,energy_relative=max(v["relative"] for v in energy.values())<=.01)
    return dict(errors_on_declared1s_comparison_grid=errors,terminal_Ah_errors=counters,energy_errors=energy,
        current_max_abs_difference_a=max_current,command_event_times_s=events,
        observed_current_transition_times_s=candidate_observed,reference_observed_current_transition_times_s=reference_observed,
        max_individual_cell_voltage_difference_v=cell_v_error,
        reference_mesh=base["actual_mesh"],candidate_mesh=candidate["actual_mesh"],
        event_timestamp_semantics="commandstarts versus nativeCSVendpointobservations are separatelyreported",
        screening=screen,
        screening_passed=all(screen.values()),integration_speedup=base["integration_s"]/candidate["integration_s"],
        total_wall_speedup=base["wall_s"]/candidate["wall_s"],
        reference_intervals=len(base["windows"]),candidate_intervals=len(candidate["windows"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",required=True)
    parser.add_argument("--full",action="store_true");parser.add_argument("--max-wall-seconds",type=float,default=180.)
    parser.add_argument("--variants",nargs="+",choices=tuple(VARIANTS),
                        default=["reference1s","event5s","event10s"])
    parser.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args();out=Path(args.output).resolve()
    if args.child:return child(out)
    if not 1<=args.max_wall_seconds<=180:parser.error("Variantbudget mustbe1..180s")
    if len(args.variants)<2 or len(set(args.variants))!=len(args.variants) or args.variants[0]!="reference1s":
        parser.error("Choose at least2 distinct variants, beginning with reference1s")
    out.mkdir(parents=True,exist_ok=False);p=protocol(args.full);frozen=manifest()
    config=dict(series=108 if args.full else 1,parallel=32,modules=9 if args.full else 1,
        series_zones=108 if args.full else 1,parallel_representatives=8,parallel_workers=8 if args.full else 1,
        compile_solver="auto",native_batch=True,seed=2026,initial_soc_pct=60.,initial_temperature_c=25.,
        initial_soc_spread_pct=0.,initial_temperature_spread_c=0.,max_abs_cell_current_a=12.,bus_resistance_ohm=0.)
    write_json(out/"protocol.json",dict(full=args.full,config=config,protocol=p,sources=frozen,
        variants={name:dict(max_step_s=VARIANTS[name][0],mesh=FAST_MESH if VARIANTS[name][1] else "original") for name in args.variants},
        engineering_screening="NOT userapprovedaccuracycontract: everycellV5mV,packV0.5%,SOC0.2pp,T0.5C,energy1%,exactAh/currentevents",
        output_policy="nativevariabletimestamps only; common1s interpolation ismetrics only"))
    runs=[]
    for name in args.variants:
        step,coarse_mesh=VARIANTS[name]
        assert manifest()==frozen,"Frozen source changed"
        variant_config=dict(config)
        if coarse_mesh:variant_config["mesh"]=dict(FAST_MESH)
        folder=out/name;folder.mkdir();spec=dict(full=args.full,protocol=p,config=variant_config,windows=schedule(p,step),sources=frozen)
        write_json(folder/"run_spec.json",spec);env=os.environ.copy()
        env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONUNBUFFERED="1")
        options={"start_new_session":True} if os.name=="posix" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
        began=time.perf_counter()
        with (folder/"console.log").open("w",encoding="utf-8") as log:
            proc=subprocess.Popen([sys.executable,str(SCRIPT),"--child","--output",str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,**options)
            meter=ProcessMeter(proc.pid);timeout=False
            try:
                while proc.poll() is None:
                    meter.sample()
                    if time.perf_counter()-began>=args.max_wall_seconds:
                        timeout=True;stop_tree(proc,force=True);proc.wait(timeout=10);break
                    time.sleep(.1)
            except BaseException:stop_tree(proc,force=True);proc.wait(timeout=10);raise
            meter.sample()
        elapsed=time.perf_counter()-began;measurement=dict(variant=name,wall_s=elapsed,timed_out=timeout,returncode=proc.returncode,**meter.result(elapsed))
        write_json(folder/"host_measurement.json",measurement)
        file=folder/"result.json";r=json.loads(file.read_text()) if file.exists() else dict(status="failed_before_result")
        runs.append(dict(name=name,result=r,measurement=measurement))
        print(json.dumps(dict(variant=name,status=r["status"],wall_s=elapsed,integrations=len(r.get("windows",[])))),flush=True)
        if timeout or r["status"]!="completed":break
    assessment=dict(status="incomplete_or_failed",full=args.full,source_hashes_unchanged=manifest()==frozen,
        comparisons=[],measurements=[r["measurement"] for r in runs],scope=p["scope"])
    if len(runs)==len(args.variants) and all(r["result"]["status"]=="completed" for r in runs):
        assessment["comparisons"]=[dict(variant=r["name"],**compare(runs[0]["result"],r["result"],p)) for r in runs[1:]]
        assessment["status"]="screening_passed" if assessment["source_hashes_unchanged"] and all(r["screening_passed"] for r in assessment["comparisons"]) else "screening_failed"
    write_json(out/"assessment.json",assessment);print(json.dumps(assessment),flush=True)
    return 0 if assessment["status"]=="screening_passed" else 1


if __name__=="__main__":raise SystemExit(main())
