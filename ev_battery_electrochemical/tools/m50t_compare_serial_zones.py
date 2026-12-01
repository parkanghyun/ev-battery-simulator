"""Bounded 4S32P series-zone reduction experiment; no vehicle or RUL claim.

Parallel membership is fixed at the same eight thermal-stratified groups in
both methods. The reference owns four independent groups (32 DFNs); the reduced
method owns one eight-DFN group whose VOLTAGE and HEAT represent four series
groups. Series multiplicity must never enter parallel KCL or nominal pack Ah.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"tools"))

import numpy as np

from compare_m50t_grouping import group_population, population
from echem.checkpoint import content_hash
from echem.m50t_calibrated import build_calibrated_candidate
from echem.m50t_candidate import MESH, OPTIONS as COMMON_OPTIONS
from echem.shared_engine import SharedDFNTemplate
from echem.weighted_parallel import WeightedParallelPack


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def protocol():
    return dict(schema_version=2,physical_configuration="4S32P; 128 virtual physical cells",
        methods={"reference_4S_8P":{"independent_dfns":32,"series_weights":[1,1,1,1]},
                 "reduced_1zone_8P":{"independent_dfns":8,"series_weights":[4]}},
        parallel_group_count=8,dt_s=5.,current_bound_per_cell_a=12.,max_wall_seconds=900.,
        mesh=MESH,options=COMMON_OPTIONS,max_circuit_iterations=64,
        current_sign="discharge positive",energy_rule="matched endpoint voltage times held pack current times dt",
        serial_weighting="voltage/physical heat/cell count only; never multiply KCL or pack Ah by series count",
        grouping="same eight parallel memberships for every S and both methods; no outcome-selected grouping",
        initial_soc_aggregation="capacity-times-retention weighted initial SOC; preserve initial charge reference when collapsing S states",
        cutoff_interpretation="Initial states below the cutoff are not dynamic crossings; require shared nonzero-time observations for dynamic error conclusions",
        variability="between-S capacity/DCIR factors from disjoint subsets of same measured cohort; synthetic SOC +/-0.005 and temperature +/-0.5degC; not measured 4S cells",
        cases=[dict(id="typical_small_between_S",initial_soc=.60,temperature_c=25.,
                    segments=[(10.,0.),(30.,80.),(10.,-32.),(40.,80.),(30.,0.)]),
               dict(id="one_weak_S_frozen_state",initial_soc=.04,temperature_c=25.,
                    weak_series_index=0,weak_retention=.70,low_group_voltage_cutoff_v=3.10,
                    segments=[(120.,80.)])],
        interpretation="raw numerical error report; no automatic pass threshold or approval of 27-zone vehicle model",
        not_validated=["real vehicle", "RUL", "historical ageing", "BMS SOH", "native SEI/plating",
                       "continuous-time parallel-coupled DAE", "full108S32P"],
        ageing_state="weak-S retention is a synthetic frozen accessible-area sensitivity, not fitted ageing")


def make_series_population(source,case):
    base=population(source,{"temperature_c":case["temperature_c"]})
    measured=source["cells"]
    order=np.random.default_rng(20261106).permutation(len(measured))
    subsets=np.array_split(order,4)
    mean_q=np.array([np.mean([measured[int(j)]["capacity_ah"] for j in subset]) for subset in subsets])
    mean_r=np.array([np.mean([measured[int(j)]["dcir_ohm"] for j in subset]) for subset in subsets])
    qscale=mean_q/mean_q.mean()
    # This uses the paired measured cohort only to define relative series
    # spread, not to claim an absolute contact-R or pack/DCIR calibration.
    roffset=mean_r-mean_r.min()
    soc_offsets=np.linspace(-.005,.005,4)
    temperature_offsets=np.linspace(-.5,.5,4)
    result=[]
    for s in range(4):
        cells=copy.deepcopy(base)
        for cell in cells:
            cell.update(series_group=s+1,
                capacity_scale=cell["capacity_scale"]*float(qscale[s]),
                extra_resistance_ohm=cell["extra_resistance_ohm"]+float(roffset[s]),
                initial_soc=float(case["initial_soc"]+soc_offsets[s]),
                initial_temperature_c=cell["initial_temperature_c"]+float(temperature_offsets[s]),
                boundary_c=cell["boundary_c"]+float(temperature_offsets[s]),
                retention=float(case.get("weak_retention",1.) if s==case.get("weak_series_index") else 1.))
        result.append(cells)
    return result,dict(cohort_subsets=[[measured[int(j)]["cell_id"] for j in subset] for subset in subsets],
                       series_capacity_scale=qscale.tolist(),series_extra_contact_r_ohm=roffset.tolist(),
                       synthetic_soc_offsets=soc_offsets.tolist(),synthetic_temperature_offsets_c=temperature_offsets.tolist())


def representative(members):
    keys=("capacity_scale","extra_resistance_ohm","initial_soc","initial_temperature_c","boundary_c")
    result={key:float(np.mean([cell[key] for cell in members])) for key in keys}
    result["retention"]=float(sum(c["capacity_scale"]*c["retention"] for c in members)
                              /(len(members)*result["capacity_scale"]))
    retained=sum(c["capacity_scale"]*c["retention"] for c in members)
    result["initial_soc"]=float(sum(c["capacity_scale"]*c["retention"]*c["initial_soc"]
                                    for c in members)/retained)
    return result


def zone_representatives(series_cells,groups,reduced):
    if reduced:
        return [[representative([series_cells[s][j] for s in range(4) for j in members])
                 for members in groups]],[4]
    return [[representative([cells[j] for j in members]) for members in groups]
            for cells in series_cells],[1,1,1,1]


def aggregate_series(states,series_weights):
    """Pure electrical/thermal scaling, also usable with analytic fake states."""
    if len(states)!=len(series_weights) or sum(series_weights)!=4:
        raise ValueError("Serial weights must cover exactly four physical S groups")
    voltages=[];temperatures=[];currents=[]
    for state,weight in zip(states,series_weights):
        voltages.extend([float(state["pack_voltage_v"])]*weight)
        temperatures.extend([float(state["temperature_c"])]*weight)
        currents.append(float(state["pack_current_a"]))
    if max(currents)-min(currents)>1e-6:raise ValueError("Series groups must share pack current")
    return dict(pack_voltage_v=float(sum(voltages)),group_voltages_v=voltages,
                min_series_group_voltage_v=float(min(voltages)),
                current_a=float(np.mean(currents)),temperature_c=float(np.mean(temperatures)),
                physical_cell_count=32*sum(series_weights))


class SerialModel:
    def __init__(self,series_cells,groups,reduced,parameters,identity,declared,cache,deadline):
        reps,self.series_weights=zone_representatives(series_cells,groups,reduced)
        self.reps=reps;self.groups=groups;self.zones=[]
        self.mapping=np.empty(32,dtype=int)
        for j,members in enumerate(groups):self.mapping[members]=j
        for zone in reps:
            engines=[]
            for rep in zone:
                if time.perf_counter()>deadline:raise TimeoutError("Serial study construction wall limit")
                key=(rep["initial_soc"],rep["initial_temperature_c"])
                if key not in cache:
                    cache[key]=SharedDFNTemplate(parameters,identity=identity,options=COMMON_OPTIONS,
                        mesh=declared["mesh"],empirical_aging=True,initial_soc=key[0],initial_temperature_c=key[1],
                        solver_settings={"options":{"num_threads":1}})
                engines.append(cache[key].create_cell(capacity_scale=rep["capacity_scale"]))
            self.zones.append(WeightedParallelPack(engines,[len(g) for g in groups],
                max_abs_cell_current_a=declared["current_bound_per_cell_a"],
                max_iterations=declared["max_circuit_iterations"]))

    def state(self):
        states=[zone.state for zone in self.zones]
        result=aggregate_series(states,self.series_weights)
        physical_t=[];physical_i=[];physical_soc=[]
        for state,zone,reps,weight in zip(states,self.zones,self.reps,self.series_weights):
            temps=np.asarray(state["cell_temperatures_c"])[self.mapping].tolist()
            currents=np.asarray(state["currents_a"])[self.mapping].tolist()
            soc=np.array([100*(r["initial_soc"]-engine.state["counters"]["net_discharge_ah"]/
                          (engine.nominal_capacity_ah*r["retention"])) for engine,r in zip(zone.engines,reps)])
            for _ in range(weight):
                physical_t.append(temps);physical_i.append(currents);physical_soc.append(soc[self.mapping].tolist())
        result.update(max_temperature_c=float(np.max(physical_t)),min_soc_cc_reference_pct=float(np.min(physical_soc)),
                      branch_temperatures_c=physical_t,branch_currents_a=physical_i,
                      branch_soc_cc_reference_pct=physical_soc,
                      time_s=float(self.zones[0].time_s),
                      max_kcl_residual_a=max((z.last_diagnostics.get("kcl_residual_a",0.) for z in self.zones)),
                      max_parallel_voltage_residual_v=max((z.last_diagnostics.get("common_voltage_residual_v",0.) for z in self.zones)))
        return result

    def step(self,dt,current,ambient):
        saved=[z.runtime_snapshot() for z in self.zones]
        try:
            heat=0.
            for zone,reps,weight in zip(self.zones,self.reps,self.series_weights):
                state=zone.step_current(dt,current,ambient,
                    capacity_retention=[r["retention"] for r in reps],
                    extra_resistance_ohm=[r["extra_resistance_ohm"] for r in reps],
                    boundary_temperatures_c=[r["boundary_c"] for r in reps])
                heat+=weight*state["mean_heat_to_boundary_w"]
            result=self.state();result["mean_pack_heat_to_boundary_w"]=heat
            return result
        except BaseException:
            for zone,snapshot in zip(self.zones,saved):zone.restore_runtime(snapshot)
            raise


def run_method(series_cells,groups,reduced,case,p,identity,declared,cache,deadline):
    began=time.perf_counter();model=None;records=[];error=None;reason="profile_complete"
    try:
        model=SerialModel(series_cells,groups,reduced,p,identity,declared,cache,deadline)
        build_seconds=time.perf_counter()-began
        state=model.state();state.update(discharge_energy_wh=0.,charge_energy_wh=0.)
        records.append(state)
        discharge=charge=0.;trace_start=time.perf_counter()
        if state["min_series_group_voltage_v"]<=case.get("low_group_voltage_cutoff_v",-1.):
            reason="initial_state_below_cutoff_not_a_crossing"
        for duration,current in ([] if reason!="profile_complete" else case["segments"]):
            remaining=float(duration)
            while remaining>1e-9:
                if time.perf_counter()>deadline:raise TimeoutError("Serial study wall-time limit")
                dt=min(declared["dt_s"],remaining)
                state=model.step(dt,float(current),case["temperature_c"])
                discharge+=max(current,0)*state["pack_voltage_v"]*dt/3600
                charge+=max(-current,0)*state["pack_voltage_v"]*dt/3600
                state.update(discharge_energy_wh=discharge,charge_energy_wh=charge)
                records.append(state);remaining-=dt
                if state["min_series_group_voltage_v"]<=case.get("low_group_voltage_cutoff_v",-1.):
                    reason="low_series_group_voltage_cutoff";break
            if reason!="profile_complete":break
    except Exception as exc:
        error=f"{type(exc).__name__}: {exc}";reason="failed_preserved_last_accepted_state"
    return dict(records=records,error=error,stop_reason=reason,
                elapsed_simulation_s=float(records[-1]["time_s"]) if records else 0.,
                build_seconds=locals().get("build_seconds",time.perf_counter()-began),
                integration_seconds=time.perf_counter()-trace_start if "trace_start" in locals() else 0.,
                series_weights=[4] if reduced else [1,1,1,1],independent_dfns=8 if reduced else 32,
                parallel_weights=[len(g) for g in groups],
                representatives=zone_representatives(series_cells,groups,reduced)[0])


def compare(reference,reduced,requires_cutoff=False):
    a,b=reference["records"],reduced["records"];n=min(len(a),len(b))
    if not n or reference["error"] or reduced["error"]:
        return dict(status="incomplete_numerical_failure",adoption_approved=False)
    if any(abs(a[j]["time_s"]-b[j]["time_s"])>1e-8 for j in range(n)):raise ValueError("Timestamps differ")
    maximum=lambda key:float(max(abs(a[j][key]-b[j][key]) for j in range(n)))
    cut=[r["stop_reason"]=="low_series_group_voltage_cutoff" for r in (reference,reduced)]
    initial_cut=any(r["stop_reason"]=="initial_state_below_cutoff_not_a_crossing" for r in (reference,reduced))
    cut_status=("initial_cutoff_not_a_dynamic_test" if initial_cut else
                "both_dynamic_cutoff" if all(cut) else "one_dynamic_cutoff_other_not_reached_within_window" if any(cut)
                else "not_exercised" if requires_cutoff else "not_requested")
    result=dict(status="matched_short_numerical_comparison",adoption_approved=False,compared_steps=n,
        max_pack_voltage_error_v=maximum("pack_voltage_v"),
        max_min_series_group_voltage_error_v=maximum("min_series_group_voltage_v"),
        max_mean_temperature_error_c=maximum("temperature_c"),max_peak_temperature_error_c=maximum("max_temperature_c"),
        max_min_soc_error_pp=maximum("min_soc_cc_reference_pct"),
        max_physical_temperature_error_c=float(max(np.max(np.abs(np.array(a[j]["branch_temperatures_c"])-b[j]["branch_temperatures_c"])) for j in range(n))),
        discharge_energy_difference_wh=float(b[n-1]["discharge_energy_wh"]-a[n-1]["discharge_energy_wh"]),
        comparison_end_s=float(a[n-1]["time_s"]),reference_end_s=reference["elapsed_simulation_s"],
        reduced_end_s=reduced["elapsed_simulation_s"],cutoff_status=cut_status,
        cutoff_time_error_s=abs(reference["elapsed_simulation_s"]-reduced["elapsed_simulation_s"]) if all(cut) else None,
        dynamic_comparison_available=n>=2 and not initial_cut,
        integration_speedup=(reference["integration_seconds"]/max(reduced["integration_seconds"],1e-12)
                             if n>=2 and not initial_cut else None))
    return result


def save_method(folder,result):
    folder.mkdir()
    records=result["records"]
    fields=[key for key,value in records[0].items() if not isinstance(value,(dict,list))] if records else []
    with (folder/"trace.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        writer.writerows({key:row[key] for key in fields} for row in records)
    if records:
        np.savez_compressed(folder/"physical_traces.npz",time_s=[r["time_s"] for r in records],
            group_voltages_v=[r["group_voltages_v"] for r in records],
            temperatures_c=[r["branch_temperatures_c"] for r in records],
            currents_a=[r["branch_currents_a"] for r in records],soc_cc_reference_pct=[r["branch_soc_cc_reference_pct"] for r in records])
    write_json(folder/"result.json",{key:value for key,value in result.items() if key!="records"})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cohort",type=Path,default=ROOT/"datasets/m50t_parallel/source/cohort.json")
    parser.add_argument("--calibration",type=Path,default=ROOT/"calibration/m50t_initial_state.json")
    parser.add_argument("--case",action="append")
    parser.add_argument("--weak-initial-soc",type=float,help="Explicit protocol-design override for the weak-S case; all attempted runs remain separate")
    parser.add_argument("--max-wall-seconds",type=float,default=900.)
    args=parser.parse_args()
    if not 1<=args.max_wall_seconds<=3600:raise ValueError("Wall bound must be1..3600seconds")
    declared=protocol();declared["max_wall_seconds"]=args.max_wall_seconds
    if args.weak_initial_soc is not None:
        if not np.isfinite(args.weak_initial_soc) or not .01<=args.weak_initial_soc<=.95:
            raise ValueError("Weak-case initial SOC must be finite and .01..95")
        for case in declared["cases"]:
            if case["id"]=="one_weak_S_frozen_state":case["initial_soc"]=args.weak_initial_soc
        declared["weak_initial_soc_override"]=args.weak_initial_soc
    if args.case:
        declared["cases"]=[case for case in declared["cases"] if case["id"] in args.case]
        if len(declared["cases"])!=len(set(args.case)):raise ValueError("Unknown case")
    pins={"study":Path(__file__),"parallel_study":ROOT/"tools/compare_m50t_grouping.py",
          "candidate":ROOT/"echem/m50t_candidate.py","calibrated_builder":ROOT/"echem/m50t_calibrated.py",
          "engine":ROOT/"echem/engine.py","shared_engine":ROOT/"echem/shared_engine.py",
          "weighted_circuit":ROOT/"echem/weighted_parallel.py","calibration":args.calibration,"cohort":args.cohort}
    declared["source_sha256"]={key:digest(path) for key,path in pins.items()}
    source=json.loads(args.cohort.read_text(encoding="utf-8"))
    parameters,identity=build_calibrated_candidate(args.calibration)
    declared["parameter_identity"]=identity
    declared=json.loads(json.dumps(declared))
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    write_json(output/"declared_protocol.json",declared)
    assessment=dict(status="running",real_vehicle_validated=False,long_term_aging_validated=False,
                    RUL_validated=False,adoption_approved=False,protocol_sha256=content_hash(declared),cases=[])
    deadline=time.perf_counter()+declared["max_wall_seconds"]
    for case in declared["cases"]:
        series_cells,spread=make_series_population(source,case)
        grouping_metadata={}
        groups=group_population(series_cells[0],8,metadata=grouping_metadata)
        write_json(output/(case["id"]+"_population.json"),dict(series_cells=series_cells,
                   spread=spread,parallel_groups=groups,grouping_metadata=grouping_metadata))
        methods={};cache={}
        for reduced,name in [(False,"reference_4S_8P"),(True,"reduced_1zone_8P")]:
            print(case["id"],name,flush=True)
            result=run_method(series_cells,groups,reduced,case,parameters,identity,declared,cache,deadline)
            save_method(output/(case["id"]+"_"+name),result);methods[name]=result
            print(result["stop_reason"],result["elapsed_simulation_s"],result["error"],flush=True)
            if result["error"]:break
        metrics=compare(methods["reference_4S_8P"],methods["reduced_1zone_8P"],
                        "low_group_voltage_cutoff_v" in case) if len(methods)==2 else dict(status="incomplete_numerical_failure",adoption_approved=False)
        assessment["cases"].append(dict(id=case["id"],comparison=metrics,
            methods={name:{key:result[key] for key in ("error","stop_reason","elapsed_simulation_s","build_seconds","integration_seconds")}
                     for name,result in methods.items()}))
        write_json(output/"assessment.json",assessment)
        if any(result["error"] for result in methods.values()):break
    assessment["source_hashes_stable"]=all(digest(path)==declared["source_sha256"][key] for key,path in pins.items())
    complete=len(assessment["cases"])==len(declared["cases"]) and all(
        case["comparison"]["status"]=="matched_short_numerical_comparison" for case in assessment["cases"])
    assessment["status"]="completed_raw_error_report" if complete and assessment["source_hashes_stable"] else "incomplete_or_sources_changed"
    write_json(output/"assessment.json",assessment)
    print(json.dumps(assessment,ensure_ascii=False,indent=2),flush=True)
    return 0 if complete and assessment["source_hashes_stable"] else 2


if __name__=="__main__":raise SystemExit(main())
