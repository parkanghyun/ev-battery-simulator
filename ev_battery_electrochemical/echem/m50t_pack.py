"""Virtual M50T pack with separate series and parallel multiplicities.

Default108S32P has3456 physical cells represented by108 series groups x8 DFNs.
The default solves864 independent cell histories and keeps every series group.
Parallel representatives do not resolve3456 independent physical cell histories.
Explicit smaller series-zone configurations are research-only coarsening cases;
their repeated series states are not the default operating configuration.
An optional guarded_module3 profile keeps two initially selected real series
groups and one real medoid per12S module, with explicit1,1,10 series weights.
The measured-cohort/DCIR-spread and lumped thermal priors are not an OEM pack
calibration. No ID.3 SOC map,78Ah capacity or E78 ageing fit is imported.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .checkpoint import SCHEMA_VERSION, content_hash, seal_checkpoint, validate_checkpoint
from .engine import StepRejectedError
from .m50t_calibrated import build_calibrated_candidate
from .m50t_candidate import OPTIONS, MESH
from .m50t_population import measured_population, group_population, representatives
from .m50t_series_grouping import guarded_module3
from .m50t_execution import (resolve_compile_policy, activate_compile_policy,
                             verify_template_backend, public_execution_policy)
from .shared_engine import SharedDFNTemplate
from .weighted_parallel import WeightedParallelPack
from .m50t_rom_coupling import ROMAssistedParallelPack
from .m50t_parallel_worker import (M50TProcessPool, WorkerPhysicsRejected, WorkerProtocolError,
                                  export_zone, prepare_zone, commit_zone,
                                  AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT)

ROOT=Path(__file__).resolve().parents[1]


def _finite(value,name,minimum=None):
    if isinstance(value,(bool,str,bytes)):
        raise ValueError(name+" must be finite numeric data")
    result=float(value)
    if not math.isfinite(result) or (minimum is not None and result<minimum):
        raise ValueError(name+" is outside its supported range")
    return result


def _integer(value,name,low=1):
    if type(value) is not int or value<low:
        raise ValueError(name+" must be an integer >="+str(low))
    return value


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class M50TPack:
    """Series-connected weighted parallel zones; all interval commits are atomic.

    ``extra_resistance_ohm`` supplied to step_current is an additional contact-R
    increase, added to the measured cohort *spread*, not a fitted total DCIR.
    Capacity retention is an externally supplied effective property state.
    """
    def __init__(self,config,checkpoint=None,progress=print,*,calibration_path=None,cohort_path=None):
        requested=copy.deepcopy(config)
        self.native_batch=config.get("native_batch",True)
        if type(self.native_batch) is not bool:raise ValueError("native_batch must be a bool")
        self.rom_current_predictor=config.get("rom_current_predictor",False)
        if type(self.rom_current_predictor) is not bool:
            raise ValueError("rom_current_predictor must be a bool")
        self.current_seed_policy=config.get("current_seed_policy","near_zero_expensive")
        if self.current_seed_policy not in ("near_zero_expensive","equal_current_transition"):
            raise ValueError("Unsupported current-seed execution policy")
        self._compile_policy=resolve_compile_policy(config.get("compile_solver","auto"))
        activate_compile_policy(self._compile_policy)
        self._template_backend_receipts=[]
        self.series=_integer(config.get("series",108),"series")
        self.parallel=_integer(config.get("parallel",32),"parallel",2)
        self.nmodules=_integer(config.get("modules",9),"modules")
        self.series_grouping=config.get("series_grouping","independent")
        if self.series_grouping not in ("independent","guarded_module3"):
            raise ValueError("series_grouping must be independent or guarded_module3")
        zone_default=3*self.nmodules if self.series_grouping=="guarded_module3" else 108
        self.series_zones=_integer(config.get("series_zones",zone_default),"series_zones")
        self.parallel_representatives=_integer(config.get("parallel_representatives",8),"parallel_representatives",2)
        if (self.series%self.series_zones or self.series_zones%self.nmodules
                or self.parallel_representatives>self.parallel):
            raise ValueError("Series zones must divide physical series and modules; representative count cannot exceed parallel count")
        if self.series_grouping=="guarded_module3" and (self.series!=12*self.nmodules or self.series_zones!=3*self.nmodules):
            raise ValueError("guarded_module3 requires12 physical series groups and3 archetypes per module")
        self.parallel_workers=_integer(config.get("parallel_workers",1),"parallel_workers")
        if self.parallel_workers>32:
            raise ValueError("parallel_workers must be1..32")
        self._actual_workers=min(self.parallel_workers,self.series_zones)
        self._pool=None;self._parallel_request_id=0;self._last_parallel_timing=None
        self.serial_multiplicity=(None if self.series_grouping=="guarded_module3" else self.series//self.series_zones)
        self.series_per_module=self.series//self.nmodules
        self.zones_per_module=self.series_zones//self.nmodules
        self.ncells=self.physical_cell_count=self.series*self.parallel
        self.bus_resistance_ohm=_finite(config.get("bus_resistance_ohm",0.),"bus resistance",0.)
        self.seed=_integer(config.get("seed",2026),"seed",0)
        self.current_bound=_finite(config.get("max_abs_cell_current_a",12.),"cell current bound",.01)
        self.calibration_path=Path(calibration_path or config.get("calibration_path",ROOT/"calibration/m50t_initial_state.json"))
        self.cohort_path=Path(cohort_path or config.get("cohort_path",ROOT/"datasets/m50t_parallel/source/cohort.json"))
        if not self.calibration_path.is_absolute():self.calibration_path=ROOT/self.calibration_path
        if not self.cohort_path.is_absolute():self.cohort_path=ROOT/self.cohort_path
        parameters,identity=build_calibrated_candidate(self.calibration_path)
        cohort=json.loads(self.cohort_path.read_text(encoding="utf-8"))
        provenance=cohort.get("source",{})
        provenance_file=self.cohort_path.parent/provenance.get("provenance_file","")
        if not provenance_file.is_file() or _sha(provenance_file)!=provenance.get("provenance_sha256"):
            raise ValueError("M50T measured cohort extraction provenance changed")
        self.nominal_cell_ah=float(parameters["Nominal cell capacity [A.h]"])
        self.nominal_pack_ah=self.nominal_cell_ah*self.parallel
        mesh={**MESH,**config.get("mesh",{})}
        thermal_conductance=config.get("cell_boundary_conductance_w_k")
        if thermal_conductance is not None:
            thermal_conductance=_finite(thermal_conductance,"cell thermal boundary conductance",1e-12)
        self._metadata={"model":"PyBaMM_DFN_composite_M50T_research",
            "target_cell":"LG_INR21700_M50T", "parameter_identity":identity,
            "series":self.series,"parallel":self.parallel,"modules":self.nmodules,
            "represented_physical_cells":self.ncells,
            "independently_solved_cells":self.series_zones*self.parallel_representatives,
            "series_zones":self.series_zones,"series_multiplicity":self.serial_multiplicity,
            "series_grouping":self.series_grouping,
            "parallel_representatives":self.parallel_representatives,
            "serial_coarsening":("initial weak/contact-R group guards plus real medoid with explicit1,1,10 weights; unresolved normal-group histories omitted" if self.series_grouping=="guarded_module3" else
                "none; every physical series group has its own parallel DFN group" if self.serial_multiplicity==1 else
                "explicit research-only repeated series groups; unresolved within-zone series variation"),
            "parallel_coarsening":"measured paired cohort, protected weak/cold/hot, thermal-stratified weighted representatives",
            "cohort_sha256":_sha(self.cohort_path),"calibration_sha256":_sha(self.calibration_path),
            "population_algorithm_sha256":_sha(Path(__file__).with_name("m50t_population.py")),
            "series_grouping_algorithm_sha256":_sha(Path(__file__).with_name("m50t_series_grouping.py")),
            "backend_code_sha256":_sha(Path(__file__)),
            "weighted_coupling_code_sha256":_sha(Path(__file__).with_name("weighted_parallel.py")),
            "ROM_seed_adapter_code_sha256":_sha(Path(__file__).with_name("m50t_rom_coupling.py")),
            "ROM_seed_predictor_code_sha256":_sha(Path(__file__).with_name("m50t_rom_predictor.py")),
            "ROM_local_graph_code_sha256":_sha(Path(__file__).with_name("m50t_rom.py")),
            "ROM_batch_kernel_code_sha256":_sha(Path(__file__).with_name("m50t_rom_batch.py")),
            "accepted_state_policy":"original_full_DFN_only; optional_ROM_current_seed_is_not_an_observation",
            "parallel_worker_code_sha256":_sha(Path(__file__).with_name("m50t_parallel_worker.py")),
            "native_batch_code_sha256":_sha(Path(__file__).with_name("m50t_native_batch.py")),
            "execution_code_sha256":_sha(Path(__file__).with_name("m50t_execution.py")),
            "shared_engine_code_sha256":_sha(Path(__file__).with_name("shared_engine.py")),
            "native_sei_plating":"disabled; externally supplied effective retention only",
            "thermal_coupling":"independent lumped representative cells; caller-supplied boundary temperature",
            "thermal_coefficients":"M50-family priors, not an identified M50T vehicle cooling system",
            "dcir_mapping":"only measured10s pulse-resistance spread mapped to contact R; absolute response not fitted",
            "SOC_reference":"nominal-Ah charge counting, not an identified M50T BMS SOC map",
            "efc_definition":"terminal charge+discharge Ah/(2*rated nominal pack Ah)",
            "real_vehicle_lifetime_validated":False,"BMS_SOH_estimator_added":False}
        physical={"series":self.series,"parallel":self.parallel,"modules":self.nmodules,
            "series_zones":self.series_zones,"parallel_representatives":self.parallel_representatives,
            "series_grouping":self.series_grouping,
            "seed":self.seed,"bus_resistance_ohm":self.bus_resistance_ohm,
            "max_abs_cell_current_a":self.current_bound,"mesh":mesh,
            "cell_boundary_conductance_w_k":thermal_conductance}
        if checkpoint is not None:
            validate_checkpoint(checkpoint)
            if checkpoint.get("engine")!="M50TPack":
                raise ValueError("Saved battery is not this M50T model/cohort/calibration; use a new battery ID")
            requested=copy.deepcopy(checkpoint["initial_config"])
        self.initial_config=requested
        initial_soc=_finite(requested.get("initial_soc_pct",60.),"initial SOC")/100
        soc_spread=_finite(requested.get("initial_soc_spread_pct",0.),"initial SOC spread",0.)/100
        initial_t=_finite(requested.get("initial_temperature_c",25.),"initial temperature")
        temperature_spread=_finite(requested.get("initial_temperature_spread_c",0.),"temperature spread",0.)
        if not 0<initial_soc-soc_spread<=initial_soc+soc_spread<1 or initial_t-temperature_spread<=-273.15:
            raise ValueError("Initial representative SOC/temperature outside supported physical bounds")
        initial_retention=_finite(requested.get("initial_capacity_retention",1.),"initial capacity retention")
        if not .1<=initial_retention<=1.05:raise ValueError("Initial retention outside0.1..1.05")
        self.initial_age_days=_finite(requested.get("initial_age_days",0.),"initial age days",0.)
        self.initial_efc=_finite(requested.get("initial_efc",0.),"initial EFC",0.)
        rng=np.random.default_rng(self.seed)
        # Generate the complete baseline population/SOC sequence before choosing
        # any archetype. A chosen source is exactly the corresponding baseline
        # group; it is never an average of unrelated series populations.
        original_count=self.series if self.series_grouping=="guarded_module3" else self.series_zones
        original_sources=[];original_socs=[]
        for original in range(original_count):
            original_sources.append(measured_population(cohort,self.parallel,self.seed+original,initial_t,temperature_spread))
            original_socs.append(initial_soc+float(rng.uniform(-soc_spread,soc_spread)))
        if self.series_grouping=="guarded_module3":
            series_plan,self.series_selection_metadata=guarded_module3(original_sources,original_socs,self.nmodules)
        else:
            series_plan=[{"source_index":zone,"source_physical_series_group_id":zone*self.serial_multiplicity+1,
                "module_id":zone//self.zones_per_module+1,"series_multiplicity":self.serial_multiplicity,
                "physical_series_group_ids":list(range(zone*self.serial_multiplicity+1,(zone+1)*self.serial_multiplicity+1)),
                "role":"independent_group" if self.serial_multiplicity==1 else "legacy_uniform_research_zone"}
                for zone in range(self.series_zones)]
            self.series_selection_metadata={"profile":"independent","selection_time":"none",
                "limitation":"parallel representative reduction remains; legacy smaller uniform zones repeat states"}
        self.zone_series_group_ids=[list(plan["physical_series_group_ids"]) for plan in series_plan]
        self.zone_serial_multiplicities=[plan["series_multiplicity"] for plan in series_plan]
        self._metadata["series_selection_metadata"]=copy.deepcopy(self.series_selection_metadata)
        self.signature=content_hash({"physical":physical,"metadata":self._metadata,"series_plan":series_plan})
        if checkpoint is not None and checkpoint.get("signature")!=self.signature:
            raise ValueError("Saved battery is not this M50T model/cohort/calibration; use a new battery ID")
        self.zones=[];self.engines=[];self.source_cell_ids=[];self.mapping=[]
        self.grouping_metadata=[];self.initial_representatives=[]
        template_cache={}
        saved_engines=checkpoint["cells"] if checkpoint is not None else None
        if saved_engines is not None and len(saved_engines)!=self.series_zones*self.parallel_representatives:
            raise ValueError("Incomplete M50T representative checkpoint")
        base_r=[]
        for zone,plan in enumerate(series_plan):
            source=original_sources[plan["source_index"]]
            grouping={}
            members=group_population(source,self.parallel_representatives,metadata=grouping)
            reps=representatives(source,members)
            zone_soc=original_socs[plan["source_index"]]
            zone_engines=[]
            for rep,membership in zip(reps,members):
                key=(zone_soc,rep["initial_temperature_c"],initial_retention)
                if key not in template_cache:
                    template_cache[key]=SharedDFNTemplate(parameters,identity=identity,
                        options=OPTIONS,mesh=mesh,empirical_aging=True,
                        initial_soc=zone_soc,initial_temperature_c=rep["initial_temperature_c"],
                        initial_capacity_retention=initial_retention,
                        thermal_boundary_conductance_w_k=thermal_conductance,
                        solver_settings={"options":{"num_threads":1,
                            "compile":self._compile_policy["compile_solver"]}})
                    self._template_backend_receipts.append(
                        verify_template_backend(template_cache[key],self._compile_policy))
                index=len(self.engines)
                engine=template_cache[key].create_cell(capacity_scale=rep["capacity_scale"],
                    checkpoint=saved_engines[index] if saved_engines is not None else None)
                self.engines.append(engine);zone_engines.append(engine)
                ids=[source[j]["source_cell_id"] for j in membership]
                self.source_cell_ids.append("|".join(ids))
                base_r.append(rep["extra_resistance_ohm"])
                self.initial_representatives.append(dict(rep,initial_soc=zone_soc))
                self.mapping.append({"independent_engine_id":index+1,"zone_id":zone+1,
                    "module_id":plan["module_id"],
                    "series_group":plan["source_physical_series_group_id"],
                    "source_physical_series_group_id":plan["source_physical_series_group_id"],
                    "physical_series_group_ids":list(plan["physical_series_group_ids"]),
                    "series_archetype_role":plan["role"],
                    "parallel_branch":len(zone_engines),"parallel_multiplicity":len(membership),
                    "series_multiplicity":plan["series_multiplicity"],
                    "represented_physical_cells":len(membership)*plan["series_multiplicity"],
                    "source_cell_ids":ids})
            zone_class=ROMAssistedParallelPack if self.rom_current_predictor else WeightedParallelPack
            seed_options={"prediction_policy":self.current_seed_policy} if self.rom_current_predictor else {}
            self.zones.append(zone_class(zone_engines,[len(g) for g in members],
                max_abs_cell_current_a=self.current_bound,use_native_batch=self.native_batch,**seed_options))
            self.grouping_metadata.append(grouping)
            progress(f"M50T DFN zone {zone+1}/{self.series_zones}: {len(zone_engines)} representatives, {plan['series_multiplicity']}S{self.parallel}P")
        self.base_extra_resistance_ohm=np.asarray(base_r,float)
        self.capacity_retention=np.full(len(self.engines),initial_retention)
        self.resistance_growth_ohm=np.zeros(len(self.engines))
        self.last_boundary_c=np.full(len(self.engines),initial_t)
        self.time_s=self.current_a=self.charge_ah=self.discharge_ah=0.
        self.mean_voltage_v=0.;self.last_step_diagnostics={};self._revision=0;self._state_cache=None
        self.mapping_sha256=content_hash(self.mapping)
        if checkpoint is not None:
            if checkpoint.get("mapping_sha256")!=self.mapping_sha256:
                raise ValueError("Saved representative membership/multiplicities differ")
            self._restore_pack_fields(checkpoint)
        self.mean_voltage_v=self.state["pack_voltage_v"]
        # Execution policy is deliberately outside the physical signature. A
        # checkpoint created with1worker may continue with4, and vice versa.
        self._cell_fingerprints=[content_hash(e._fingerprint) for e in self.engines]
        self._zone_chunks=[list(range(left,right)) for left,right in (
            (int(chunk[0]),int(chunk[-1])+1) for chunk in
            np.array_split(np.arange(self.series_zones),self._actual_workers))]
        self._worker_common=dict(calibration_path=str(self.calibration_path),mesh=mesh,
            thermal_conductance=thermal_conductance,initial_capacity_retention=initial_retention,
            compile_policy=copy.deepcopy(self._compile_policy),rom_current_predictor=self.rom_current_predictor,
            current_seed_policy=self.current_seed_policy)

    @property
    def age_days(self):return self.initial_age_days+self.time_s/86400

    @property
    def efc(self):return self.initial_efc+(self.charge_ah+self.discharge_ah)/(2*self.nominal_pack_ah)

    @property
    def execution_policy(self):
        return {"method":("serialized_shared_DFN_graphs" if self.parallel_workers==1 else
                          "persistent_spawn_processes_fixed_series_zone_chunks"),
                "workers":self.parallel_workers,"actual_workers":self._actual_workers,
                "independently_solved_cells":len(self.engines),"physical_cells":self.ncells,
                "series_grouping":self.series_grouping,
                "zone_serial_multiplicities":list(self.zone_serial_multiplicities),
                "series_weight_in_KCL":False,"native_threads_per_solver":1,
                "accepted_state_owner":"parent_process","worker_count_changes_physical_identity":False,
                "native_batch_requested":self.native_batch,
                "ROM_current_seed_requested":self.rom_current_predictor,
                "current_seed_policy":self.current_seed_policy if self.rom_current_predictor else "original_previous_currents",
                "ROM_physical_state_commits":False,
                "native_execution":public_execution_policy(self._compile_policy,self._template_backend_receipts)}

    def _ensure_pool(self):
        if self._pool is not None and not self._pool.closed:return False
        chunks=[]
        for indices in self._zone_chunks:
            descriptors=[]
            for index in indices:
                zone=self.zones[index];left=index*self.parallel_representatives
                descriptors.append(dict(zone_id=index,weights=zone.weights.astype(int).tolist(),
                    circuit_options=dict(voltage_tolerance_v=zone.voltage_tolerance_v,
                        current_tolerance_a=zone.current_tolerance_a,max_iterations=zone.max_iterations,
                        max_abs_cell_current_a=zone.current_bound,slope_probe_a=zone.slope_probe_a,
                        use_native_batch=zone.use_native_batch),
                    cells=[dict(initial_soc=rep["initial_soc"],initial_temperature_c=rep["initial_temperature_c"],
                                capacity_scale=rep["capacity_scale"],fingerprint=fingerprint)
                           for rep,fingerprint in zip(
                               self.initial_representatives[left:left+self.parallel_representatives],
                               self._cell_fingerprints[left:left+self.parallel_representatives])]))
            chunks.append(descriptors)
        self._pool=M50TProcessPool(self._worker_common,chunks)
        return True

    def _parallel_step_zones(self,dt,current,ambient,retention,growth,boundary):
        """Workers propose numeric states; parent validates all before commit."""
        started=time.perf_counter();started_pool=self._ensure_pool()
        self._parallel_request_id+=1
        batches=[]
        for indices in self._zone_chunks:
            jobs=[]
            for index in indices:
                left=index*self.parallel_representatives;right=left+self.parallel_representatives
                jobs.append(dict(zone_id=index,accepted=export_zone(self.zones[index],self._cell_fingerprints[left:right]),
                    dt=dt,current_a=current,ambient_c=ambient,capacity_retention=retention[left:right].copy(),
                    extra_resistance_ohm=(self.base_extra_resistance_ohm[left:right]+growth[left:right]).copy(),
                    boundary_temperatures_c=boundary[left:right].copy()))
            batches.append(jobs)
        replies=self._pool.run_batches(batches,self._parallel_request_id)
        returned=[r for reply in replies for r in reply["zones"]]
        if len(returned)!=len(self.zones) or sorted(r["zone_id"] for r in returned)!=list(range(len(self.zones))):
            raise WorkerProtocolError("Worker zone result set differs from the parent pack")
        returned.sort(key=lambda r:r["zone_id"])
        staged=[];results=[]
        for index,reply in enumerate(returned):
            zone=self.zones[index];left=index*self.parallel_representatives;right=left+self.parallel_representatives
            payload=reply["accepted"]
            candidate=prepare_zone(zone,payload,self._cell_fingerprints[left:right])
            scalars=candidate["scalars"]
            if (abs(scalars["time_s"]-(zone.time_s+dt))>1e-7
                    or abs(scalars["current_a"]-current)>zone.current_tolerance_a
                    or abs(scalars["charge_ah"]-(zone.charge_ah+max(-current,0.)*dt/3600))>1e-10
                    or abs(scalars["discharge_ah"]-(zone.discharge_ah+max(current,0.)*dt/3600))>1e-10
                    or candidate["accepted_steps"]!=zone.accepted_steps+1):
                raise WorkerProtocolError("Worker terminal counters or accepted clock differ")
            cell_states=[]
            for j,(engine,cell) in enumerate(zip(zone.engines,candidate["candidates"])):
                amperes=float(candidate["currents"][j]);k=left+j;inputs=cell["inputs"]
                expected_inputs={CURRENT_INPUT:amperes,AMBIENT_INPUT:float(boundary[k])+273.15,
                    AREA_INPUT:engine.base_interfaces*float(retention[k]),
                    CONTACT_INPUT:engine.base_contact_ohm+float(self.base_extra_resistance_ohm[k]+growth[k])}
                if any(not math.isclose(inputs[name],value,rel_tol=1e-13,abs_tol=1e-12)
                       for name,value in expected_inputs.items()):
                    raise WorkerProtocolError("Worker input state differs from the requested physical interval")
                expected_counters=dict(engine._counters);ah=amperes*dt/3600
                expected_counters["accepted_steps"]+=1;expected_counters["net_discharge_ah"]+=ah
                expected_counters["discharge_ah"]+=max(ah,0.);expected_counters["charge_ah"]+=max(-ah,0.)
                expected_counters["throughput_ah"]+=abs(ah)
                if any(not math.isclose(cell["counters"][name],value,rel_tol=1e-12,abs_tol=1e-12)
                       for name,value in expected_counters.items()):
                    raise WorkerProtocolError("Worker cell Ah counters differ from signed accepted current")
                cell_states.append(engine.preview_state(cell))
            if np.ptp([s["voltage_v"] for s in cell_states])>zone.voltage_tolerance_v:
                raise WorkerProtocolError("Worker proposed cells violate common endpoint voltage")
            heat=np.asarray(reply["mean_heat_to_boundary_w_by_engine"],dtype=float)
            if heat.shape!=(self.parallel_representatives,) or not np.isfinite(heat).all():
                raise WorkerProtocolError("Worker interval heat is incomplete or nonfinite")
            staged.append(candidate)
            results.append(dict(candidate["diagnostics"],mean_heat_to_boundary_w_by_engine=heat.tolist()))
        # No parent engine or zone counter has advanced until all worker
        # results and all observables satisfy the original circuit constraints.
        for zone,candidate in zip(self.zones,staged):commit_zone(zone,candidate)
        self._last_parallel_timing=dict(dispatch_wall_seconds=time.perf_counter()-started,
            worker_compute_seconds=[r["compute_seconds"] for r in replies],
            worker_setup_seconds=[r["setup_seconds"] for r in self._pool.receipts],
            pool_startup_wall_seconds=self._pool.startup_wall_seconds if started_pool else 0.,
            pool_started_this_step=started_pool,worker_process_ids=list(self._pool.process_ids))
        return results

    def _vector(self,value,default,name):
        if value is None:return np.asarray(default,float).copy()
        if np.isscalar(value):result=np.full(len(self.engines),_finite(value,name))
        else:result=np.array([_finite(v,name) for v in value],float)
        if result.shape!=(len(self.engines),) or not np.isfinite(result).all():
            raise ValueError(name+" requires one value per representative")
        return result

    @property
    def state(self):
        if self._state_cache is not None:return copy.deepcopy(self._state_cache)
        cells=[];groups=[None]*self.series;modules=[]
        for zone,pack in enumerate(self.zones):
            zs=pack.state
            for physical_id in self.zone_series_group_ids[zone]:
                groups[physical_id-1]=zs["pack_voltage_v"]
            offset=zone*self.parallel_representatives
            for j,s in enumerate(zs["cells"]):
                index=offset+j;mapping=self.mapping[index]
                physical_soc=s.get("soc_electrode_reference")
                if physical_soc is None:physical_soc=s["reference_soc"]
                cells.append(dict(mapping,cell_id=index+1,voltage_v=s["voltage_v"],
                    current_a=s["cell_current_a"],temperature_c=s["temperature_c"],
                    soc_pct=100*physical_soc,capacity_ah=self.engines[index].nominal_capacity_ah*self.capacity_retention[index],
                    capacity_retention=float(self.capacity_retention[index]),
                    source_cell_id=self.source_cell_ids[index]))
        for module in range(self.nmodules):
            subset=[c for c in cells if c["module_id"]==module+1]
            weight=np.array([c["represented_physical_cells"] for c in subset],float)
            weighted=lambda key:float(weight@np.array([c[key] for c in subset])/sum(weight))
            a=module*self.series_per_module;b=a+self.series_per_module
            modules.append({"module_id":module+1,"temperature_c":weighted("temperature_c"),
                "temperature_min_c":min(c["temperature_c"] for c in subset),
                "temperature_max_c":max(c["temperature_c"] for c in subset),
                "voltage_v":float(np.mean(groups[a:b])),"module_total_voltage_v":float(sum(groups[a:b])),
                "soc_coulomb_reference_pct":weighted("soc_pct"),"sei_capacity_loss_ah":0.,
                "net_discharge_ah":float(weight@np.array([self.engines[c["independent_engine_id"]-1]._counters["net_discharge_ah"] for c in subset])/sum(weight)),
                "represented_physical_cells":self.series_per_module*self.parallel})
        weights=np.array([c["represented_physical_cells"] for c in cells],float)
        mean_soc=float(weights@np.array([c["soc_pct"] for c in cells])/sum(weights))
        self._state_cache={"time_s":self.time_s,"pack_voltage_v":float(sum(groups)-self.current_a*self.bus_resistance_ohm),
            "pack_current_a":self.current_a,"group_voltages_v":groups,"cells":cells,"modules":modules,
            "soc_reference_pct":mean_soc,"soc_coulomb_reference_pct":mean_soc,
            "capacity_soh_model_pct":float(100*(weights@self.capacity_retention)/sum(weights)),
            "bms_soh_pct":None,"soh_estimation_status":"no_M50T_SOH_estimator_added",
            "cumulative_charge_ah":self.charge_ah,"cumulative_discharge_ah":self.discharge_ah,
            "age_days":self.age_days,"efc":self.efc,
            "physical_cell_temperature_min_c":min(c["temperature_c"] for c in cells),
            "physical_cell_temperature_max_c":max(c["temperature_c"] for c in cells),
            "physical_cell_soc_min_pct":min(c["soc_pct"] for c in cells),
            "physical_cell_soc_max_pct":max(c["soc_pct"] for c in cells),
            "extrema_basis":("initial protected group states and normal medoids; unknown within-normal-group/parallel-cluster extrema omitted" if self.series_grouping=="guarded_module3" else
                "every series group solved; unresolved within-parallel-cluster extrema omitted" if self.serial_multiplicity==1 else
                "representative states; unresolved within-series-zone/parallel-cluster extrema omitted"),
            "_metadata":self._metadata}
        return copy.deepcopy(self._state_cache)

    def runtime_snapshot(self):
        return {"zones":[z.runtime_snapshot() for z in self.zones],
            "fields":(self.time_s,self.current_a,self.charge_ah,self.discharge_ah,self.mean_voltage_v),
            "capacity_retention":self.capacity_retention.copy(),"resistance_growth_ohm":self.resistance_growth_ohm.copy(),
            "last_boundary_c":self.last_boundary_c.copy(),"diagnostics":copy.deepcopy(self.last_step_diagnostics)}

    def restore_runtime(self,saved):
        for zone,state in zip(self.zones,saved["zones"]):zone.restore_runtime(state)
        self.time_s,self.current_a,self.charge_ah,self.discharge_ah,self.mean_voltage_v=saved["fields"]
        for name in ("capacity_retention","resistance_growth_ohm","last_boundary_c"):
            setattr(self,name,saved[name].copy())
        self.last_step_diagnostics=copy.deepcopy(saved["diagnostics"]);self._state_cache=None

    def step_current(self,dt,current_a,ambient_c,*,boundary_temperatures_c=None,capacity_retention=None,extra_resistance_ohm=None):
        dt=_finite(dt,"interval",1e-12);current=_finite(current_a,"pack current");ambient=_finite(ambient_c,"ambient temperature")
        if ambient<=-273.15:raise ValueError("Ambient temperature outside physical range")
        retention=self._vector(capacity_retention,self.capacity_retention,"capacity retention")
        growth=self._vector(extra_resistance_ohm,self.resistance_growth_ohm,"additional resistance")
        boundary=self._vector(boundary_temperatures_c,np.full(len(self.engines),ambient),"thermal boundary")
        if np.any((retention<.1)|(retention>1.05)) or np.any(growth<0) or np.any(boundary<=-273.15):
            raise ValueError("Effective property state outside supported range")
        saved=self.runtime_snapshot();results=[];heat=[]
        try:
            if self.parallel_workers>1:
                results=self._parallel_step_zones(dt,current,ambient,retention,growth,boundary)
            else:
                for zone,pack in enumerate(self.zones):
                    left=zone*self.parallel_representatives;right=left+self.parallel_representatives
                    result=pack.step_current(dt,current,ambient,
                        capacity_retention=retention[left:right],
                        extra_resistance_ohm=self.base_extra_resistance_ohm[left:right]+growth[left:right],
                        boundary_temperatures_c=boundary[left:right])
                    results.append(result)
            for result in results:
                heat.extend(result["mean_heat_to_boundary_w_by_engine"])
            self.time_s+=dt;self.current_a=current
            self.discharge_ah+=max(current,0.)*dt/3600;self.charge_ah+=max(-current,0.)*dt/3600
            self.capacity_retention=retention;self.resistance_growth_ohm=growth;self.last_boundary_c=boundary
            self._state_cache=None
            voltage=self.state["pack_voltage_v"]
            # Endpoint held-current quadrature is explicit, matching screened32P.
            self.mean_voltage_v=voltage
            weights=np.array([m["represented_physical_cells"] for m in self.mapping],float)
            self.last_step_diagnostics={"max_kcl_residual_a":max(r["kcl_residual_a"] for r in results),
                "max_common_voltage_residual_v":max(r["common_voltage_residual_v"] for r in results),
                "preview_integrations":sum(r.get("all_full_DFN_preview_integrations",r["preview_integrations"]) for r in results),
                "iterations":max(r["iterations"] for r in results),
                "current_seeded_zones":sum(bool(r.get("predictor_seed_used",False)) for r in results),
                "ROM_seeded_zones":sum(bool(r.get("predictor_seed_used",False)) and
                    r.get("rom_predictor",{}).get("role")=="approximate_parameter_envelope_initial_current_seed_only" for r in results),
                "ROM_baseline_retries":sum(bool(r.get("predictor_retry_baseline",False)) for r in results),
                "ROM_predictor_worker_seconds":sum(r.get("predictor_seconds",0.) for r in results),
                "mean_heat_to_boundary_w_by_engine":heat,
                "mean_heat_to_boundary_w_total":float(weights@np.array(heat)),
                "heat_quadrature":"DFN interval-integrated per-cell boundary heat; physical multiplicities applied only to total",
                "execution_policy":self.execution_policy}
            if self.parallel_workers>1:self.last_step_diagnostics["parallel_timing"]=self._last_parallel_timing
            return {**self.state,**copy.deepcopy(self.last_step_diagnostics)}
        except BaseException as error:
            self.restore_runtime(saved)
            if self.parallel_workers>1 and not isinstance(error,WorkerPhysicsRejected):
                self.close(terminate=True)
            raise

    def checkpoint(self):
        return seal_checkpoint({"schema_version":SCHEMA_VERSION,"engine":"M50TPack",
            "signature":self.signature,"initial_config":self.initial_config,
            "mapping_sha256":self.mapping_sha256,
            "cells":[e.checkpoint() for e in self.engines],
            "zone_states":[{"time_s":z.time_s,"current_a":z.current_a,
                "discharge_ah":z.discharge_ah,"charge_ah":z.charge_ah,"accepted_steps":z.accepted_steps,
                "currents":z._last_currents.tolist(),"diagnostics":z.last_diagnostics} for z in self.zones],
            "time_s":self.time_s,"current_a":self.current_a,"charge_ah":self.charge_ah,"discharge_ah":self.discharge_ah,
            "mean_voltage_v":self.mean_voltage_v,"capacity_retention":self.capacity_retention.tolist(),
            "resistance_growth_ohm":self.resistance_growth_ohm.tolist(),"last_boundary_c":self.last_boundary_c.tolist(),
            "last_step_diagnostics":self.last_step_diagnostics})

    def _restore_pack_fields(self,checkpoint):
        states=checkpoint["zone_states"]
        if len(states)!=len(self.zones):raise ValueError("Incomplete saved zone counters")
        for zone,saved in zip(self.zones,states):
            zone.time_s=float(saved["time_s"]);zone.current_a=float(saved["current_a"])
            zone.discharge_ah=float(saved["discharge_ah"]);zone.charge_ah=float(saved["charge_ah"])
            zone.accepted_steps=int(saved["accepted_steps"])
            zone._last_currents=np.asarray(saved["currents"],float);zone.last_diagnostics=copy.deepcopy(saved["diagnostics"])
        for field in ("time_s","current_a","charge_ah","discharge_ah","mean_voltage_v"):
            setattr(self,field,_finite(checkpoint[field],"saved "+field,0. if field in ("time_s","charge_ah","discharge_ah") else None))
        self.capacity_retention=self._vector(checkpoint["capacity_retention"],None,"saved retention")
        self.resistance_growth_ohm=self._vector(checkpoint["resistance_growth_ohm"],None,"saved resistance")
        self.last_boundary_c=self._vector(checkpoint["last_boundary_c"],None,"saved boundary")
        self.last_step_diagnostics=copy.deepcopy(checkpoint["last_step_diagnostics"])
        if any(abs(e.state["time_s"]-self.time_s)>1e-7 for e in self.engines):
            raise ValueError("Saved representative times disagree with pack time")
        if (np.any((self.capacity_retention<.1)|(self.capacity_retention>1.05))
                or np.any(self.resistance_growth_ohm<0) or np.any(self.last_boundary_c<=-273.15)):
            raise ValueError("Invalid saved effective property state")
        for zone in self.zones:
            actual=np.array([e.state["cell_current_a"] for e in zone.engines])
            if (zone._last_currents.shape!=actual.shape
                    or not np.allclose(actual,zone._last_currents,rtol=0,atol=1e-9)
                    or abs(float(zone.weights@actual)-self.current_a)>zone.current_tolerance_a
                    or abs(zone.time_s-self.time_s)>1e-7
                    or abs(zone.discharge_ah-self.discharge_ah)>1e-8
                    or abs(zone.charge_ah-self.charge_ah)>1e-8
                    or zone.accepted_steps<0):
                raise ValueError("Saved zone current/counters disagree with accepted cell states")
        self._state_cache=None

    def close(self,terminate=False):
        """Join owned workers; closing never changes the accepted battery state."""
        if self._pool is not None:
            pool,self._pool=self._pool,None
            pool.close(terminate=terminate)

