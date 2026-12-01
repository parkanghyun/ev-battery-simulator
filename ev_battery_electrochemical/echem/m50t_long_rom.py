"""State-preserving long-run ROM engine with an explicitly corrected source graph."""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
from pathlib import Path

import numpy as np
import pybamm

from .checkpoint import SCHEMA_VERSION, content_hash, seal_checkpoint, validate_checkpoint
from .engine import AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT
from .m50t_rom import LocalDFNROM, ROMDomain, ROMDomainError
from .m50t_rom_batch import BatchedLocalDFNROM, batch_zoh_transition
from .m50t_rom_pack import ArrayBatchedLocalDFNROM, BatchedROMPack, _number

FORCING_CURRENTS = (-6., -3., 0., 3., 6.)
Q_RADIUS = .002
R_RADIUS = .0002
PARK_HORIZON_S = 600.
PARK_MAX_EXPERIMENTAL_STEP_S = 120.
PARK_PACK_CURRENT_A = .15
PARK_CURRENT_CHANGE_A = .02
PARK_CELL_CURRENT_A = .025
PARK_BOUNDARY_SPREAD_C = .30
PARK_TEMPERATURE_CHANGE_C = .025
PARK_RETENTION_CHANGE = 1e-5
PARK_RESISTANCE_CHANGE_OHM = 1e-8
PARK_SCALED_DEFECT_BUDGET = 2e-5


class MaterialBatch(ArrayBatchedLocalDFNROM):
    """Exact input forcing on the original graph, with a bounded frozen Jacobian."""
    def __init__(self, cells, backend=None):
        self.array_backend = backend
        if backend is None:
            BatchedLocalDFNROM.__init__(self, cells)
        else:
            super().__init__(cells, backend)

    def _mapped(self, name, y, u, rows=None):
        if self.array_backend is None:
            return BatchedLocalDFNROM._mapped(self, name, y, u, rows)
        return super()._mapped(name, y, u, rows)

    def _consistent(self, x, u, guess):
        if self.array_backend is None:
            return BatchedLocalDFNROM._consistent(self, x, u, guess)
        return super()._consistent(x, u, guess)

    def _check_inputs(self, u, times):
        i = u[:,self._indices[CURRENT_INPUT]]
        boundary = u[:,self._indices[AMBIENT_INPUT]]
        q = u[:,self._indices[AREA_INPUT]]/self.base_interfaces
        resistance = u[:,self._indices[CONTACT_INPUT]]-self.base_contact_ohm
        if (np.any(i < self._domain_current_min_a-1e-12) or np.any(i > self._domain_current_max_a+1e-12)
                or np.any(times < self._anchor_time) or np.any(times-self._anchor_time > self._domain_max_horizon_s+1e-10)
                or np.any(boundary <= 0.) or np.any(np.abs(boundary-self._u0[:,self._indices[AMBIENT_INPUT]]) > self._domain_temperature_radius_c+1e-10)
                or np.any((q < .1-1e-12)|(q > 1.05+1e-12)) or np.any(resistance < -1e-12)
                or np.any(np.abs(q-self._anchor_retention) > Q_RADIUS+1e-12)
                or np.any(np.abs(resistance-self._anchor_extra_r) > R_RADIUS+1e-12)):
            raise ROMDomainError("Long ROM inputs left the current local operator envelope")

    def _state(self, reduced, u, counters, times):
        area=self._indices[AREA_INPUT]
        if np.array_equal(u[:,area],self._u0[:,area]):
            state=super()._state(reduced,u,counters,times)
        else:
            # Compare the evolved and anchor concentrations at the same area.
            reference=self._mapped("_inventory",np.concatenate((self._anchor_x,self._anchor_z),axis=1),u)
            if not np.isfinite(reference).all():raise ROMDomainError("Invalid same-material lithium reference")
            view=copy.copy(self);view._anchor_inventory=reference
            state=BatchedLocalDFNROM._state(view,reduced,u,counters,times)
            state["lithium_inventory_area_definition_delta_mol"]=reference[:,0]-self._anchor_inventory[:,0]
        if hasattr(self,"_origin_inventory"):
            x=self._anchor_x+self._scale*np.einsum("ndr,nr->nd",self._basis,reduced,optimize=True)
            fixed=self._mapped("_inventory",np.concatenate((x,self._anchor_z),axis=1),self._origin_inventory_inputs)[:,0]
            residual=fixed-self._origin_inventory
            if not np.isfinite(fixed).all() or np.any(np.abs(residual)>np.maximum(1e-12,np.abs(self._origin_inventory)*1e-10)):
                raise ROMDomainError("Lithium inventory at fixed origin geometry is not conserved")
            state.update(fixed_geometry_lithium_mol=fixed,fixed_geometry_lithium_residual_mol=residual)
        return state

    def _transition(self, dt):
        if dt not in self._transitions:
            self._transitions[dt]=batch_zoh_transition(self._a,dt)
            if len(self._transitions)>32:self._transitions.popitem(last=False)
        self._transitions.move_to_end(dt)
        return self._transitions[dt]

    def _material_forcing(self, u):
        key=u.tobytes()
        if key not in self._forcing_cache:
            algebraic=self._consistent(self._anchor_x,u,self._anchor_z)
            full=self._mapped("_f",np.concatenate((self._anchor_x,algebraic),axis=1),u)/self._scale
            self._forcing_cache[key]=np.einsum("ndr,nd->nr",self._basis,full,optimize=True)
            if len(self._forcing_cache)>128:self._forcing_cache.popitem(last=False)
        self._forcing_cache.move_to_end(key)
        return self._forcing_cache[key]

    def park_scaled_defects(self, dt, candidate):
        """Measure retained and full-state RHS defects at three times in a trial."""
        u=candidate["inputs"]
        forcing=self._material_forcing(u)
        phi,gamma,_,_=self._transition(dt/2.)
        middle=np.einsum("nij,nj->ni",phi,self._z,optimize=True)
        middle+=np.einsum("nij,nj->ni",gamma,forcing,optimize=True)
        retained_maximum=full_maximum=0.
        for z in (self._z,middle,candidate["z"]):
            original=self._mapped("_f",self._decode(z,u),u)/self._scale
            reduced_rate=np.einsum("nij,nj->ni",self._a,z,optimize=True)+forcing
            reconstructed=np.einsum("ndr,nr->nd",self._basis,reduced_rate,optimize=True)
            projected=np.einsum("ndr,nd->nr",self._basis,original,optimize=True)
            retained=float(np.max(np.abs(projected-reduced_rate)))
            full=float(np.max(np.abs(original-reconstructed)))
            if not np.isfinite([retained,full]).all():
                raise ROMDomainError("Nonfinite parked ROM differential defect")
            retained_maximum=max(retained_maximum,retained)
            full_maximum=max(full_maximum,full)
        return retained_maximum*dt,full_maximum*dt

    def preview_step(self, dt, currents_a, ambient_c, *, capacity_retention=1., extra_resistance_ohm=0.):
        dt = _number(dt, "interval")
        if not 0 < dt <= float(np.min(self._domain_max_step_s)):
            raise ROMDomainError("Long ROM internal step exceeds its integration bound")
        i = self._vector(currents_a,"current")
        ambient = self._vector(ambient_c,"boundary temperature")
        q = self._vector(capacity_retention,"retention")
        resistance = self._vector(extra_resistance_ohm,"resistance")
        u = self._u0.copy()
        u[:,self._indices[CURRENT_INPUT]] = i
        u[:,self._indices[AMBIENT_INPUT]] = ambient+273.15
        u[:,self._indices[AREA_INPUT]] = self.base_interfaces*q
        u[:,self._indices[CONTACT_INPUT]] = self.base_contact_ohm+resistance
        times = self._times+dt
        self._check_inputs(u,times)
        phi,gamma,mean_phi,mean_gamma=self._transition(dt)
        forcing=self._material_forcing(u)
        multiply=lambda a,x:np.einsum("nij,nj->ni",a,x,optimize=True)
        reduced=multiply(phi,self._z)+multiply(gamma,forcing)
        average=multiply(mean_phi,self._z)+multiply(mean_gamma,forcing)
        counters=self._counters.copy();ah=i*dt/3600
        counters[:,0]+=1;counters[:,1]+=ah;counters[:,2]+=np.maximum(ah,0.)
        counters[:,3]+=np.maximum(-ah,0.);counters[:,4]+=np.abs(ah)
        state=self._state(reduced,u,counters,times)
        mean_x=self._anchor_x+self._scale*np.einsum("ndr,nr->nd",self._basis,average,optimize=True)
        temperature=self._mapped("_observer",np.concatenate((mean_x,self._anchor_z),axis=1),u)[:,1]-273.15
        result=dict(owner=self,revision=self._revision,z=reduced,inputs=u,counters=counters,times=times,
            state=state,mean_temperature_c=temperature,
            mean_heat_to_boundary_w=self.thermal_boundary_conductance_w_k*(temperature-ambient),token=object())
        self._receipts[result["token"]]=(self._epoch,self._candidate_digest(result))
        if len(self._receipts)>128:self._receipts.popitem(last=False)
        return result

    def restore_runtime(self, snapshot):
        z,u,counters,times=(np.asarray(snapshot[key],float) for key in ("z","inputs","counters","times"))
        if (tuple(x.shape for x in (z,u,counters,times)) != tuple(x.shape for x in (self._z,self._u,self._counters,self._times))
                or not all(np.isfinite(x).all() for x in (z,u,counters,times))
                or type(snapshot["revision"]) is not int or snapshot["revision"]<0):
            raise ValueError("Incomplete long ROM snapshot")
        self._check_inputs(u,times)
        tolerance=1e-12+2e-11*counters[:,4]
        if (np.any(counters[:,[0,2,3,4]]<0.) or np.any(counters[:,0]!=np.floor(counters[:,0]))
                or np.any(np.abs(counters[:,1]-counters[:,2]+counters[:,3])>tolerance)
                or np.any(np.abs(counters[:,4]-counters[:,2]-counters[:,3])>tolerance)):
            raise ValueError("Inconsistent cumulative cell Ah in saved long ROM")
        state=self._state(z,u,counters,times)
        self._z=z.copy();self._u=u.copy();self._counters=counters.copy();self._times=times.copy()
        self._revision=snapshot["revision"];self._state_cache=state;self._receipts.clear();self._epoch+=1


class LongROMPack:
    """Reanchor the accepted concentration state; never restart from SOC alone."""
    @classmethod
    def from_pack(cls, source, *, backend="jax_cpu", horizon_s=120., checkpoint=None, order=16,
                  park_max_step_s=None):
        from .m50t_conservative_electrolyte import conservative_template_from, conservative_electrolyte_identity
        if backend not in ("jax_cpu", "jax_gpu", "casadi") or not 0 < _number(horizon_s,"local horizon") <= 120.:
            raise ValueError("Invalid long ROM execution profile")
        if source.time_s != 0.:
            raise ValueError("Long ROM needs a new origin, not an existing production battery history")
        obj=cls.__new__(cls)
        obj._normal_horizon_s=float(horizon_s)
        obj._normal_step_s=min(10.,obj._normal_horizon_s)
        obj.park_max_step_s=(None if park_max_step_s is None else
                            _number(park_max_step_s,"parked ROM interval limit"))
        if (obj.park_max_step_s is not None
                and not obj._normal_step_s < obj.park_max_step_s <= PARK_MAX_EXPERIMENTAL_STEP_S):
            raise ValueError("Invalid guarded parked ROM interval limit")
        obj.domain=ROMDomain(current_min_a=-source.current_bound,current_max_a=source.current_bound,
                            max_step_s=obj.park_max_step_s or obj._normal_step_s,
                            max_horizon_s=(PARK_HORIZON_S if obj.park_max_step_s is not None
                                           else obj._normal_horizon_s))
        obj.order=order;obj.backend_name=backend
        obj.sources=[];templates={}
        resistance=source.base_extra_resistance_ohm+source.resistance_growth_ohm
        for original,representative,r in zip(source.engines,source.initial_representatives,resistance,strict=True):
            template=templates.get(id(original.template))
            if template is None:
                template=conservative_template_from(original.template)
                templates[id(original.template)]=template
            cell=template.create_cell(capacity_scale=representative["capacity_scale"])
            # Contact-R contributes only I*R at the terminal. At the actual
            # zero-current origin the already consistent state stays unchanged.
            inputs=dict(cell._inputs)
            if inputs[CURRENT_INPUT] != 0.:raise ValueError("Expected zero-current conservative origin")
            inputs[CONTACT_INPUT]=cell.base_contact_ohm+float(r)
            old=cell._accepted_solution
            cell._inputs=inputs
            cell._accepted_solution=pybamm.Solution([old.t.copy()],[np.asarray(old.all_ys[-1]).copy()],
                cell.simulation.built_model,inputs,all_yps=[np.asarray(old.all_yps[-1]).copy()])
            cell._cached_solution=cell._cached_inputs=cell._cached_observables=None
            cell._assert_solution(cell._accepted_solution)
            obj.sources.append(cell)
        rows=[LocalDFNROM.from_cell(c,domain=obj.domain,order=order,forcing_currents_a=FORCING_CURRENTS,
                                   anchor_current_a=0.,compile_online=False) for c in obj.sources]
        obj.array_backend=None
        if backend in ("jax_cpu", "jax_gpu"):
            from .m50t_rom_array_backend import M50TROMArrayBackend
            obj.array_backend=M50TROMArrayBackend.from_cell(
                rows[0], capacity_rows=len(rows), device=backend.removeprefix("jax_"))
        batch=obj._batch_factory(rows)
        obj._inventory_inputs=batch._u.copy()
        obj._inventory_reference=batch._anchor_inventory[:,0].copy()
        obj._attach_inventory_guard(batch)
        obj._local=BatchedROMPack(batch,source)
        obj.identity=dict(model="M50T_state_preserving_conservative_long_ROM_v1",origin=source.signature,
            corrected_graph=conservative_electrolyte_identity(),initial_operator=batch._fingerprint,
            backend=backend,horizon_s=horizon_s,order=order,implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if obj.park_max_step_s is not None:
            obj.identity["park_policy"]=dict(max_step_s=obj.park_max_step_s,max_horizon_s=PARK_HORIZON_S,
                pack_current_a=PARK_PACK_CURRENT_A,cell_current_a=PARK_CELL_CURRENT_A,
                current_change_a=PARK_CURRENT_CHANGE_A,thermal_spread_c=PARK_BOUNDARY_SPREAD_C,
                temperature_change_c=PARK_TEMPERATURE_CHANGE_C,retention_change=PARK_RETENTION_CHANGE,
                resistance_change_ohm=PARK_RESISTANCE_CHANGE_OHM,
                projected_scaled_defect_budget=PARK_SCALED_DEFECT_BUDGET,
                defect_sample_fractions=[0.,.5,1.],full_state_defect_diagnostic_only=True,
                calibrated_error_bound=False)
        obj._local._metadata.update(model=obj.identity["model"],conservative_electrolyte=obj.identity["corrected_graph"],
            long_horizon_or_lifetime_qualified=False,checkpoint_scope="anchor_and_reduced_state_with_continuous_physical_history")
        obj._initial_local=copy.copy(obj._local)
        obj._initial_runtime=obj._local.runtime_snapshot()
        obj._anchor=None;obj.reanchor_count=0;obj.last_reanchor=None
        if checkpoint is not None:obj.restore_checkpoint(checkpoint)
        return obj

    def _batch_factory(self, cells):return MaterialBatch(cells,self.array_backend)

    def _attach_inventory_guard(self,batch):
        batch._origin_inventory=self._inventory_reference
        batch._origin_inventory_inputs=self._inventory_inputs
        batch._state_cache=None

    def __getattr__(self,name):
        if name.startswith("_"):raise AttributeError(name)
        return getattr(self._local,name)

    @property
    def _metadata(self):return self._local._metadata

    @property
    def age_days(self):return self._local.initial_age_days+self.time_s/86400

    @property
    def efc(self):return self._local.initial_efc+(self.charge_ah+self.discharge_ah)/(2*self.nominal_pack_ah)

    @property
    def execution_policy(self):
        return dict(backend=self.backend_name,independent_ROM_states=self.batch.count,
                    independent_DFN_integrations=0,local_horizon_s=self._normal_horizon_s,
                    park_policy=copy.deepcopy(self.identity.get("park_policy")),
                    reanchors=self.reanchor_count,validated_lifetime=False)

    @staticmethod
    def _fork(local,batch,q,growth):
        staged=copy.copy(local);staged.batch=batch
        staged.capacity_retention=q.copy();staged.resistance_growth_ohm=growth.copy()
        staged._receipts=OrderedDict();staged._state_cache=None
        staged._fingerprint=content_hash(dict(origin_mapping=local.mapping_sha256,operator=batch._fingerprint))
        return staged

    def step_current(self,dt,current_a,ambient_c,*,boundary_temperatures_c=None,
                     capacity_retention=None,extra_resistance_ohm=None):
        return self._step_current(dt,current_a,ambient_c,boundary_temperatures_c,
                                  capacity_retention,extra_resistance_ohm,parked=False)

    def step_park_current(self,dt,current_a,ambient_c,*,boundary_temperatures_c=None,
                          capacity_retention=None,extra_resistance_ohm=None):
        """Attempt a longer held interval in settled, near-isothermal OFF parking."""
        return self._step_current(dt,current_a,ambient_c,boundary_temperatures_c,
                                  capacity_retention,extra_resistance_ohm,parked=True)

    def _step_current(self,dt,current_a,ambient_c,boundary_temperatures_c,capacity_retention,
                      extra_resistance_ohm,*,parked):
        from .m50t_rom_reanchor_batch import build_reanchored_batch
        dt=_number(dt,"interval");current=_number(current_a,"current");ambient=_number(ambient_c,"ambient")
        step_limit=self.park_max_step_s if parked else self._normal_step_s
        if step_limit is None or not 0 < dt <= step_limit:
            raise ROMDomainError("Split this interval before the long ROM step")
        old=self._local;batch=old.batch
        q=old._vector(capacity_retention,old.capacity_retention,"retention")
        growth=old._vector(extra_resistance_ohm,old.resistance_growth_ohm,"resistance")
        boundary=old._vector(boundary_temperatures_c,np.full(batch.count,ambient),"boundary")
        if np.any((q<.1)|(q>1.05)) or np.any(growth<0.) or np.any(boundary<=-273.15):
            raise ValueError("Invalid effective battery materials or thermal boundary")
        resistance=old.base_extra_resistance_ohm+growth
        if abs(current)>old.parallel*old.current_bound:raise ROMDomainError("Pack current exceeds physical branch bounds")
        before_temperature=None
        if parked:
            start=batch.state
            before_temperature=start["temperature_c"]
            if (not 0. <= current <= PARK_PACK_CURRENT_A or not 0. <= old.current_a <= PARK_PACK_CURRENT_A
                    or abs(current-old.current_a)>PARK_CURRENT_CHANGE_A
                    or np.any(np.abs(start["cell_current_a"])>PARK_CELL_CURRENT_A)
                    or np.any(np.abs(before_temperature-boundary)>PARK_BOUNDARY_SPREAD_C)
                    or np.any(np.abs(boundary-ambient)>PARK_BOUNDARY_SPREAD_C)
                    or np.any(np.abs(q-old.capacity_retention)>PARK_RETENTION_CHANGE)
                    or np.any(np.abs(growth-old.resistance_growth_ohm)>PARK_RESISTANCE_CHANGE_OHM)):
                raise ROMDomainError("OFF parking is outside the settled long-interval envelope")
        guess=old._project_kcl(batch._u[:,batch._indices[CURRENT_INPUT]],current).reshape(-1)
        projected_soc=batch.initial_soc-(batch._counters[:,1]+guess*dt/3600)/batch.nominal_capacity_ah
        horizon=PARK_HORIZON_S if parked else self._normal_horizon_s
        reanchor=(np.any(batch._times+dt-batch._anchor_time>horizon+1e-10)
            or np.any(np.abs(projected_soc-batch._anchor_soc)>batch._domain_soc_radius_fraction)
            or np.any(np.abs(q-batch._anchor_retention)>Q_RADIUS)
            or np.any(np.abs(resistance-batch._anchor_extra_r)>R_RADIUS)
            or np.any(np.abs(boundary+273.15-batch._u0[:,batch._indices[AMBIENT_INPUT]])>batch._domain_temperature_radius_c)
            or np.any(np.abs(current/old.parallel-batch._u0[:,batch._indices[CURRENT_INPUT]])>6.))
        anchor=self._anchor;receipt=None
        for attempt in range(2):
            if reanchor:
                batch,receipt,anchor=build_reanchored_batch(old.batch,self.sources,capacity_retention=q,
                    extra_resistance_ohm=resistance,boundary_temperatures_c=boundary,
                    batch_factory=self._batch_factory,domain=self.domain,order=self.order,
                    anchor_current_a=current/old.parallel,forcing_currents_a=FORCING_CURRENTS)
                self._attach_inventory_guard(batch)
            staged=self._fork(old,batch,q,growth)
            try:
                if parked:
                    candidate=staged.preview_step_current(dt,current,ambient,boundary_temperatures_c=boundary)
                    proposed=candidate["batch"]
                    if (np.any(np.abs(proposed["state"]["cell_current_a"])>PARK_CELL_CURRENT_A)
                            or np.any(np.abs(proposed["state"]["temperature_c"]-before_temperature)
                                      >PARK_TEMPERATURE_CHANGE_C)):
                        raise ROMDomainError("OFF parking trial exceeded its branch or temperature movement limit")
                    defect,full_defect=batch.park_scaled_defects(dt,proposed)
                    if defect>PARK_SCALED_DEFECT_BUDGET:
                        raise ROMDomainError("OFF parking trial exceeded the projected DFN differential defect limit")
                    state=staged.commit_preview(candidate)
                    staged.last_step_diagnostics.update(park_long_interval_s=dt,
                        park_projected_scaled_defect=defect,park_full_scaled_defect=full_defect,
                        park_projected_scaled_defect_limit=PARK_SCALED_DEFECT_BUDGET)
                else:
                    state=staged.step_current(dt,current,ambient,boundary_temperatures_c=boundary)
            except ROMDomainError as exc:
                if reanchor or attempt or "SOC/temperature local domain" not in str(exc):raise
                reanchor=True
                continue
            self._local=staged;self._anchor=anchor
            if receipt is not None:self.reanchor_count+=1;self.last_reanchor=receipt
            return dict(state,**staged.last_step_diagnostics)
        raise AssertionError("Unreachable local retry state")

    step=step_current

    def runtime_snapshot(self):
        return (self,self._local,self._local._trusted_runtime_snapshot(),
                self._anchor,self.reanchor_count,self.last_reanchor)

    def restore_runtime(self,saved):
        owner,local,runtime,anchor,count,receipt=saved
        if owner is not self:raise ValueError("Foreign in-process long ROM rollback state")
        local._restore_trusted_runtime(runtime)
        self._local=local;self._anchor=anchor;self.reanchor_count=count;self.last_reanchor=receipt

    def checkpoint(self):
        return seal_checkpoint(dict(schema_version=SCHEMA_VERSION,engine="M50TLongROMPack",identity=self.identity,
            anchor=self._anchor,local=self._local.checkpoint(),reanchor_count=self.reanchor_count,
            last_reanchor=self.last_reanchor,retention=self.capacity_retention.tolist(),
            growth=self.resistance_growth_ohm.tolist()))

    def restore_checkpoint(self,saved):
        from .m50t_rom_reanchor_batch import restore_reanchored_batch
        validate_checkpoint(saved)
        if saved.get("engine")!="M50TLongROMPack" or saved.get("identity")!=self.identity:
            raise ValueError("Checkpoint belongs to a different long ROM or corrected source graph")
        count=saved["reanchor_count"];anchor=saved["anchor"]
        if type(count) is not int or count<0 or (anchor is None)!=(count==0):
            raise ValueError("Incomplete long ROM anchor lineage")
        initial=self._initial_local
        q=initial._vector(saved["retention"],initial.capacity_retention,"retention")
        growth=initial._vector(saved["growth"],initial.resistance_growth_ohm,"resistance")
        if anchor is None:
            batch=copy.copy(initial.batch)
            batch._receipts=OrderedDict()
        else:
            batch=restore_reanchored_batch(anchor,self.sources,batch_factory=self._batch_factory)
        self._attach_inventory_guard(batch)
        staged=self._fork(initial,batch,q,growth)
        # The initial state (before its first step) has the initial pack identity.
        if anchor is None and saved["local"]["fingerprint_sha256"]==initial._fingerprint:
            staged._fingerprint=initial._fingerprint
        staged.restore_checkpoint(saved["local"])
        u=staged.batch._u
        expected_area=staged.batch.base_interfaces*q
        expected_contact=staged.batch.base_contact_ohm+staged.base_extra_resistance_ohm+growth
        if (not np.allclose(u[:,staged.batch._indices[AREA_INPUT]],expected_area,rtol=0,atol=1e-12)
                or not np.allclose(u[:,staged.batch._indices[CONTACT_INPUT]],expected_contact,rtol=0,atol=1e-12)):
            raise ValueError("Saved effective materials disagree with accepted ROM inputs")
        self._local=staged;self._anchor=anchor;self.reanchor_count=count;self.last_reanchor=saved["last_reanchor"]

    def close(self):pass
