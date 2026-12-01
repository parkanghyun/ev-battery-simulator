"""Experimental fixed-property, state-preserving local-DFN ROM reanchoring.

Only the current reconstructed full concentration/thermal state is moved to a
new local coordinate origin. This is an approximate ROM state, never a newly
measured or fully integrated DFN state. Retention/contact-R changes remain out
of domain. This one-cell prototype does not qualify a100-cycle taxi simulation.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import math
from pathlib import Path

import numpy as np
import pybamm

from .checkpoint import SCHEMA_VERSION,content_hash,seal_checkpoint,validate_checkpoint
from .engine import AMBIENT_INPUT,CURRENT_INPUT
from .m50t_rom import LocalDFNROM,ROMDomain,ROMDomainError


class ReanchoredDFNROM:
    @classmethod
    def from_cell(cls,cell,*,order=16,domain=None,forcing_currents_a=(-3.,-1.,0.,1.,3.),
                  anchor_current_a=1.,compile_online=False,global_horizon_s=600.):
        if isinstance(global_horizon_s,bool) or not math.isfinite(global_horizon_s) or global_horizon_s<=0:
            raise ValueError("Experimental global ROM horizon must be positive and finite")
        obj=cls.__new__(cls)
        obj._origin=cell;obj._active_source=cell
        obj._options=dict(order=order,domain=domain or ROMDomain(),forcing_currents_a=tuple(forcing_currents_a),
                          anchor_current_a=anchor_current_a,compile_online=compile_online)
        obj.local=LocalDFNROM.from_cell(cell,**obj._options)
        obj._origin_time=float(cell.state["time_s"]);obj._global_horizon_s=float(global_horizon_s)
        obj._origin_fingerprint=copy.deepcopy(cell._fingerprint)
        obj._origin_fingerprint_sha256=content_hash(obj._origin_fingerprint)
        obj._revision=0;obj._reanchors=[];obj._issued={}
        # The caller may advance its teacher during comparison. Keep an owned
        # immutable anchor Solution rather than following that mutable teacher.
        obj._active_source=obj._clone(obj._descriptor(cell,"original_DFN_accepted"))
        obj.identity={"model":"fixed_property_reanchored_M50T_local_DFN_ROM_prototype_v1",
            "wrapper_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "origin_ROM_fingerprint_sha256":obj.local._fingerprint_sha256,
            "origin_DFN_fingerprint_sha256":obj._origin_fingerprint_sha256,
            "domain":asdict(obj.local.domain),
            "global_horizon_s":obj._global_horizon_s,
            "reanchor_state_basis":"decoded_ROM_approximate_full_concentration_and_temperature_memory",
            "fixed_capacity_retention":obj.local._anchor_retention,
            "fixed_extra_contact_resistance_ohm":obj.local._anchor_extra_r,
            "limitation":"local_coordinate_reanchoring_only; no_DFN_fallback; no_lifetime_or_wide_domain_validation"}
        return obj

    @property
    def state(self):
        return dict(self.local.state,rom_reanchor_count=len(self._reanchors),
                    rom_state_basis="DFN_derived_ROM_with_approximate_state_preserving_reanchors")

    @property
    def basis_diagnostics(self):return self.local.basis_diagnostics
    @property
    def operator_diagnostics(self):return self.local.operator_diagnostics
    @property
    def online_execution_policy(self):return self.local.online_execution_policy

    def _descriptor(self,cell,kind):
        return dict(kind=kind,fingerprint=copy.deepcopy(cell._fingerprint),
            time_s=float(cell._accepted_solution.t[-1]),
            y=np.asarray(cell._accepted_solution.all_ys[-1],float)[:,-1].tolist(),
            yp=np.asarray(cell._accepted_solution.all_yps[-1],float)[:,-1].tolist(),
            inputs=copy.deepcopy(cell._inputs),counters=copy.deepcopy(cell._counters))

    def _clone(self,descriptor):
        cell=copy.copy(self._origin)
        model=cell.simulation.built_model
        y=np.asarray(descriptor["y"],float);yp=np.asarray(descriptor["yp"],float)
        if (y.shape!=(model.len_rhs_and_alg,) or yp.shape!=y.shape
                or not np.isfinite(y).all() or not np.isfinite(yp).all()
                or not math.isfinite(descriptor["time_s"]) or descriptor["time_s"]<self._origin_time):
            raise ValueError("Incomplete or invalid reconstructed ROM anchor")
        if set(descriptor["inputs"])!=set(self.local._input_names):
            raise ValueError("Reconstructed ROM anchor input names differ")
        cell._inputs=copy.deepcopy(descriptor["inputs"]);cell._counters=copy.deepcopy(descriptor["counters"])
        cell._fingerprint=copy.deepcopy(descriptor["fingerprint"])
        cell._accepted_solution=pybamm.Solution([np.array([descriptor["time_s"]])],[y[:,None]],
            model,cell._inputs,all_yps=[yp[:,None]])
        cell._cached_solution=cell._cached_inputs=cell._cached_observables=None
        return cell

    def _new_anchor(self):
        previous=self.local;before=previous.state
        y=previous.reconstruct_full_state();u=previous._u_array()
        f=np.asarray(previous._f(y,u),float).reshape(-1)
        _,jg=[np.asarray(v,float) for v in previous._jac(y,u)]
        zdot=-np.linalg.solve(jg[:,previous._nd:],jg[:,:previous._nd]@f)
        fingerprint=copy.deepcopy(self._origin_fingerprint)
        fingerprint.update(state_storage="decoded_ROM_approximate_anchor_not_DFN_accepted_history",
            ROM_approximate_origin_sha256=self._origin_fingerprint_sha256,
            previous_ROM_fingerprint_sha256=previous._fingerprint_sha256)
        descriptor=dict(kind="decoded_ROM_approximate",fingerprint=fingerprint,
            time_s=previous._time,y=y.tolist(),yp=np.r_[f,zdot].tolist(),
            inputs=copy.deepcopy(previous._inputs),counters=copy.deepcopy(previous._counters))
        source=self._clone(descriptor)
        new=LocalDFNROM.from_cell(source,**self._options)
        after=new.state;reconstructed=new.reconstruct_full_state()
        difference=float(np.max(np.abs(reconstructed[:previous._nd]-y[:previous._nd])))
        inventory_difference=after["lithium_inventory_mol"]-before["lithium_inventory_mol"]
        if (difference>1e-12 or abs(inventory_difference)>max(1e-12,abs(before["lithium_inventory_mol"])*1e-10)
                or abs(after["voltage_v"]-before["voltage_v"])>1e-7
                or abs(after["temperature_c"]-before["temperature_c"])>1e-10
                or after["counters"]!=before["counters"] or after["time_s"]!=before["time_s"]):
            raise ROMDomainError("ROM reanchor failed concentration/inventory/voltage/clock continuity")
        receipt=dict(time_s=before["time_s"],state_basis="decoded_ROM_approximate",
            max_differential_state_change=difference,lithium_inventory_change_mol=inventory_difference,
            voltage_jump_v=after["voltage_v"]-before["voltage_v"],
            previous_ROM_fingerprint_sha256=previous._fingerprint_sha256,
            new_ROM_fingerprint_sha256=new._fingerprint_sha256)
        return new,source,receipt

    def preview_step(self,dt,cell_current_a,ambient_c,*,capacity_retention=1.,extra_resistance_ohm=0.):
        local=self.local;domain=local.domain
        values=(dt,cell_current_a,ambient_c,capacity_retention,extra_resistance_ohm)
        if any(isinstance(v,bool) or not isinstance(v,(int,float,np.number)) or not math.isfinite(v) for v in values):
            raise ValueError("Reanchored ROM step needs finite numeric inputs")
        if (dt<=0 or dt>domain.max_step_s or local._time+dt-self._origin_time>self._global_horizon_s+1e-10
                or not domain.current_min_a<=cell_current_a<=domain.current_max_a
                or abs(ambient_c-local._anchor_temperature)>domain.temperature_radius_c
                or abs(capacity_retention-local._anchor_retention)>1e-12
                or abs(extra_resistance_ohm-local._anchor_extra_r)>1e-12):
            raise ROMDomainError("Reanchored prototype cannot expand current/material/ambient/global-horizon limits")
        endpoint_soc=local.initial_soc-(local._counters["net_discharge_ah"]+cell_current_a*dt/3600)/local.nominal_capacity_ah
        if not .05<=endpoint_soc<=.95:
            raise ROMDomainError("Reanchored ROM SOC left the experimental5..95percent operating limits")
        should_reanchor=(local._time+dt-local._anchor_time>domain.max_horizon_s+1e-10
                         or abs(endpoint_soc-local._anchor_soc)>domain.soc_radius_fraction)
        proposed=local;source=self._active_source;receipt=None
        if should_reanchor:proposed,source,receipt=self._new_anchor()
        try:
            trial=proposed.preview_step(dt,cell_current_a,ambient_c,
                capacity_retention=capacity_retention,extra_resistance_ohm=extra_resistance_ohm)
        except ROMDomainError as error:
            if receipt is not None or "SOC/temperature left its declared local validity domain" not in str(error):raise
            proposed,source,receipt=self._new_anchor()
            trial=proposed.preview_step(dt,cell_current_a,ambient_c,
                capacity_retention=capacity_retention,extra_resistance_ohm=extra_resistance_ohm)
        token=object();result=dict(owner=self,token=token,revision=self._revision,start_local=local,
            local=proposed,source=source,trial=trial,reanchor_receipt=receipt,
            mean_temperature_c=trial["mean_temperature_c"],mean_heat_to_boundary_w=trial["mean_heat_to_boundary_w"])
        self._issued[token]=(self._revision,id(local),id(proposed),id(source),id(trial),content_hash(receipt),
                             trial["mean_temperature_c"],trial["mean_heat_to_boundary_w"])
        if len(self._issued)>128:self._issued.pop(next(iter(self._issued)))
        return result

    def preview_state(self,candidate):
        expected=(self._revision,id(self.local),id(candidate.get("local")),id(candidate.get("source")),id(candidate.get("trial")),
                  content_hash(candidate.get("reanchor_receipt")),candidate.get("mean_temperature_c"),candidate.get("mean_heat_to_boundary_w"))
        if (candidate.get("owner") is not self or candidate.get("revision")!=self._revision
                or candidate.get("start_local") is not self.local or self._issued.get(candidate.get("token"))!=expected):
            raise ValueError("Stale, foreign or modified reanchored ROM trial")
        return candidate["local"].preview_state(candidate["trial"])

    def commit_preview(self,candidate):
        self.preview_state(candidate)
        candidate["local"].commit_preview(candidate["trial"])
        self.local=candidate["local"];self._active_source=candidate["source"]
        if candidate["reanchor_receipt"] is not None:self._reanchors.append(copy.deepcopy(candidate["reanchor_receipt"]))
        self._revision+=1;self._issued.clear()
        return self.state

    def step(self,*args,**kwargs):return self.commit_preview(self.preview_step(*args,**kwargs))

    def runtime_snapshot(self):
        return (self.local,self.local.runtime_snapshot(),self._active_source,copy.deepcopy(self._reanchors),self._revision)

    def restore_runtime(self,saved):
        self.local=saved[0];self.local.restore_runtime(saved[1]);self._active_source=saved[2]
        self._reanchors=copy.deepcopy(saved[3]);self._revision=int(saved[4]);self._issued.clear()

    def checkpoint(self):
        kind="decoded_ROM_approximate" if self._reanchors else "original_DFN_accepted"
        return seal_checkpoint(dict(schema_version=SCHEMA_VERSION,engine="M50TReanchoredLocalROM",
            identity=copy.deepcopy(self.identity),local_anchor=self._descriptor(self._active_source,kind),
            local_state=self.local.checkpoint(),reanchors=copy.deepcopy(self._reanchors),revision=self._revision,
            restart_scope="approximate_ROM_anchor_and_coordinates; never_load_as_a_DFN_checkpoint"))

    def restore_checkpoint(self,saved):
        validate_checkpoint(saved)
        if saved.get("engine")!="M50TReanchoredLocalROM" or saved.get("identity")!=self.identity:
            raise ValueError("Reanchored ROM restart needs the identical source and wrapper")
        descriptor=saved["local_anchor"]
        fingerprint=descriptor["fingerprint"]
        if descriptor["kind"]=="original_DFN_accepted":
            expected=self._origin_fingerprint
        elif descriptor["kind"]=="decoded_ROM_approximate":
            expected=dict(self._origin_fingerprint,
                state_storage="decoded_ROM_approximate_anchor_not_DFN_accepted_history",
                ROM_approximate_origin_sha256=self._origin_fingerprint_sha256,
                previous_ROM_fingerprint_sha256=fingerprint.get("previous_ROM_fingerprint_sha256"))
        else:raise ValueError("Unrecognized reconstructed ROM anchor basis")
        if fingerprint!=expected:raise ValueError("Reanchored source physics/approximate-state lineage differs")
        source=self._clone(descriptor)
        proposed=LocalDFNROM.from_cell(source,**self._options)
        proposed.restore_checkpoint(saved["local_state"])
        if proposed._time-self._origin_time>self._global_horizon_s+1e-10:
            raise ValueError("Saved reanchored ROM exceeded its global prototype horizon")
        if type(saved["revision"]) is not int or saved["revision"]<0:
            raise ValueError("Invalid reanchored accepted revision")
        previous=self.identity["origin_ROM_fingerprint_sha256"];last_time=self._origin_time
        for receipt in saved["reanchors"]:
            if (receipt["previous_ROM_fingerprint_sha256"]!=previous or receipt["time_s"]<last_time
                    or receipt["time_s"]>proposed._time or receipt["state_basis"]!="decoded_ROM_approximate"):
                raise ValueError("Saved ROM reanchor lineage/clock is inconsistent")
            previous=receipt["new_ROM_fingerprint_sha256"];last_time=receipt["time_s"]
        if previous!=proposed._fingerprint_sha256 or saved["revision"]<len(saved["reanchors"]):
            raise ValueError("Saved ROM operator differs from its reanchor lineage")
        self.local=proposed;self._active_source=source;self._reanchors=copy.deepcopy(saved["reanchors"])
        self._revision=saved["revision"];self._issued.clear()
