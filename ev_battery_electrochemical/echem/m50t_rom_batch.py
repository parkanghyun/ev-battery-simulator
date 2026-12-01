"""Experimental same-graph local-DFN-ROM row batching, never a pack solver.

Every row owns its basis, operator, anchor, inputs and latent history. Original
DFN nonlinear algebraic equations/guards are mapped over rows; independent
Newton line searches keep the individual LocalDFNROM algorithm. No production
module imports this prototype. ROM rows are not independently integrated DFNs.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from .checkpoint import SCHEMA_VERSION,content_hash,seal_checkpoint,validate_checkpoint
from .engine import CURRENT_INPUT,AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT
from .m50t_rom import LocalDFNROM,ROMDomainError

COUNTER_NAMES=("accepted_steps","net_discharge_ah","discharge_ah","charge_ah","throughput_ah")
FUNCTION_NAMES=("_f","_g","_g_jac","_inventory","_stoichiometry","_observer")


def batch_zoh_transition(operators,dt):
    """Stacked exact frozen-linear endpoint/average maps; cache this build cost."""
    a=np.asarray(operators,float)
    if a.ndim!=3 or a.shape[1]!=a.shape[2] or not np.isfinite(a).all() or not np.isfinite(dt) or dt<=0:
        raise ValueError("Finite stacked square operators and positive dt required")
    count,order,_=a.shape
    extended=np.zeros((count,3*order,3*order))
    extended[:,:order,:order]=a
    extended[:,:order,order:2*order]=np.eye(order)
    extended[:,2*order:,:order]=np.eye(order)
    values=expm(extended*dt)
    return (values[:,:order,:order],values[:,:order,order:2*order],
            values[:,2*order:,:order]/dt,values[:,2*order:,order:2*order]/dt)


def _copy_arrays(value):
    if isinstance(value,dict):return {key:_copy_arrays(item) for key,item in value.items()}
    return value.copy() if isinstance(value,np.ndarray) else copy.deepcopy(value)


def _array_digest(value):
    """Hash nested numerical payloads without serializing216 state dictionaries."""
    digest=hashlib.sha256()
    def visit(item):
        if isinstance(item,dict):
            for key in sorted(item):digest.update(key.encode());visit(item[key])
        elif isinstance(item,np.ndarray):
            a=np.ascontiguousarray(item)
            digest.update(str((a.shape,a.dtype.str)).encode());digest.update(a.tobytes())
        else:digest.update(repr(item).encode())
    visit(value);return digest.hexdigest()


class BatchedLocalDFNROM:
    """Vectorized independent local-ROM histories with all-row atomic commit."""
    def __init__(self,cells):
        cells=list(cells)
        if not cells or any(not isinstance(cell,LocalDFNROM) for cell in cells):
            raise ValueError("Batch requires existing LocalDFNROM rows")
        first=cells[0];self.count=len(cells);self._nd=first._nd;self._na=first._na
        self.order=len(first._z);self._input_names=tuple(first._input_names);self._indices=dict(first._indices)
        if any((cell._nd,cell._na,len(cell._z),tuple(cell._input_names))!=(self._nd,self._na,self.order,self._input_names) for cell in cells):
            raise ValueError("Batched ROM state/input dimensions differ")
        graph_hashes={name:hashlib.sha256(getattr(first,name).serialize().encode()).hexdigest() for name in FUNCTION_NAMES}
        for cell in cells[1:]:
            if any(hashlib.sha256(getattr(cell,name).serialize().encode()).hexdigest()!=graph_hashes[name] for name in FUNCTION_NAMES):
                raise ValueError("Batch rows must share the exact original processed source graph/functions")
        self._functions={name:getattr(first,name) for name in FUNCTION_NAMES};self._maps={}
        for name in ("_basis","_a","_anchor_x","_anchor_z","_scale","_u0","_anchor_inventory","_z"):
            setattr(self,name,np.stack([np.asarray(getattr(cell,name),float) for cell in cells]))
        self._u=np.stack([cell._u_array() for cell in cells])
        self._counters=np.array([[cell._counters[name] for name in COUNTER_NAMES] for cell in cells],float)
        self._times=np.array([cell._time for cell in cells],float)
        for attribute in ("nominal_capacity_ah","base_interfaces","base_contact_ohm",
                "thermal_boundary_conductance_w_k","initial_soc","_anchor_time","_anchor_soc",
                "_anchor_temperature","_anchor_retention","_anchor_extra_r","_voltage_min_v","_voltage_max_v"):
            setattr(self,attribute,np.array([getattr(cell,attribute) for cell in cells],float))
        for name in ("current_min_a","current_max_a","soc_radius_fraction","temperature_radius_c","max_step_s","max_horizon_s"):
            setattr(self,"_domain_"+name,np.array([getattr(cell.domain,name) for cell in cells],float))
        definitions=[cell._soc_definition for cell in cells]
        self._has_stoichiometry=np.array([bool(cell._has_stoichiometry and definition) for cell,definition in zip(cells,definitions)],bool)
        self._soc_x0=np.array([definition["x_0"] if definition else 0. for definition in definitions])
        self._soc_span=np.array([definition["x_100"]-definition["x_0"] if definition else 1. for definition in definitions])
        self._revision=0;self._epoch=0;self._receipts=OrderedDict();self._state_cache=None
        self._transitions=OrderedDict();self._forcing_cache=OrderedDict();self.last_kernel_statistics={}
        self.identity=dict(model="experimental_batched_local_DFN_ROM_v1",independent_local_ROM_states=self.count,
            independently_integrated_DFN_states=0,source_graph_sha256=graph_hashes,
            row_fingerprints=[cell._fingerprint_sha256 for cell in cells],
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            local_implementation_sha256=hashlib.sha256(Path(__file__).with_name("m50t_rom.py").read_bytes()).hexdigest(),
            map_backend="CasADi_serial_map; no_process_IPC",source_function_classes={name:fn.class_name() for name,fn in self._functions.items()},
            scope="IndependentlocalROMrows only; no parallelcircuit/KCL/pack or fullDFNaccuracy qualification")
        self._fingerprint=content_hash(self.identity)
        # Validate the initial copied state as one batch. Source objects remain untouched.
        self._state_cache=self._state(self._z,self._u,self._counters,self._times)

    def _mapped(self,name,y,u,rows=None):
        count=len(y)
        if count==0:raise ValueError("Empty nonlinear batch")
        key=(name,count)
        if key not in self._maps:self._maps[key]=self._functions[name].map(count,"serial")
        if name=="_observer":
            times=self._times if rows is None else self._times[rows]
            result=self._maps[key](times.reshape(1,-1),y.T,u.T)
        else:result=self._maps[key](y.T,u.T)
        result=np.asarray(result,float)
        if name=="_g_jac":return result.reshape(self._na,count,self._na).transpose(1,0,2)
        return result.T

    def _consistent(self,x,u,guess):
        """Same residual tolerance,50Newton/16backtracks, independently per row."""
        x=np.asarray(x,float);u=np.asarray(u,float);result=np.asarray(guess,float).copy()
        if x.shape!=(len(u),self._nd) or result.shape!=(len(u),self._na):raise ValueError("Algebraic batch shapes differ")
        remaining=np.arange(len(u));iterations=np.zeros(len(u),int);line_trials=np.zeros(len(u),int)
        try:
            for _ in range(50):
                if not len(remaining):break
                y=np.concatenate((x[remaining],result[remaining]),axis=1)
                residual=self._mapped("_g",y,u[remaining]);norm=np.max(np.abs(residual),axis=1)
                if not np.isfinite(residual).all() or not np.isfinite(result[remaining]).all():
                    raise ValueError("Nonfinite originalDFN algebraic residual")
                converged=norm<=1e-10
                active=remaining[~converged]
                if not len(active):remaining=active;break
                iterations[active]+=1
                rhs=residual[~converged];norm=norm[~converged]
                y=np.concatenate((x[active],result[active]),axis=1)
                jac=self._mapped("_g_jac",y,u[active])
                change=np.linalg.solve(jac,-rhs[...,None])[...,0]
                pending=np.arange(len(active))
                for attempt in range(16):
                    if not len(pending):break
                    ids=active[pending];candidate=result[ids]+change[pending]*(.5**attempt)
                    after=self._mapped("_g",np.concatenate((x[ids],candidate),axis=1),u[ids])
                    line_trials[ids]+=1
                    accepted=np.isfinite(after).all(axis=1)&(np.max(np.abs(after),axis=1)<norm[pending])
                    result[ids[accepted]]=candidate[accepted]
                    pending=pending[~accepted]
                if len(pending):raise ValueError("OriginalDFN algebraic line search stalled in rows"+str(active[pending].tolist()))
                remaining=active
            if len(remaining):
                # Match LocalDFNROM's50 evaluations exactly: an update on the
                # final iteration does not receive an extra acceptance check.
                raise ValueError("OriginalDFN algebraic residual not converged")
            self.last_kernel_statistics=dict(algebraic_rows=len(u),newton_iterations=iterations.tolist(),line_search_trials=line_trials.tolist())
            return result
        except Exception as error:
            raise ROMDomainError("BatchedROM originalDFN consistency rejected: "+str(error)) from error

    def _decode(self,reduced,u):
        x=self._anchor_x+self._scale*np.einsum("ndr,nr->nd",self._basis,reduced,optimize=True)
        algebraic=self._consistent(x,u,self._anchor_z)
        return np.concatenate((x,algebraic),axis=1)

    def _state(self,reduced,u,counters,times):
        y=self._decode(reduced,u);values=self._mapped("_observer",y,u)
        inventory=self._mapped("_inventory",y,u);stoichiometry=self._mapped("_stoichiometry",y,u)
        temperature=values[:,1]-273.15
        reference_soc=self.initial_soc-counters[:,1]/self.nominal_capacity_ah
        valid=(np.isfinite(values).all(axis=1)&np.isfinite(inventory).all(axis=1)
            &(values[:,0]>=self._voltage_min_v)&(values[:,0]<=self._voltage_max_v)&(values[:,3]>0)
            &np.isfinite(stoichiometry).all(axis=1)&(stoichiometry>0).all(axis=1)&(stoichiometry<1).all(axis=1))
        if not valid.all():raise ROMDomainError("BatchedROM voltage/concentration guard failed in rows"+str(np.flatnonzero(~valid).tolist()))
        domain=(np.abs(reference_soc-self._anchor_soc)<=self._domain_soc_radius_fraction+1e-12)&(
            np.abs(temperature-self._anchor_temperature)<=self._domain_temperature_radius_c+1e-10)
        if not domain.all():raise ROMDomainError("BatchedROM SOC/temperature local domain failed")
        residual=inventory[:,0]-self._anchor_inventory[:,0]
        if np.any(np.abs(residual)>np.maximum(1e-12,np.abs(self._anchor_inventory[:,0])*1e-10)):
            raise ROMDomainError("BatchedROM total lithium inventory conservation guard failed")
        return dict(time_s=times.copy(),cell_current_a=u[:,self._indices[CURRENT_INPUT]].copy(),
            ambient_c=u[:,self._indices[AMBIENT_INPUT]]-273.15,voltage_v=values[:,0].copy(),
            temperature_c=temperature,reference_soc=reference_soc,
            soc_electrode_reference=np.where(self._has_stoichiometry,(values[:,2]-self._soc_x0)/self._soc_span,0.),
            electrode_SOC_available=self._has_stoichiometry.copy(),nominal_capacity_ah=self.nominal_capacity_ah.copy(),
            electrolyte_concentration_min_mol_m3=values[:,3].copy(),electrolyte_concentration_max_mol_m3=values[:,4].copy(),
            counters={name:counters[:,j].copy() for j,name in enumerate(COUNTER_NAMES)},
            lithium_inventory_mol=inventory[:,0].copy(),lithium_inventory_residual_mol=residual,
            negative_lithium_inventory_mol=inventory[:,1].copy(),positive_lithium_inventory_mol=inventory[:,2].copy(),
            electrolyte_lithium_inventory_mol=inventory[:,3].copy())

    @property
    def state(self):
        if self._state_cache is None:self._state_cache=self._state(self._z,self._u,self._counters,self._times)
        return _copy_arrays(self._state_cache)

    def _vector(self,value,name):
        raw=np.asarray(value)
        if raw.dtype.kind not in "fiu" or raw.dtype.kind=="b":raise ValueError("Finite numeric "+name+" required")
        result=np.full(self.count,float(raw)) if raw.ndim==0 else raw.astype(float)
        if result.shape!=(self.count,) or not np.isfinite(result).all():raise ValueError("One finite "+name+" per ROM row required")
        return result

    def preview_step(self,dt,currents_a,ambient_c,*,capacity_retention=1.,extra_resistance_ohm=0.):
        if isinstance(dt,bool) or not isinstance(dt,(int,float,np.number)) or not np.isfinite(dt):raise ValueError("Finite numeric dt required")
        dt=float(dt);currents=self._vector(currents_a,"current");ambient=self._vector(ambient_c,"ambient")
        retention=self._vector(capacity_retention,"retention");extra_r=self._vector(extra_resistance_ohm,"extra resistance")
        valid=((dt>0)&(dt<=self._domain_max_step_s)&(self._times+dt-self._anchor_time<=self._domain_max_horizon_s+1e-10)
            &(currents>=self._domain_current_min_a)&(currents<=self._domain_current_max_a)
            &(np.abs(ambient-self._anchor_temperature)<=self._domain_temperature_radius_c)
            &(np.abs(retention-self._anchor_retention)<=1e-12)&(np.abs(extra_r-self._anchor_extra_r)<=1e-12))
        if not valid.all():raise ROMDomainError("BatchedROM input/horizon/q/R outside each row's anchored domain: "+str(np.flatnonzero(~valid).tolist()))
        u=self._u0.copy();u[:,self._indices[CURRENT_INPUT]]=currents;u[:,self._indices[AMBIENT_INPUT]]=ambient+273.15
        if dt not in self._transitions:
            self._transitions[dt]=batch_zoh_transition(self._a,dt)
            if len(self._transitions)>32:self._transitions.popitem(last=False)
        self._transitions.move_to_end(dt);phi,gamma,mean_phi,mean_gamma=self._transitions[dt]
        key=u.tobytes()
        if key not in self._forcing_cache:
            algebraic=self._consistent(self._anchor_x,u,self._anchor_z)
            full=self._mapped("_f",np.concatenate((self._anchor_x,algebraic),axis=1),u)/self._scale
            self._forcing_cache[key]=np.einsum("ndr,nd->nr",self._basis,full,optimize=True)
            if len(self._forcing_cache)>128:self._forcing_cache.popitem(last=False)
        self._forcing_cache.move_to_end(key);forcing=self._forcing_cache[key]
        reduced=np.einsum("nij,nj->ni",phi,self._z,optimize=True)+np.einsum("nij,nj->ni",gamma,forcing,optimize=True)
        mean=np.einsum("nij,nj->ni",mean_phi,self._z,optimize=True)+np.einsum("nij,nj->ni",mean_gamma,forcing,optimize=True)
        counters=self._counters.copy();ah=currents*dt/3600
        counters[:,0]+=1;counters[:,1]+=ah;counters[:,2]+=np.maximum(ah,0.)
        counters[:,3]+=np.maximum(-ah,0.);counters[:,4]+=np.abs(ah)
        state=self._state(reduced,u,counters,self._times+dt)
        mean_y=np.concatenate((self._anchor_x+self._scale*np.einsum("ndr,nr->nd",self._basis,mean,optimize=True),self._anchor_z),axis=1)
        mean_temperature=self._mapped("_observer",mean_y,u)[:,1]-273.15
        candidate=dict(owner=self,revision=self._revision,z=reduced,inputs=u,counters=counters,
            times=self._times+dt,state=state,mean_temperature_c=mean_temperature,
            mean_heat_to_boundary_w=self.thermal_boundary_conductance_w_k*(mean_temperature-ambient))
        candidate["token"]=object();self._receipts[candidate["token"]]=(self._epoch,self._candidate_digest(candidate))
        if len(self._receipts)>128:self._receipts.popitem(last=False)
        return candidate

    @staticmethod
    def _candidate_digest(candidate):
        return _array_digest({key:candidate[key] for key in ("revision","z","inputs","counters","times","state","mean_temperature_c","mean_heat_to_boundary_w")})

    def preview_state(self,candidate):
        if candidate.get("owner") is not self or candidate.get("revision")!=self._revision:
            raise ValueError("Stale or foreign batchedROM trial")
        if self._receipts.get(candidate.get("token"))!=(self._epoch,self._candidate_digest(candidate)):
            raise ValueError("Unrecognized or modified batchedROM trial")
        return _copy_arrays(candidate["state"])

    def commit_preview(self,candidate):
        state=self.preview_state(candidate)
        self._z=candidate["z"].copy();self._u=candidate["inputs"].copy();self._counters=candidate["counters"].copy()
        self._times=candidate["times"].copy();self._revision+=1;self._state_cache=state
        self._receipts.clear();self._epoch+=1
        return _copy_arrays(state)

    def step(self,*args,**kwargs):return self.commit_preview(self.preview_step(*args,**kwargs))

    def runtime_snapshot(self):
        return dict(z=self._z.copy(),inputs=self._u.copy(),counters=self._counters.copy(),times=self._times.copy(),revision=self._revision)

    def restore_runtime(self,snapshot):
        # Validate every row before replacing any accepted latent state.
        z=np.asarray(snapshot["z"],float);u=np.asarray(snapshot["inputs"],float)
        counters=np.asarray(snapshot["counters"],float);times=np.asarray(snapshot["times"],float)
        if (z.shape!=self._z.shape or u.shape!=self._u.shape or counters.shape!=self._counters.shape or times.shape!=self._times.shape
                or any(not np.isfinite(v).all() for v in (z,u,counters,times))
                or type(snapshot["revision"]) is not int or snapshot["revision"]<0):raise ValueError("Incomplete batchedROM saved state")
        if (np.any(times<self._anchor_time) or np.any(times-self._anchor_time>self._domain_max_horizon_s+1e-10)
                or np.any(u[:,self._indices[CURRENT_INPUT]]<self._domain_current_min_a)
                or np.any(u[:,self._indices[CURRENT_INPUT]]>self._domain_current_max_a)
                or np.any(np.abs(u[:,self._indices[AREA_INPUT]]-self._u0[:,self._indices[AREA_INPUT]])>1e-12)
                or np.any(np.abs(u[:,self._indices[CONTACT_INPUT]]-self._u0[:,self._indices[CONTACT_INPUT]])>1e-12)
                or np.any(np.abs(u[:,self._indices[AMBIENT_INPUT]]-273.15-self._anchor_temperature)>self._domain_temperature_radius_c)
                or np.any(counters[:,[0,2,3,4]]<0) or np.any(counters[:,0]!=np.floor(counters[:,0]))
                or not np.allclose(counters[:,1],counters[:,2]-counters[:,3],rtol=0,atol=1e-12)
                or not np.allclose(counters[:,4],counters[:,2]+counters[:,3],rtol=0,atol=1e-12)):
            raise ValueError("BatchedROM saved inputs/counters/domain are invalid")
        state=self._state(z,u,counters,times)
        self._z=z.copy();self._u=u.copy();self._counters=counters.copy();self._times=times.copy()
        self._revision=snapshot["revision"];self._state_cache=state;self._receipts.clear();self._epoch+=1

    def checkpoint(self):
        saved=self.runtime_snapshot()
        return seal_checkpoint(dict(schema_version=SCHEMA_VERSION,engine="BatchedLocalDFNROM",
            fingerprint_sha256=self._fingerprint,
            state={key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in saved.items()},
            state_basis="independent_local_ROM_rows; not_a_full_DFN_checkpoint"))

    def restore_checkpoint(self,saved):
        validate_checkpoint(saved)
        if saved.get("engine")!="BatchedLocalDFNROM" or saved.get("fingerprint_sha256")!=self._fingerprint:
            raise ValueError("BatchedROM checkpoint requires identical per-row source/operator identity")
        self.restore_runtime(saved["state"])

    def reconstruct_full_states(self):
        """Approximate source-size diagnostics, not a valid DFN restart."""
        return self._decode(self._z,self._u).copy()
