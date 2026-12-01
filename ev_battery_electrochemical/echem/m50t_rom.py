"""Experimental, inventory-constrained local reduction of the actual M50T DFN.

This is not an equivalent-circuit fit. The source model's differential/algebraic
Jacobians, nonlinear current-dependent forcing, nonlinear algebraic equations and
observer are reused. Differential concentration/diffusion/thermal memory is
projected onto a protected block-Krylov/snapshot-enriched space. The local state Jacobian is
frozen: this is a bounded prototype, not a full-SOC or lifetime-qualified model.

No production default imports this module. Domain failures reject the whole
trial; no SOC-only DFN reinitialization or automatic fallback is performed.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import asdict,dataclass
import hashlib
import math
from pathlib import Path
import platform
import threading
from types import MappingProxyType

import casadi
import numpy as np
import scipy
from scipy.linalg import expm

from .checkpoint import SCHEMA_VERSION,content_hash,seal_checkpoint,validate_checkpoint
from .engine import (AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT,
                     StepRejectedError)
from .m50t_execution import resolve_compile_policy,activate_compile_policy,public_execution_policy

_IMPLEMENTATION_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_INVENTORY_NAMES=("Total lithium [mol]","Total lithium in negative electrode [mol]",
                  "Total lithium in positive electrode [mol]","Total lithium in electrolyte [mol]")
_STOICHIOMETRY_NAMES=("Minimum negative primary particle stoichiometry",
    "Maximum negative primary particle stoichiometry","Minimum negative secondary particle stoichiometry",
    "Maximum negative secondary particle stoichiometry","Minimum positive particle stoichiometry",
    "Maximum positive particle stoichiometry")


class _SymbolicTemplateCache:
    """Bounded pure-function cache; never stores a cell/anchor/basis/state."""
    def __init__(self,maximum=16):
        self.maximum=maximum;self.entries=OrderedDict();self.lock=threading.RLock()
        self.hits=self.misses=0

    def get_or_build(self,key,builder):
        with self.lock:
            if key in self.entries:
                self.hits+=1;self.entries.move_to_end(key)
                return self.entries[key],True
            value=MappingProxyType(builder())
            self.entries[key]=value;self.misses+=1
            if len(self.entries)>self.maximum:self.entries.popitem(last=False)
            return value,False


_SYMBOLIC_TEMPLATES=_SymbolicTemplateCache()


def _symbolic_template(cell):
    """Reuse functions only for the same actual discretized source expressions.

PyBaMM expression IDs encode immutable expression-tree contents. Include the
actual rhs/alg/diagnostic IDs and mass bytes as well as the claimed shared-graph
fingerprint. Different numerical SOC/T/q/R anchors remain function arguments;
their evaluated Jacobians, Schur complements and reduced bases are never cached.
    """
    source=cell.simulation.built_model
    nd,na=int(source.len_rhs),int(source.len_alg)
    input_names=tuple(cell.template.input_names)
    inventory_symbols=[source.get_processed_variable_or_event(name) for name in _INVENTORY_NAMES]
    stoichiometry_symbols=[source.get_processed_variable_or_event(name) for name in _STOICHIOMETRY_NAMES]
    mass=np.ascontiguousarray(source.mass_matrix.entries[:nd,:nd].toarray(),dtype=float)
    protected_indices=tuple(j for variable in source.rhs
        if str(variable) in ("Discharge capacity [A.h]","Throughput capacity [A.h]","Volume-averaged cell temperature [K]")
        for index_slice in source.y_slices[variable] for j in range(index_slice.start,index_slice.stop))
    key=content_hash(dict(claimed_source_graph=cell.template.graph_signature,
        rhs_expression_id=int(source.concatenated_rhs.id),alg_expression_id=int(source.concatenated_algebraic.id),
        inventory_expression_ids=[int(symbol.id) for symbol in inventory_symbols],
        stoichiometry_expression_ids=[int(symbol.id) for symbol in stoichiometry_symbols],
        mass_sha256=hashlib.sha256(mass.tobytes()).hexdigest(),mass_shape=list(mass.shape),
        input_names=list(input_names),nd=nd,na=na,protected_indices=list(protected_indices),
        implementation_sha256=_IMPLEMENTATION_SHA256,casadi_version=casadi.__version__))
    def build():
        t=casadi.MX.sym("rom_t");y=casadi.MX.sym("rom_y",nd+na)
        u=casadi.MX.sym("rom_inputs",len(input_names))
        inputs={name:u[j] for j,name in enumerate(input_names)}
        raw_f=source.concatenated_rhs.to_casadi(t,y,inputs=inputs)
        f=casadi.mtimes(casadi.DM(np.linalg.inv(mass)),raw_f)
        g=source.concatenated_algebraic.to_casadi(t,y,inputs=inputs)
        if casadi.depends_on(f,t) or casadi.depends_on(g,t):
            raise ValueError("Prototype ROM requires an autonomous source DFN with explicit held inputs")
        inventory=casadi.vertcat(*[symbol.to_casadi(t,y,inputs=inputs) for symbol in inventory_symbols])
        stoichiometry=casadi.vertcat(*[symbol.to_casadi(t,y,inputs=inputs) for symbol in stoichiometry_symbols])
        functions={
            "_f":casadi.Function("rom_source_f",[y,u],[f]),
            "_g":casadi.Function("rom_source_g",[y,u],[g]),
            "_jac":casadi.Function("rom_source_jac",[y,u],[casadi.jacobian(f,y),casadi.jacobian(g,y)]),
            "_g_jac":casadi.Function("rom_algebraic_jacobian",[y,u],[casadi.jacobian(g,y)[:,nd:]]),
            "_inventory":casadi.Function("rom_source_lithium_inventory",[y,u],[inventory]),
            "_stoichiometry":casadi.Function("rom_source_particle_stoichiometry",[y,u],[stoichiometry]),
            "inventory_jac":casadi.Function("rom_source_lithium_gradient",[y,u],[casadi.jacobian(inventory,y)]),
            "inventory_hessian":casadi.Function("rom_lithium_hessian",[y,u],
                [casadi.jacobian(casadi.vec(casadi.jacobian(inventory,y)),y)])}
        functions["actual_casadi_graph_sha256"]=content_hash({name:function.serialize() for name,function in functions.items()})
        functions["protected_indices"]=protected_indices
        return functions
    template,hit=_SYMBOLIC_TEMPLATES.get_or_build(key,build)
    return template,{"cache_key":key,"cache_hit":hit,
        "actual_casadi_graph_sha256":template["actual_casadi_graph_sha256"],
        "scope":"symbolic_functions_only; numerical_anchor_Jacobian_and_basis_not_shared"}


class ROMDomainError(StepRejectedError):
    """The local DFN reduction has no validated extrapolation for this trial."""


@dataclass(frozen=True)
class ROMDomain:
    current_min_a:float=-3.
    current_max_a:float=3.
    soc_radius_fraction:float=.02
    temperature_radius_c:float=3.
    max_step_s:float=10.
    max_horizon_s:float=120.

    def __post_init__(self):
        for key,value in asdict(self).items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError("ROM domain requires finite numeric "+key)
        if (self.current_min_a>=self.current_max_a or self.soc_radius_fraction<=0
                or self.temperature_radius_c<=0 or self.max_step_s<=0 or self.max_horizon_s<=0):
            raise ValueError("ROM domain intervals and radii must be positive")


def constrained_basis(total_inventory_gradient,protected,seeds,operator,order):
    """Orthonormal null-inventory basis containing all protected directions.

Keeping inventory covectors (projected into the total-inventory nullspace) in
the trial space also preserves their derivatives under orthogonal projection.
``seeds`` may contain source-DFN snapshots or nonlinear forcing directions.
    """
    gradient=np.asarray(total_inventory_gradient,float).reshape(-1)
    n=len(gradient)
    if type(order) is not int or not 1<=order<n:
        raise ValueError("ROM order must be an integer between1and full differential order-1")
    if not np.isfinite(gradient).all() or np.linalg.norm(gradient)==0:
        raise ValueError("A nonzero finite source-DFN lithium-inventory gradient is required")
    unit=gradient/np.linalg.norm(gradient)
    vectors=[]
    def append(value):
        v=np.asarray(value,float).reshape(n).copy()
        if not np.isfinite(v).all():raise ValueError("Nonfinite ROM basis direction")
        v-=unit*(unit@v)
        original=np.linalg.norm(v)
        for _ in range(2):
            for q in vectors:v-=q*(q@v)
            v-=unit*(unit@v)
        norm=np.linalg.norm(v)
        if norm>max(1e-12,original*1e-10):
            vectors.append(v/norm);return True
        return False
    for direction in protected:append(direction)
    protected_count=len(vectors)
    if protected_count>order:raise ValueError("ROM order would discard a protected inventory/Ah/temperature direction")
    seed_vectors=[]
    for direction in seeds:
        v=np.asarray(direction,float).reshape(n)
        if np.linalg.norm(v)>1e-14:seed_vectors.append(v)
        if len(vectors)<order:append(v)
    frontier=seed_vectors
    for _ in range(n):
        if len(vectors)>=order:break
        next_frontier=[]
        for direction in frontier:
            v=np.asarray(operator@direction,float)
            norm=np.linalg.norm(v)
            if norm>1e-14:
                v/=norm;next_frontier.append(v)
                if len(vectors)<order:append(v)
        if not next_frontier:break
        frontier=next_frontier
    if order==protected_count:
        raise ValueError("No diffusion-memory direction survived the source DFN reduction")
    krylov_order=len(vectors)
    operator_completion=coordinate_completion=0
    if krylov_order<order:
        # Keep the already accepted directions exactly. Complete their
        # orthogonal complement from source dynamics, pivoting by the largest
        # residual norm. A rank-zero Jacobian remainder still has physical
        # state coordinates in the lithium-conserving nullspace.
        source_operator=np.asarray(operator,float)
        if source_operator.shape!=(n,n) or not np.isfinite(source_operator).all():
            raise ValueError("Rank completion requires a finite square source DFN operator")
        scale=float(np.max(np.abs(source_operator)))
        scaled_operator=source_operator/(scale or 1.)
        identity=np.eye(n)
        while len(vectors)<order:
            occupied=np.column_stack([unit,*vectors])
            complement=identity-occupied@occupied.T
            residual=complement@scaled_operator
            norms=np.linalg.norm(residual,axis=0)
            pivot=int(np.argmax(norms))
            if norms[pivot]>1e-10 and append(residual[:,pivot]/norms[pivot]):
                operator_completion+=1
                continue
            coordinate_norms=np.linalg.norm(complement,axis=0)
            coordinate=int(np.argmax(coordinate_norms))
            if not append(complement[:,coordinate]):
                raise ValueError("Cannot complete the requested lithium-conserving ROM order")
            coordinate_completion+=1
    basis=np.column_stack(vectors)
    diagnostics={"requested_order":order,"actual_order":basis.shape[1],
        "protected_directions":protected_count,
        "total_inventory_basis_residual":float(np.max(np.abs(unit@basis))),
        "orthogonality_residual":float(np.linalg.norm(basis.T@basis-np.eye(basis.shape[1]),ord=np.inf))}
    if krylov_order<order:
        diagnostics.update(krylov_order=krylov_order,operator_completion=operator_completion,
                           coordinate_completion=coordinate_completion)
    return basis,diagnostics


def zoh_transition(operator,dt):
    """Exact frozen-linear held-input endpoint AND interval-average maps."""
    a=np.asarray(operator,float);n=a.shape[0]
    if a.shape!=(n,n) or not np.isfinite(a).all() or not math.isfinite(dt) or dt<=0:
        raise ValueError("Finite square ROM operator and positive dt required")
    extended=np.zeros((3*n,3*n))
    extended[:n,:n]=a;extended[:n,n:2*n]=np.eye(n)
    extended[2*n:,:n]=np.eye(n)
    transition=expm(extended*dt)
    return (transition[:n,:n],transition[:n,n:2*n],
            transition[2*n:,:n]/dt,transition[2*n:,n:2*n]/dt)


class LocalDFNROM:
    """Local composite-DFN memory model with transactional cell-style methods."""
    @classmethod
    def from_cell(cls,cell,*,order=16,training_snapshots=None,domain=None,
                  forcing_currents_a=(-3.,-1.,0.,1.,3.),anchor_current_a=1.,compile_online=False):
        obj=cls.__new__(cls)
        obj.domain=domain or ROMDomain()
        if not isinstance(obj.domain,ROMDomain):raise ValueError("domain must be ROMDomain")
        obj._source_cell=cell
        obj.nominal_capacity_ah=float(cell.nominal_capacity_ah)
        obj.base_interfaces=float(cell.base_interfaces)
        obj.base_contact_ohm=float(cell.base_contact_ohm)
        obj.thermal_boundary_conductance_w_k=float(cell.thermal_boundary_conductance_w_k)
        obj.initial_soc=float(cell.initial_soc)
        obj.initial_temperature_c=float(cell.initial_temperature_c)
        obj._voltage_min_v=float(cell.parameter_values["Lower voltage cut-off [V]"])
        obj._voltage_max_v=float(cell.parameter_values["Upper voltage cut-off [V]"])
        obj._soc_definition=copy.deepcopy(cell.identity.get("initial_stoichiometry_definition"))
        obj._has_stoichiometry=bool(cell.template.has_stoichiometry)
        obj.empirical_aging=True
        obj._input_names=tuple(cell.template.input_names)
        obj._indices={key:obj._input_names.index(key) for key in (CURRENT_INPUT,AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT)}
        obj._u0=np.array([float(cell._inputs[key]) for key in obj._input_names])
        obj._u0[obj._indices[CURRENT_INPUT]]=float(anchor_current_a)
        if not obj.domain.current_min_a<=anchor_current_a<=obj.domain.current_max_a:
            raise ValueError("ROM anchor current is outside its declared domain")
        obj._anchor_retention=obj._u0[obj._indices[AREA_INPUT]]/obj.base_interfaces
        obj._anchor_extra_r=obj._u0[obj._indices[CONTACT_INPUT]]-obj.base_contact_ohm
        source=cell.simulation.built_model
        obj._nd=int(source.len_rhs);obj._na=int(source.len_alg)
        obj._source_y=np.asarray(cell._accepted_solution.all_ys[-1],float)[:,-1].copy()
        obj._anchor_time=float(cell.state["time_s"])
        obj._time=obj._anchor_time
        obj._anchor_x=obj._source_y[:obj._nd].copy()
        obj._scale=np.maximum(np.abs(obj._anchor_x),1.)
        symbolic,obj.symbolic_template_diagnostics=_symbolic_template(cell)
        for name in ("_f","_g","_jac","_g_jac","_inventory","_stoichiometry"):
            setattr(obj,name,symbolic[name])
        obj._anchor_z=obj._consistent(obj._anchor_x,obj._u0,obj._source_y[obj._nd:])
        anchor=np.r_[obj._anchor_x,obj._anchor_z]
        jf,jg=[np.asarray(value,float) for value in obj._jac(anchor,obj._u0)]
        zx=-np.linalg.solve(jg[:,obj._nd:],jg[:,:obj._nd])
        full_a=jf[:,:obj._nd]+jf[:,obj._nd:]@zx
        normalized_a=full_a*obj._scale[None,:]/obj._scale[:,None]
        gradients=np.asarray(symbolic["inventory_jac"](anchor,obj._u0),float)
        if np.max(np.abs(gradients[:,obj._nd:]))>1e-12:
            raise ValueError("Prototype requires source inventories independent of algebraic potentials")
        # Inventories must be affine in the actual discretized differential
        # state, rather than a tangent substitute for a nonlinear inventory.
        if np.max(np.abs(np.asarray(symbolic["inventory_hessian"](anchor,obj._u0),float)))>1e-12:
            raise ValueError("Nonlinear source lithium inventory needs a different constrained ROM")
        protected=[row[:obj._nd]*obj._scale for row in gradients[1:]]
        for j in symbolic["protected_indices"]:
            direction=np.zeros(obj._nd);direction[j]=1.;protected.append(direction)
        obj._forcing_currents=tuple(float(i) for i in forcing_currents_a)
        seeds,seed_availability=obj._training_seed_vectors()
        for snapshot in ([] if training_snapshots is None else training_snapshots):
            values=np.asarray(snapshot,float).reshape(-1)
            if values.shape not in ((obj._nd,),(obj._nd+obj._na,)):
                raise ValueError("Training snapshots must use this DFN differential/full state dimension")
            seeds.append((values[:obj._nd]-obj._anchor_x)/obj._scale)
        obj._basis,obj.basis_diagnostics=constrained_basis(gradients[0,:obj._nd]*obj._scale,
            protected,seeds,normalized_a,order)
        obj._a=obj._basis.T@normalized_a@obj._basis
        obj._z=np.zeros(obj._basis.shape[1]);obj._revision=0
        # The Jacobian's operating current is not the accepted runtime current.
        # Preserve the source cell's t=0/rest/last accepted observation exactly.
        obj._inputs=copy.deepcopy(cell._inputs)
        obj._counters=copy.deepcopy(cell._counters)
        obj._anchor_soc=float(cell.state["reference_soc"])
        obj._observer=cell.template.observer
        compile_policy=resolve_compile_policy(compile_online)
        activate_compile_policy(compile_policy)
        online_names=("_f","_g","_g_jac","_inventory","_stoichiometry")
        functions=[getattr(obj,name) for name in online_names]
        if compile_policy["compile_solver"]:
            from pybamm.codegen.compilation import aot_compile
            functions=aot_compile(functions)
            if any(fn.class_name()!="External" for fn in functions):
                raise RuntimeError("Selected ROM native functions fell back to the CasADi VM")
            for name,fn in zip(online_names,functions):setattr(obj,name,fn)
        receipts=[dict(function=name,function_class=fn.class_name(),
                       native_verified=fn.class_name()=="External") for name,fn in zip(online_names,functions)]
        obj.online_execution_policy=public_execution_policy(compile_policy,receipts)
        obj.online_execution_policy["scope"]="five_original_DFN_online_functions_only; Python_Newton_and_matrix_propagation_remain"
        obj.online_execution_policy["observer_function_class"]=obj._observer.class_name()
        obj._anchor_temperature=float(obj._observe(anchor,obj._u0)[1])-273.15
        obj._anchor_inventory=np.asarray(obj._inventory(anchor,obj._u0),float).reshape(-1)
        obj._transitions=OrderedDict();obj._forcing_cache=OrderedDict();obj._state_cache=None
        obj._candidate_receipts=OrderedDict();obj._preview_epoch=0
        obj.identity={"model":"M50T_composite_local_DFN_inventory_constrained_ROM_v1",
            "ROM_implementation_sha256":_IMPLEMENTATION_SHA256,
            "source_symbolic_graph_sha256":symbolic["actual_casadi_graph_sha256"],
            "runtime":{"python":platform.python_version(),"implementation":platform.python_implementation(),
                       "casadi":casadi.__version__,"numpy":np.__version__,"scipy":scipy.__version__},
            "online_compile_requested":compile_online,
            "online_function_classes":{name:fn.class_name() for name,fn in zip(online_names,functions)},
            "source_cell_fingerprint":copy.deepcopy(cell._fingerprint),
            "source_state_sha256":content_hash(obj._source_y.tolist()),
            "source_accepted_inputs":copy.deepcopy(obj._inputs),
            "linearization_anchor_inputs":dict(zip(obj._input_names,obj._u0.tolist())),
            "base_interfaces":obj.base_interfaces,"base_contact_ohm":obj.base_contact_ohm,
            "nominal_capacity_ah":obj.nominal_capacity_ah,
            "domain":asdict(obj.domain),"anchor_current_a":float(anchor_current_a),
            "forcing_currents_a":list(obj._forcing_currents),"basis":obj.basis_diagnostics,
            "operator_sha256":content_hash({"basis":obj._basis.tolist(),"a":obj._a.tolist(),"anchor":anchor.tolist()}),
            "diffusion_memory":"protected_source_DFN_block_Krylov_projection; no_cycle_reset",
            "input_nonlinearity":"original_DFN_rhs_at_anchor_and_original_nonlinear_algebraic_solve",
            "limitation":"frozen_local_state_Jacobian; no_global_SOC_temperature_ageing_qualification; endpoint_event_guards_only",
            "fallback":"reject_only; reconstructed_ROM_state_is_not_an_exact_DFN_checkpoint"}
        if seed_availability is not None:
            obj.identity["forcing_seed_availability"]=seed_availability
        obj._fingerprint=copy.deepcopy(obj.identity)
        obj._fingerprint_sha256=content_hash(obj._fingerprint)
        obj.operator_diagnostics={"source_differential_order":obj._nd,"source_algebraic_order":obj._na,
            "rom_order":len(obj._z),"max_real_eigenvalue_s_inv":float(np.max(np.linalg.eigvals(obj._a).real)),
            "algebraic_anchor_residual":float(np.max(np.abs(np.asarray(obj._g(anchor,obj._u0),float))))}
        return obj

    def _training_seed_vectors(self):
        """Collect exact source directions; an unavailable remote probe may be omitted."""
        current_index=self._indices[CURRENT_INPUT]
        anchor_current=float(self._u0[current_index])
        accepted_current=float(self._source_cell._inputs[CURRENT_INPUT])
        seeds=[]
        used_currents=[]
        omitted=[]
        line_search_failure=("ROM original-DFN algebraic consistency rejected: "
                             "Original DFN algebraic line search stalled")
        for current in self._forcing_currents:
            if not self.domain.current_min_a<=current<=self.domain.current_max_a:
                raise ValueError("ROM training forcing is outside the declared current domain")
            trial_u=self._u0.copy();trial_u[current_index]=current
            try:
                trial_z=self._consistent(self._anchor_x,trial_u,self._anchor_z)
            except ROMDomainError as error:
                if (str(error)!=line_search_failure or abs(current-anchor_current)<2.
                        or abs(current-accepted_current)<2.):
                    raise
                # This current is only a basis-training sample. The requested
                # operating current and accepted cell state still need an exact
                # source residual solve, and runtime guard checks remain active.
                omitted.append(dict(current_a=current,reason=str(error)))
                continue
            seeds.append(np.asarray(self._f(np.r_[self._anchor_x,trial_z],trial_u),float).reshape(-1)/self._scale)
            used_currents.append(current)
        if omitted and len(set(used_currents))<3:
            raise ROMDomainError("Fewer than three distinct configured ROM forcing probes converged: "
                                 +str(omitted))
        availability=(dict(used_currents_a=used_currents,omitted=omitted,
                           minimum_distance_from_anchor_and_accepted_current_a=2.,
                           minimum_converged_distinct_probes=3) if omitted else None)
        return seeds,availability

    def _consistent(self,x,u,guess):
        try:
            result=np.asarray(guess,float).reshape(-1).copy()
            for _ in range(50):
                y=np.r_[x,result];residual=np.asarray(self._g(y,u),float).reshape(-1)
                norm=float(np.max(np.abs(residual)))
                if np.isfinite(result).all() and norm<=1e-10:return result
                jacobian=np.asarray(self._g_jac(y,u),float)
                change=np.linalg.solve(jacobian,-residual)
                for attempt in range(16):
                    candidate=result+change*(.5**attempt)
                    after=np.asarray(self._g(np.r_[x,candidate],u),float).reshape(-1)
                    if np.isfinite(after).all() and float(np.max(np.abs(after)))<norm:
                        result=candidate;break
                else:raise ValueError("Original DFN algebraic line search stalled")
            raise ValueError("Original DFN algebraic residual not converged")
        except Exception as error:
            raise ROMDomainError("ROM original-DFN algebraic consistency rejected: "+str(error)) from error

    def _observe(self,y,u):
        return np.asarray(self._observer(self._time,y,u),float).reshape(-1)

    def _forcing(self,u):
        key=tuple(float(v) for v in u)
        if key not in self._forcing_cache:
            z=self._consistent(self._anchor_x,u,self._anchor_z)
            full=np.asarray(self._f(np.r_[self._anchor_x,z],u),float).reshape(-1)/self._scale
            self._forcing_cache[key]=self._basis.T@full
            if len(self._forcing_cache)>128:self._forcing_cache.popitem(last=False)
        self._forcing_cache.move_to_end(key)
        return self._forcing_cache[key]

    def _decode(self,reduced,u):
        x=self._anchor_x+self._scale*(self._basis@reduced)
        z=self._consistent(x,u,self._anchor_z)
        return np.r_[x,z]

    def _state(self,reduced,u,counters,time):
        y=self._decode(reduced,u);values=self._observe(y,u)
        inventory=np.asarray(self._inventory(y,u),float).reshape(-1)
        stoichiometry=np.asarray(self._stoichiometry(y,u),float).reshape(-1)
        temperature=float(values[1])-273.15
        reference_soc=self.initial_soc-counters["net_discharge_ah"]/self.nominal_capacity_ah
        if (not np.isfinite(values).all() or not np.isfinite(inventory).all()
                or not self._voltage_min_v<=float(values[0])<=self._voltage_max_v or float(values[3])<=0
                or not np.isfinite(stoichiometry).all() or np.any(stoichiometry<=0) or np.any(stoichiometry>=1)):
            raise ROMDomainError("ROM reconstructed voltage/concentration is outside physical guard bounds")
        if (abs(reference_soc-self._anchor_soc)>self.domain.soc_radius_fraction+1e-12
                or abs(temperature-self._anchor_temperature)>self.domain.temperature_radius_c+1e-10):
            raise ROMDomainError("ROM SOC/temperature left its declared local validity domain")
        residual=float(inventory[0]-self._anchor_inventory[0])
        if abs(residual)>max(1e-12,abs(self._anchor_inventory[0])*1e-10):
            raise ROMDomainError("ROM total lithium inventory conservation guard failed")
        definition=self._soc_definition
        electrode_soc=((float(values[2])-definition["x_0"])/(definition["x_100"]-definition["x_0"])
                       if definition and self._has_stoichiometry else None)
        return {"time_s":float(time),"cell_current_a":float(u[self._indices[CURRENT_INPUT]]),
            "ambient_c":float(u[self._indices[AMBIENT_INPUT]])-273.15,
            "voltage_v":float(values[0]),"temperature_c":temperature,
            "reference_soc":reference_soc,"soc_electrode_reference":electrode_soc,
            "nominal_capacity_ah":self.nominal_capacity_ah,"capacity_soh":None,
            "capacity_soh_reason":"local_ROM_does_not_add_a_SOH_estimator",
            "electrolyte_concentration_min_mol_m3":float(values[3]),
            "electrolyte_concentration_max_mol_m3":float(values[4]),
            "counters":copy.deepcopy(counters),"lithium_inventory_mol":float(inventory[0]),
            "lithium_inventory_residual_mol":residual,
            "negative_lithium_inventory_mol":float(inventory[1]),
            "positive_lithium_inventory_mol":float(inventory[2]),
            "electrolyte_lithium_inventory_mol":float(inventory[3]),
            "rom_scope":"experimental_bounded_local_DFN_projection_not_real_vehicle_truth"}

    @property
    def state(self):
        if self._state_cache is None:
            self._state_cache=self._state(self._z,self._u_array(),self._counters,self._time)
        return copy.deepcopy(self._state_cache)

    def _u_array(self):return np.array([self._inputs[name] for name in self._input_names],float)

    def preview_step(self,dt,cell_current_a,ambient_c,*,capacity_retention=1.,extra_resistance_ohm=0.):
        values=(dt,cell_current_a,ambient_c,capacity_retention,extra_resistance_ohm)
        if any(isinstance(v,bool) or not isinstance(v,(int,float,np.number)) or not math.isfinite(v) for v in values):
            raise ValueError("ROM step needs finite numeric inputs")
        if (dt<=0 or dt>self.domain.max_step_s or self._time+dt-self._anchor_time>self.domain.max_horizon_s+1e-10
                or not self.domain.current_min_a<=cell_current_a<=self.domain.current_max_a
                or abs(ambient_c-self._anchor_temperature)>self.domain.temperature_radius_c
                or abs(capacity_retention-self._anchor_retention)>1e-12
                or abs(extra_resistance_ohm-self._anchor_extra_r)>1e-12):
            raise ROMDomainError("ROM input/horizon/retention/contact-R is outside its declared local domain")
        u=self._u0.copy();u[self._indices[CURRENT_INPUT]]=cell_current_a;u[self._indices[AMBIENT_INPUT]]=ambient_c+273.15
        if dt not in self._transitions:
            self._transitions[dt]=zoh_transition(self._a,float(dt))
            if len(self._transitions)>32:self._transitions.popitem(last=False)
        self._transitions.move_to_end(dt)
        phi,gamma,mean_phi,mean_gamma=self._transitions[dt]
        forcing=self._forcing(u);reduced=phi@self._z+gamma@forcing
        mean_reduced=mean_phi@self._z+mean_gamma@forcing
        counters=copy.deepcopy(self._counters);ah=cell_current_a*dt/3600
        counters["accepted_steps"]+=1;counters["net_discharge_ah"]+=ah
        counters["discharge_ah"]+=max(ah,0.);counters["charge_ah"]+=max(-ah,0.);counters["throughput_ah"]+=abs(ah)
        state=self._state(reduced,u,counters,self._time+dt)
        mean_y=np.r_[self._anchor_x+self._scale*(self._basis@mean_reduced),self._anchor_z]
        mean_temperature=float(self._observe(mean_y,u)[1])-273.15
        candidate={"owner":self,"revision":self._revision,"z":reduced,"inputs":dict(zip(self._input_names,u.tolist())),
            "counters":counters,"time_s":self._time+dt,"state":state,
            "mean_temperature_c":mean_temperature,
            "mean_heat_to_boundary_w":self.thermal_boundary_conductance_w_k*(mean_temperature-ambient_c)}
        candidate["token"]=object()
        self._candidate_receipts[candidate["token"]]=(self._preview_epoch,self._candidate_digest(candidate))
        if len(self._candidate_receipts)>128:self._candidate_receipts.popitem(last=False)
        return candidate

    @staticmethod
    def _candidate_digest(candidate):
        return content_hash({name:(candidate[name].tolist() if name=="z" else candidate[name])
            for name in ("revision","z","inputs","counters","time_s","state",
                         "mean_temperature_c","mean_heat_to_boundary_w")})

    def preview_state(self,candidate):
        if candidate.get("owner") is not self or candidate.get("revision")!=self._revision:
            raise ValueError("Stale or foreign ROM trial")
        receipt=self._candidate_receipts.get(candidate.get("token"))
        if receipt!=(self._preview_epoch,self._candidate_digest(candidate)):
            raise ValueError("Unrecognized or modified ROM trial")
        return copy.deepcopy(candidate["state"])

    def commit_preview(self,candidate):
        state=self.preview_state(candidate)
        self._z=candidate["z"].copy();self._inputs=copy.deepcopy(candidate["inputs"])
        self._counters=copy.deepcopy(candidate["counters"]);self._time=float(candidate["time_s"]);self._revision+=1
        self._state_cache=copy.deepcopy(state)
        self._candidate_receipts.clear();self._preview_epoch+=1
        return state

    def step(self,*args,**kwargs):return self.commit_preview(self.preview_step(*args,**kwargs))

    def runtime_snapshot(self):
        return (self._z.copy(),copy.deepcopy(self._inputs),copy.deepcopy(self._counters),self._time,self._revision)

    def restore_runtime(self,snapshot):
        self._z=snapshot[0].copy();self._inputs=copy.deepcopy(snapshot[1]);self._counters=copy.deepcopy(snapshot[2])
        self._time=float(snapshot[3]);self._revision=int(snapshot[4])
        self._state_cache=None
        self._candidate_receipts.clear();self._preview_epoch+=1

    def checkpoint(self):
        return seal_checkpoint({"schema_version":SCHEMA_VERSION,"engine":"M50TLocalDFNROM",
            "fingerprint_sha256":self._fingerprint_sha256,"reduced_state":self._z.tolist(),
            "inputs":copy.deepcopy(self._inputs),"counters":copy.deepcopy(self._counters),
            "time_s":self._time,"revision":self._revision,
            "state_basis":"local_ROM_coordinates; not_a_full_DFN_checkpoint"})

    def restore_checkpoint(self,saved):
        validate_checkpoint(saved)
        if saved.get("engine")!="M50TLocalDFNROM" or saved.get("fingerprint_sha256")!=self._fingerprint_sha256:
            raise ValueError("ROM checkpoint needs the identical DFN-derived operator and domain")
        reduced=np.asarray(saved["reduced_state"],float)
        if reduced.shape!=self._z.shape:raise ValueError("Incomplete reduced ROM state")
        u=np.array([saved["inputs"][name] for name in self._input_names],float)
        elapsed=float(saved["time_s"])-self._anchor_time
        counters=saved["counters"]
        if (not 0<=elapsed<=self.domain.max_horizon_s+1e-10
                or not self.domain.current_min_a<=u[self._indices[CURRENT_INPUT]]<=self.domain.current_max_a
                or abs(u[self._indices[AMBIENT_INPUT]]-273.15-self._anchor_temperature)>self.domain.temperature_radius_c
                or type(saved["revision"]) is not int or saved["revision"]<0
                or type(counters.get("accepted_steps")) is not int or counters["accepted_steps"]<0
                or any(counters[name]<0 for name in ("charge_ah","discharge_ah","throughput_ah"))
                or not math.isclose(counters["net_discharge_ah"],counters["discharge_ah"]-counters["charge_ah"],abs_tol=1e-12)
                or not math.isclose(counters["throughput_ah"],counters["discharge_ah"]+counters["charge_ah"],abs_tol=1e-12)):
            raise ValueError("Saved ROM domain, counters or accepted clock are invalid")
        if (abs(u[self._indices[AREA_INPUT]]-self._u0[self._indices[AREA_INPUT]])>1e-12
                or abs(u[self._indices[CONTACT_INPUT]]-self._u0[self._indices[CONTACT_INPUT]])>1e-12):
            raise ValueError("Saved ROM material-property inputs differ from the local operator")
        self._state(reduced,u,saved["counters"],saved["time_s"])
        self._z=reduced;self._inputs=copy.deepcopy(saved["inputs"]);self._counters=copy.deepcopy(saved["counters"])
        self._time=float(saved["time_s"]);self._revision=int(saved["revision"])
        self._state_cache=None
        self._candidate_receipts.clear();self._preview_epoch+=1

    def reconstruct_full_state(self):
        """Approximate source-sized state for diagnostics, NOT a valid DFN restart."""
        return self._decode(self._z,self._u_array()).copy()
