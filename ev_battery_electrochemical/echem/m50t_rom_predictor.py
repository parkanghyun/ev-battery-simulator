"""Optional ROM endpoint-current guesses, with no physical-state acceptance.

Every call starts from the real accepted full DFN concentrations/derivatives.
Cached charts project that state, then approximate one endpoint solely to propose
parallel branch currents. Exact requested q/contact-R enter original DFN f/g;
the frozen local Jacobian is used only inside explicit engineering envelopes.
This is NOT a fixed-q LocalDFNROM accepted-state calculation or data generator.

The caller MUST independently integrate/correct/check/commit the original DFN
with its unchanged KCL/voltage/event constraints, and retry its ordinary solver
if this initial guess is unhelpful. Predictor caches never belong in a battery
checkpoint. No production default imports or activates this module.
"""
from __future__ import annotations

import copy
from dataclasses import asdict,dataclass
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from .checkpoint import content_hash
from .engine import AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT,StepRejectedError
from .m50t_rom import LocalDFNROM,ROMDomain,ROMDomainError
from .m50t_rom_batch import BatchedLocalDFNROM,batch_zoh_transition


@dataclass(frozen=True)
class PredictorOptions:
    order:int=16
    max_chart_builds_per_call:int=2
    cold_build_budget_seconds:float=.5
    online_budget_seconds:float=.05
    max_iterations:int=8
    max_line_searches:int=5
    proxy_voltage_tolerance_v:float=2e-5
    minimum_spread_improvement:float=.5
    current_limit_a:float=3.
    q_envelope:float=.005
    extra_resistance_envelope_ohm:float=.001
    soc_radius_fraction:float=.02
    temperature_radius_c:float=3.
    chart_horizon_s:float=120.
    max_step_s:float=10.
    projection_infinity_tolerance:float=.002
    projection_voltage_tolerance_v:float=.002
    projection_temperature_tolerance_c:float=.1
    compile_online:object="auto"

    def __post_init__(self):
        for name in ("order","max_chart_builds_per_call","max_iterations","max_line_searches"):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError("Positive integer predictor option required: "+name)
        for name,value in asdict(self).items():
            if name=="compile_online":continue
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError("Positive finite predictor option required: "+name)
        if self.minimum_spread_improvement>=1:raise ValueError("Spread improvement fraction must be below1")
        if type(self.compile_online) is not bool and self.compile_online!="auto":
            raise ValueError("Predictor compile_online must be bool or auto")


class _PredictorBudget(RuntimeError):pass


def _source_token(engine):
    """Small immutable witness of accepted full states, not solver caches."""
    solution=engine._accepted_solution
    digest=hashlib.sha256()
    for values in (solution.all_ys[-1],solution.all_yps[-1]):
        digest.update(np.ascontiguousarray(np.asarray(values,float)[:,-1]).tobytes())
    digest.update(content_hash(dict(time=float(solution.t[-1]),inputs=engine._inputs,counters=engine._counters)).encode())
    return digest.hexdigest()


class ROMCurrentPredictor:
    def __init__(self,engines,weights,*,current_bound=12.,voltage_tolerance_v=1e-6,
                 current_tolerance_a=1e-7,compile_online="auto",options=None):
        self.engines=list(engines);self.count=len(self.engines)
        if np.asarray(weights).dtype.kind=="b":raise ValueError("Boolean parallel weights are invalid")
        self.weights=np.asarray(weights,float).copy()
        if (not self.count or len({id(e) for e in self.engines})!=self.count
                or self.weights.shape!=(self.count,) or not np.isfinite(self.weights).all()
                or np.any(self.weights<1) or np.any(self.weights!=np.floor(self.weights))):
            raise ValueError("Predictor needs distinct engines and positive integer parallel weights")
        if options is None:options=PredictorOptions(compile_online=compile_online)
        elif isinstance(options,dict):options=PredictorOptions(**options)
        if not isinstance(options,PredictorOptions):raise ValueError("Predictor options must be PredictorOptions or a dictionary")
        self.options=options
        for value in (current_bound,voltage_tolerance_v,current_tolerance_a):
            if isinstance(value,bool) or not isinstance(value,(int,float,np.number)) or not math.isfinite(value) or value<=0:
                raise ValueError("Positive finite predictor circuit bounds required")
        self.current_bound=float(current_bound);self.current_tolerance_a=float(current_tolerance_a)
        self.voltage_tolerance_v=float(voltage_tolerance_v)
        self._charts=[None]*self.count;self._projection_cache=[None]*self.count;self._blocks=None
        self._rom_factory=LocalDFNROM.from_cell
        self.last_diagnostics={}
        self.identity=dict(role="approximate_parameter_envelope_initial_current_seed_only",
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            local_ROM_implementation_sha256=hashlib.sha256(Path(__file__).with_name("m50t_rom.py").read_bytes()).hexdigest(),
            options=asdict(options),parallel_weights=self.weights.astype(int).tolist(),
            final_acceptance="original_full_DFN_only_with_original_KCL_voltage_and_event_guards",
            q_R_handling="exact_requested_inputs_to_original_functions; frozen_Jacobian_only_within_explicit_seed_envelope",
            accepted_ROM_states=0,checkpoint_owner=False)

    def _vector(self,value,default,name):
        if value is None:return np.asarray(default,float).copy()
        raw=np.asarray(value)
        if raw.dtype.kind not in "fiu" or raw.dtype.kind=="b":raise ValueError("Finite numeric "+name+" required")
        result=np.full(self.count,float(raw)) if raw.ndim==0 else raw.astype(float)
        if result.shape!=(self.count,) or not np.isfinite(result).all():raise ValueError("One finite "+name+" per branch required")
        return result

    def _contexts(self):
        contexts=[]
        for engine in self.engines:
            state=engine.state;solution=engine._accepted_solution
            y=np.asarray(solution.all_ys[-1],float)[:,-1].copy()
            contexts.append(dict(y=y,state=state,time=float(solution.t[-1]),
                inputs=copy.deepcopy(engine._inputs),token=_source_token(engine)))
        times=[c["time"] for c in contexts]
        if max(times)-min(times)>1e-7:raise ValueError("Predictor source DFN clocks differ")
        return contexts

    def _unchanged(self,before):
        if before!=[_source_token(engine) for engine in self.engines]:
            raise RuntimeError("ROM predictor mutated an accepted full DFN state")

    def _prepare_charts(self,contexts,*,maximum,deadline,diagnostics):
        built=0
        for index,(engine,context) in enumerate(zip(self.engines,contexts)):
            chart=self._charts[index]
            if chart is not None:
                source_soc=context["state"]["reference_soc"]
                q=context["inputs"][AREA_INPUT]/engine.base_interfaces
                r=context["inputs"][CONTACT_INPUT]-engine.base_contact_ohm
                stale=(context["time"]<chart._anchor_time-1e-9
                    or context["time"]-chart._anchor_time>self.options.chart_horizon_s
                    or abs(source_soc-chart._anchor_soc)>self.options.soc_radius_fraction
                    or abs(context["state"]["temperature_c"]-chart._anchor_temperature)>self.options.temperature_radius_c
                    or abs(q-chart._anchor_retention)>self.options.q_envelope
                    or abs(r-chart._anchor_extra_r)>self.options.extra_resistance_envelope_ohm)
                if stale:
                    if context["time"]<chart._anchor_time-1e-9:diagnostics["future_anchor_invalidations"]+=1
                    self._charts[index]=None;self._projection_cache[index]=None;self._blocks=None
            if self._charts[index] is not None:continue
            if built>=maximum or time.perf_counter()>deadline:continue
            limit=min(self.current_bound,self.options.current_limit_a)
            domain=ROMDomain(current_min_a=-limit,current_max_a=limit,
                soc_radius_fraction=self.options.soc_radius_fraction,temperature_radius_c=self.options.temperature_radius_c,
                max_step_s=self.options.max_step_s,max_horizon_s=self.options.chart_horizon_s)
            forcing=tuple(sorted(set((-limit,-min(1.,limit),0.,min(1.,limit),limit))))
            chart=self._rom_factory(engine,order=self.options.order,domain=domain,
                forcing_currents_a=forcing,anchor_current_a=min(1.,limit),compile_online=self.options.compile_online)
            self._charts[index]=chart;self._projection_cache[index]=None;self._blocks=None;built+=1
        diagnostics["charts_built"]+=built
        diagnostics["charts_available"]=sum(chart is not None for chart in self._charts)
        return diagnostics["charts_available"]==self.count

    def warmup(self,*,max_wall_seconds=10.):
        if not math.isfinite(max_wall_seconds) or max_wall_seconds<=0:raise ValueError("Positive warmup budget required")
        began=time.perf_counter();before=[_source_token(e) for e in self.engines]
        diagnostics=dict(charts_built=0,charts_available=0,future_anchor_invalidations=0)
        try:
            complete=self._prepare_charts(self._contexts(),maximum=self.count,deadline=began+max_wall_seconds,diagnostics=diagnostics)
            diagnostics.update(status="warmup_ready" if complete else "warmup_budget_exhausted",wall_seconds=time.perf_counter()-began)
            self.last_diagnostics=diagnostics;return copy.deepcopy(diagnostics)
        finally:self._unchanged(before)

    def _project(self,index,context):
        chart=self._charts[index];cached=self._projection_cache[index]
        if cached is not None and cached[0]==context["token"] and cached[1] is chart:return cached[2],cached[3]
        x=context["y"][:chart._nd]
        normalized=(x-chart._anchor_x)/chart._scale
        z=chart._basis.T@normalized
        residual=normalized-chart._basis@z
        error=float(np.max(np.abs(residual)))
        if error>self.options.projection_infinity_tolerance:
            raise ROMDomainError("DFN-to-predictor diffusion-state projection residual exceeded its envelope")
        u=np.array([context["inputs"][name] for name in chart._input_names],float)
        projected_x=chart._anchor_x+chart._scale*(chart._basis@z)
        algebraic=chart._consistent(projected_x,u,chart._anchor_z)
        values=np.asarray(chart._observer(context["time"],np.r_[projected_x,algebraic],u),float).reshape(-1)
        voltage_error=abs(float(values[0])-context["state"]["voltage_v"])
        temperature_error=abs(float(values[1])-273.15-context["state"]["temperature_c"])
        if (not np.isfinite(values).all() or voltage_error>self.options.projection_voltage_tolerance_v
                or temperature_error>self.options.projection_temperature_tolerance_c):
            raise ROMDomainError("DFN-to-predictor accepted voltage/temperature reconstruction guard failed")
        receipt=dict(normalized_diffusion_residual=error,accepted_voltage_error_v=voltage_error,
                     accepted_temperature_error_c=temperature_error)
        self._projection_cache[index]=(context["token"],chart,z.copy(),receipt)
        return z,receipt

    def _ensure_blocks(self):
        if self._blocks is not None:return
        groups={}
        for index,chart in enumerate(self._charts):
            key=(chart.identity.get("source_symbolic_graph_sha256"),
                hashlib.sha256(chart._observer.serialize().encode()).hexdigest(),chart._nd,chart._na,len(chart._z))
            groups.setdefault(key,[]).append(index)
        self._blocks=[dict(indices=np.array(indices,int),batch=BatchedLocalDFNROM([self._charts[j] for j in indices]))
                      for indices in groups.values()]

    def _project_kcl(self,currents,target):
        bound=min(self.current_bound,self.options.current_limit_a)
        # Most Newton guesses are interior. A common unbounded shift gives the
        # exact weighted KCL solution without a70..90-iteration clipping search.
        shifted=currents+(target-float(self.weights@currents))/float(sum(self.weights))
        if np.isfinite(shifted).all() and np.all(np.abs(shifted)<=bound):
            return shifted
        low,high=-bound-float(np.max(currents)),bound-float(np.min(currents))
        for _ in range(90):
            middle=(low+high)/2;result=np.clip(currents+middle,-bound,bound)
            error=float(self.weights@result-target)
            if abs(error)<=min(self.current_tolerance_a*.01,1e-10):return result
            if error>0:high=middle
            else:low=middle
        return np.clip(currents+(low+high)/2,-bound,bound)

    def predict(self,dt,target,ambient_c=25.,*,boundary_temperatures_c=None,capacity_retention=None,
                extra_resistance_ohm=None,initial_currents_a=None,initial_currents=None):
        began=time.perf_counter()
        if any(isinstance(v,bool) or not isinstance(v,(int,float,np.number)) or not math.isfinite(v) for v in (dt,target,ambient_c)):
            raise ValueError("Finite predictor interval/current/ambient required")
        if dt<=0 or ambient_c<=-273.15:raise ValueError("Positive predictor interval and physical ambient required")
        if initial_currents is not None:
            if initial_currents_a is not None:raise ValueError("Specify only one predictor initial-current argument")
            initial_currents_a=initial_currents
        contexts=self._contexts();before=[c["token"] for c in contexts]
        retention=self._vector(capacity_retention,[1.]*self.count,"retention")
        resistance=self._vector(extra_resistance_ohm,[0.]*self.count,"extra resistance")
        boundary=self._vector(boundary_temperatures_c,[ambient_c]*self.count,"boundary temperature")
        initial=self._vector(initial_currents_a,[c["state"]["cell_current_a"] for c in contexts],"initial current")
        if np.any((retention<.1)|(retention>1.05)) or np.any(resistance<0) or np.any(boundary<=-273.15):
            raise ValueError("Predictor material/thermal requests are outside physical bounds")
        diagnostics=dict(role=self.identity["role"],used=False,charts_built=0,charts_available=0,
            future_anchor_invalidations=0,rom_trials=0,DFN_acceptance_required=True,accepted_ROM_states=0,
            material_envelope_q=self.options.q_envelope,material_envelope_extra_R_ohm=self.options.extra_resistance_envelope_ohm)
        best=None;start_spread=None;online_start=None
        def finish(reason,currents=None):
            diagnostics.update(reason=reason,used=currents is not None,wall_seconds=time.perf_counter()-began)
            self.last_diagnostics=copy.deepcopy(diagnostics)
            return dict(currents_a=None if currents is None else currents.copy(),diagnostics=copy.deepcopy(diagnostics))
        try:
            bound=min(self.current_bound,self.options.current_limit_a)
            if dt>self.options.max_step_s or abs(target)>sum(self.weights)*bound:
                return finish("interval_or_target_outside_proxy_envelope")
            # Avoid a pointless cold build for an unanchored large q/R request.
            accepted_q=np.array([c["inputs"][AREA_INPUT]/e.base_interfaces for c,e in zip(contexts,self.engines)])
            accepted_r=np.array([c["inputs"][CONTACT_INPUT]-e.base_contact_ohm for c,e in zip(contexts,self.engines)])
            if (np.any(np.abs(retention-accepted_q)>self.options.q_envelope)
                    or np.any(np.abs(resistance-accepted_r)>self.options.extra_resistance_envelope_ohm)):
                return finish("requested_material_jump_outside_predictor_envelope")
            if not self._prepare_charts(contexts,maximum=self.options.max_chart_builds_per_call,
                    deadline=began+self.options.cold_build_budget_seconds,diagnostics=diagnostics):
                return finish("cold_chart_budget_incomplete")
            if time.perf_counter()-began>self.options.cold_build_budget_seconds:
                return finish("cold_chart_wall_budget_exhausted")
            if (any(abs(retention[j]-chart._anchor_retention)>self.options.q_envelope
                    or abs(resistance[j]-chart._anchor_extra_r)>self.options.extra_resistance_envelope_ohm
                    or abs(boundary[j]-chart._anchor_temperature)>self.options.temperature_radius_c
                    for j,chart in enumerate(self._charts))):
                return finish("request_outside_cached_chart_envelope")
            projected=[];projection_errors=[]
            for index,context in enumerate(contexts):
                z,receipt=self._project(index,context);projected.append(z);projection_errors.append(receipt)
            diagnostics["projection_errors"]=projection_errors
            self._ensure_blocks();diagnostics["symbolic_blocks"]=len(self._blocks)
            online_start=time.perf_counter();voltage_cache={}
            def voltages(currents):
                key=np.ascontiguousarray(currents).tobytes()
                if key in voltage_cache:return voltage_cache[key]
                if time.perf_counter()-online_start>self.options.online_budget_seconds:raise _PredictorBudget()
                result=np.empty(self.count)
                for block in self._blocks:
                    ids=block["indices"];batch=block["batch"]
                    batch._times=np.array([contexts[j]["time"] for j in ids])
                    u=batch._u0.copy();u[:,batch._indices[CURRENT_INPUT]]=currents[ids]
                    u[:,batch._indices[AMBIENT_INPUT]]=boundary[ids]+273.15
                    u[:,batch._indices[AREA_INPUT]]=batch.base_interfaces*retention[ids]
                    u[:,batch._indices[CONTACT_INPUT]]=batch.base_contact_ohm+resistance[ids]
                    algebraic=batch._consistent(batch._anchor_x,u,batch._anchor_z)
                    forcing=batch._mapped("_f",np.concatenate((batch._anchor_x,algebraic),axis=1),u)/batch._scale
                    forcing=np.einsum("ndr,nd->nr",batch._basis,forcing,optimize=True)
                    if dt not in batch._transitions:
                        batch._transitions[dt]=batch_zoh_transition(batch._a,dt)
                        if len(batch._transitions)>32:batch._transitions.popitem(last=False)
                    phi,gamma,_,_=batch._transitions[dt]
                    z=np.stack([projected[j] for j in ids])
                    endpoint=np.einsum("nij,nj->ni",phi,z,optimize=True)+np.einsum("nij,nj->ni",gamma,forcing,optimize=True)
                    x=batch._anchor_x+batch._scale*np.einsum("ndr,nr->nd",batch._basis,endpoint,optimize=True)
                    algebraic=batch._consistent(x,u,batch._anchor_z)
                    y=np.concatenate((x,algebraic),axis=1);values=batch._mapped("_observer",y,u)
                    stoich=batch._mapped("_stoichiometry",y,u)
                    if (not np.isfinite(values).all() or not np.isfinite(stoich).all()
                            or np.any(values[:,0]<batch._voltage_min_v) or np.any(values[:,0]>batch._voltage_max_v)
                            or np.any(values[:,3]<=0) or np.any(stoich<=0) or np.any(stoich>=1)):
                        raise ROMDomainError("Predictor endpoint observation left source physical guards")
                    result[ids]=values[:,0]
                diagnostics["rom_trials"]+=1;voltage_cache[key]=result
                return result
            projected_last=self._project_kcl(initial,target)
            uniform=np.full(self.count,target/float(sum(self.weights)))
            # Uniform currents avoid inheriting opposite-sign branch guesses
            # from the preceding high-power interval near the SiOx switch.
            uniform_spread=float(np.ptp(voltages(uniform)))
            best=(uniform_spread,uniform.copy())
            if np.max(np.abs(projected_last-uniform))<=1e-14:
                last_spread=uniform_spread
            else:
                last_spread=float(np.ptp(voltages(projected_last)))
                if last_spread<best[0]:best=(last_spread,projected_last.copy())
            start_spread=last_spread;currents=best[1].copy()
            diagnostics.update(initial_proxy_voltage_spread_v=start_spread,
                projected_last_proxy_voltage_spread_v=last_spread,uniform_proxy_voltage_spread_v=uniform_spread,
                initial_seed_basis="uniform" if uniform_spread<=last_spread else "projected_last")
            for iteration in range(self.options.max_iterations):
                voltage=voltages(currents);spread=float(np.ptp(voltage))
                if best is None or spread<best[0]:best=(spread,currents.copy())
                diagnostics["iterations"]=iteration+1
                if spread<=self.options.proxy_voltage_tolerance_v:break
                probe=np.minimum(.1,np.maximum(1e-6,np.abs(currents)*1e-3))
                plus=np.minimum(bound,currents+probe);minus=np.maximum(-bound,currents-probe)
                slope=(voltages(plus)-voltages(minus))/(plus-minus)
                if not np.isfinite(slope).all() or np.any(slope>=-1e-8):
                    return finish("proxy_nonnegative_or_nonfinite_branch_slope")
                common=float((target-self.weights@currents+self.weights@(voltage/slope))/sum(self.weights/slope))
                correction=(common-voltage)/slope
                for attempt in range(self.options.max_line_searches):
                    proposed=self._project_kcl(currents+correction*(.5**attempt),target)
                    proposed_spread=float(np.ptp(voltages(proposed)))
                    if proposed_spread<spread:
                        currents=proposed
                        if proposed_spread<best[0]:best=(proposed_spread,proposed.copy())
                        break
                else:return finish("proxy_line_search_stalled")
            final_spread,currents=best
            diagnostics.update(initial_proxy_voltage_spread_v=start_spread,max_proxy_voltage_spread_v=final_spread,
                kcl_residual_a=abs(float(self.weights@currents-target)),online_seconds=time.perf_counter()-online_start,
                proxy_converged=final_spread<=self.options.proxy_voltage_tolerance_v)
            if (final_spread>self.options.proxy_voltage_tolerance_v
                    and final_spread>start_spread*(1-self.options.minimum_spread_improvement)):
                return finish("proxy_did_not_improve_enough")
            if diagnostics["kcl_residual_a"]>self.current_tolerance_a or np.any(np.abs(currents)>self.current_bound):
                return finish("proxy_current_constraint_guard_failed")
            return finish("seed_only_requires_full_DFN_corrector",currents)
        except _PredictorBudget:
            if best is not None and start_spread is not None:
                spread,currents=best
                kcl=abs(float(self.weights@currents-target))
                diagnostics.update(max_proxy_voltage_spread_v=spread,kcl_residual_a=kcl,
                    online_seconds=time.perf_counter()-online_start,
                    best_partial_spread_improvement_fraction=(1.-spread/start_spread) if start_spread>0 else 0.,
                    proxy_converged=spread<=self.options.proxy_voltage_tolerance_v)
                if (spread<=start_spread*(1-self.options.minimum_spread_improvement)
                        and start_spread>0 and kcl<=self.current_tolerance_a
                        and np.isfinite(currents).all() and np.all(np.abs(currents)<=self.current_bound)):
                    return finish("online_budget_use_improved_partial_seed",currents)
            return finish("online_prediction_budget_exhausted")
        except (ROMDomainError,StepRejectedError,ValueError,RuntimeError) as error:
            diagnostics["fallback_detail"]=str(error)
            return finish("local_proxy_unavailable")
        finally:self._unchanged(before)
