"""Pinned distinct-state IDAKLU row batching; every cell keeps its full state.

The adapter mirrors public BaseSolver.step's time shift, consistent IC,
extrapolation, event and endpoint checks. It batches only independent scratch
previews sharing the exact processed template. No result is accepted here.
Native group execution uses the original num_threads=1/num_solvers=1 policy.
"""
from __future__ import annotations

import math
import numpy as np
import pybamm


def eligible(engines):
    """Unsupported engines/versions safely use the original sequential route."""
    from .shared_engine import SharedDFNCellEngine
    if len(engines)<2 or pybamm.__version__!="26.10.1.1":return False
    if not all(type(e) is SharedDFNCellEngine for e in engines):return False
    template=engines[0].template
    if any(e.template is not template for e in engines):return False
    if len({id(e) for e in engines})!=len(engines):return False
    model=template.prototype.simulation.built_model
    solver=template.prototype.simulation.solver
    return bool(solver._options.get("calc_ic") and not getattr(model,"calculate_sensitivities",[]))


def preview_batch(engines,dt,currents,boundaries,retentions,resistances):
    if not eligible(engines):raise ValueError("Cells cannot use the pinned shared-graph batch adapter")
    with engines[0].template.lock:
        return _batch_previews_locked(engines,dt,currents,boundaries,retentions,resistances)


def _batch_previews_locked(engines,dt,currents,boundaries,retentions,resistances):
    """Scratch solves only; never accept a partially successful row batch.

    This uses the SAME consistent-IC preparation as public step: accepted
    differential states seed each row, and its derivatives are recomputed for
    the NEW inputs. Saved derivatives are kept/checked independently; ordinary
    public step does not feed the old interval's yp as the new IC derivative.
    """
    import numpy as np
    import pybamm
    from echem.engine import (StepRejectedError,CURRENT_INPUT,AMBIENT_INPUT,
                              AREA_INPUT,CONTACT_INPUT,_number)
    from echem.shared_engine import SharedDFNCellEngine
    if pybamm.__version__!="26.10.1.1":
        raise RuntimeError("Experimental private adapter is pinned to PyBaMM26.10.1.1")
    if not engines or not all(isinstance(e,SharedDFNCellEngine) for e in engines):
        raise ValueError("Batch requires separate shared-graph DFN engines")
    template=engines[0].template
    if any(e.template is not template for e in engines):
        raise ValueError("Batch rows must share one identical processed graph")
    if len({id(e) for e in engines})!=len(engines):
        raise ValueError("Each batch row must own a different engine")
    vectors=[[_number(x,label) for x in v] for v,label in zip(
        (currents,boundaries,retentions,resistances),
        ("cell_current_a","ambient_c","capacity_retention","extra_resistance_ohm"))]
    if any(len(v)!=len(engines) for v in vectors):
        raise ValueError("Incomplete batch inputs")
    dt=_number(dt,"dt")
    if not math.isfinite(dt) or dt<=0:raise ValueError("Positive finite interval required")
    for i in range(len(engines)):
        values=[float(v[i]) for v in vectors]
        if not all(math.isfinite(v) for v in values) or values[1]<=-273.15 or not .1<=values[2]<=1.05 or values[3]<0:
            raise ValueError("Invalid physical batch inputs")
    model=template.prototype.simulation.built_model
    solver=template.prototype.simulation.solver
    if not solver._options["calc_ic"] or getattr(model,"calculate_sensitivities",[]):
        raise ValueError("Prototype requires original internal IC and no sensitivities")
    saved=[e.runtime_snapshot() for e in engines]
    starts=[float(s[0].t[-1]) for s in saved]
    if any(t!=starts[0] for t in starts):raise ValueError("Batch rows need identical time windows")
    start=starts[0];end=start+dt
    shifted=start if start==0 else float(np.nextafter(start,np.inf))
    t_eval=np.array([shifted,end]);t_interp=solver.process_t_interp(None,t_eval=np.array([0.,dt]))+start
    inputs=[]
    for e,current,boundary,q,r in zip(engines,*vectors):
        d=dict(sorted({CURRENT_INPUT:float(current),AMBIENT_INPUT:float(boundary)+273.15,
              AREA_INPUT:e.base_interfaces*float(q),CONTACT_INPUT:e.base_contact_ohm+float(r)}.items()))
        inputs.append(solver._set_up_model_inputs(model,d))
    # Mirror public step's first-use setup; the zero-time prototype may have
    # called set_up without populating BaseSolver's model registry.
    _, sensitivities_changed=pybamm.BaseSolver._solve_process_calculate_sensitivities_arg(inputs[0],model,False)
    if model not in solver._model_set_up or sensitivities_changed:
        if solver._model_set_up:
            raise ValueError("Batch solver already owns a different model/sensitivity setup")
        solver.set_up(model,inputs[0])
        solver._model_set_up.update({model:{"initial conditions":model.concatenated_initial_conditions}})
    scratch_names=("y0_list","y0full","ydot0full")
    scratch={name:getattr(model,name,None) for name in scratch_names}
    try:
        with template.lock:
            model.y0_list=[s[0].last_state.all_ys[0] for s in saved]
            solver._set_consistent_initialization(model,shifted,inputs)
            if len(model.y0full)!=len(engines) or len(model.ydot0full)!=len(engines):
                raise RuntimeError("Native batch omitted distinct per-row DAE states")
            # calc_ic=True delegates initial event checks to the SAME native
            # solver path, including post-IC t0 roots in _post_process_solution.
            for y0,d in zip(model.y0full,inputs):
                solver._check_event_violation_on_initialisation(t_eval,model,y0,d)
            solutions=solver._integrate(model,t_eval,inputs,t_interp)
            if len(solutions)!=len(engines):raise RuntimeError("Native batch row count changed")
            candidates=[]
            for e,solution,d,old,boundary,current in zip(engines,solutions,inputs,saved,vectors[1],vectors[0]):
                solver.check_extrapolation(solution,model.events)
                solution,_=solver.get_termination_reason(solution,model.events)
                e._assert_solution(solution)
                if solution.termination!="final time" or abs(float(solution.t[-1])-end)>max(1e-9,abs(end)*1e-12):
                    # Preserve the actual event name: the vehicle voltage
                    # controller distinguishes upper-voltage clipping from
                    # unrelated numerical/physical failures by this message.
                    raise StepRejectedError(
                        f"DFN interval rejected at {float(solution.t[-1]):.12g} s; "
                        f"requested end {end:.12g} s; termination={solution.termination}")
                counters=dict(old[2]);ah=float(current)*dt/3600.
                counters["accepted_steps"]+=1;counters["net_discharge_ah"]+=ah
                counters["discharge_ah"]+=max(ah,0.);counters["charge_ah"]+=max(-ah,0.);counters["throughput_ah"]+=abs(ah)
                mean=e._mean_temperature_c(solution,dt)
                candidate=dict(owner=e,start=old[0],solution=solution.last_state,inputs=d,counters=counters,
                    mean_temperature_c=mean,mean_heat_to_boundary_w=e.thermal_boundary_conductance_w_k*(mean-float(boundary)))
                # The same observable validation happens before returning ANY
                # candidate. Accepted states/counters remain untouched here.
                e.preview_state(candidate)
                candidates.append(candidate)
            return candidates
    except (pybamm.SolverError,ValueError) as error:
        raise StepRejectedError("Native batch interval rejected: "+str(error)) from error
    finally:
        for e,old in zip(engines,saved):e.restore_runtime(old)
        for name,value in scratch.items():setattr(model,name,value)

