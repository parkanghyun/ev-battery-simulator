"""Bounded actual-M50T JAX compatibility probe; no time integration or event removal.

Run using an isolated Python environment containing the EXACT project PyBaMM
version plus JAX. The parent enforces a wall timeout on a disposable child and
keeps incremental diagnostic JSON if XLA compilation stalls or aborts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EXPECTED_PYBAMM="26.10.1.1"
FAST_MESH=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)


def _write(path,receipt):
    def numerical(value):
        import numpy as np
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,np.ndarray):return value.tolist()
        raise TypeError("Unsupported diagnostic value: "+type(value).__name__)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False,default=numerical),encoding="utf-8")
    temporary.replace(path)


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _failure(error):
    return dict(type=type(error).__name__,message=str(error)[:3000],traceback=traceback.format_exc()[-4500:])


def _structure(symbol,pybamm):
    nodes=list(symbol.pre_order());callbacks=[];interpolants=[]
    for node in nodes:
        if isinstance(node,pybamm.Interpolant):
            interpolants.append(dict(name=str(node.name)[:120],interpolator=str(getattr(node,"interpolator",None)),
                function_type=type(node.function).__name__,function_module=getattr(node.function,"__module__",type(node.function).__module__)))
        if isinstance(node,pybamm.Function):
            function=node.function;module=getattr(function,"__module__",type(function).__module__)
            if module not in ("numpy","jax.numpy"):
                item=dict(node_type=type(node).__name__,module=module,
                          function=getattr(function,"__qualname__",type(function).__qualname__))
                if item not in callbacks:callbacks.append(item)
    return dict(node_types=dict(Counter(type(node).__name__ for node in nodes)),
                callbacks=callbacks[:30],interpolants=interpolants[:30])


def _worker(args):
    import numpy as np
    import pybamm
    receipt=dict(status="running",stage="environment",scope="actual_M50T_t0_graph_compatibility_only",
        expected_pybamm=EXPECTED_PYBAMM,pybamm=pybamm.__version__,python=platform.python_version(),
        full_DFN_time_integration_attempted=False,original_events_removed=False,GPU_speed_measured=False,
        evaluations=[],first_failure=None)
    _write(args.output,receipt)
    if pybamm.__version__!=EXPECTED_PYBAMM:
        receipt.update(status="runtime_mismatch",reason="Exact frozen PyBaMM version required; no parameter hash override allowed")
        _write(args.output,receipt);return
    if not pybamm.has_jax():
        receipt.update(status="jax_unavailable",reason="JAX and jaxlib must be installed in this isolated interpreter")
        _write(args.output,receipt);return
    import jax
    jax.config.update("jax_enable_x64",True)
    import jax.numpy as jnp
    import casadi
    receipt["packages"]={name:importlib.metadata.version(name) for name in ("jax","jaxlib","pybamm","pybammsolvers","casadi","numpy","scipy")}
    devices=jax.devices()
    receipt.update(jax_backend=jax.default_backend(),jax_enable_x64=bool(jax.config.jax_enable_x64),
        devices=[dict(platform=d.platform,device_kind=d.device_kind,id=d.id) for d in devices],
        GPU_present=any(d.platform in ("gpu","cuda","rocm") for d in devices))
    watched=[ROOT/"echem/m50t_candidate.py",ROOT/"echem/m50t_calibrated.py",ROOT/"echem/engine.py",
        ROOT/"echem/shared_engine.py",ROOT/"calibration/m50t_initial_state.json",
        Path(inspect.getfile(pybamm.JaxSolver)),Path(inspect.getfile(pybamm.EvaluatorJax))]
    before={str(path):_sha(path) for path in watched}
    receipt["source_hashes_before"]=before
    receipt["stage"]="build_original_IDAKLU_M50T_anchor";_write(args.output,receipt)
    from echem.m50t_calibrated import build_calibrated_candidate
    from echem.m50t_candidate import OPTIONS
    from echem.shared_engine import SharedDFNTemplate
    parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
    template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=FAST_MESH,
        empirical_aging=True,initial_soc=.6,initial_temperature_c=25.,
        solver_settings={"options":{"num_threads":1,"compile":False}})
    cell=template.create_cell();model=cell.simulation.built_model
    original_checkpoint=cell.checkpoint()
    anchor=np.asarray(cell._accepted_solution.all_ys[-1],float)[:,-1]
    inputs=dict(cell._inputs);names=tuple(inputs)
    events_before=[dict(name=e.name,type=e.event_type.name,expression_id=int(e.expression.id)) for e in model.events]
    termination=[e for e in model.events if e.event_type==pybamm.EventType.TERMINATION]
    receipt["source_model"]=dict(options=OPTIONS,mesh=FAST_MESH,differential_order=model.len_rhs,
        algebraic_order=model.len_alg,total_order=model.len_rhs_and_alg,anchor_time_s=cell.state["time_s"],
        anchor_voltage_v=cell.state["voltage_v"],events=events_before,
        termination_event_count=len(termination),parameter_sha256=identity["parameter_sha256"],
        source_fingerprint_sha256=original_checkpoint["fingerprint_sha256"])
    receipt["stage"]="original_event_guard";_write(args.output,receipt)
    # This is the actual solver guard on a shallow diagnostic model copy with
    # the ORIGINAL events/evaluators. It creates no trajectory and removes none.
    # A shallow diagnostic copy preserves the exact already-discretized source
    # expressions and event evaluators without modifying the source model.
    import copy
    diagnostic_model=copy.copy(model)
    diagnostic_model.events=list(model.events)
    diagnostic_model.convert_to_format="jax"
    solver=pybamm.JaxSolver(method="BDF",rtol=1e-7,atol=1e-8)
    receipt["jax_solver_constructor"]=dict(success=True,method="BDF",rtol=1e-7,atol=1e-8)
    try:
        solver.create_solve(diagnostic_model,np.array([0.,1.]))
        receipt["original_event_guard"]=dict(rejected=False,unexpected=True,
            note="A created callable is not a solved trajectory; original events still present")
    except Exception as error:
        receipt["original_event_guard"]=dict(rejected=True,error=_failure(error),
            expected_termination_rejection=isinstance(error,RuntimeError) and "Terminate events not supported" in str(error))
    _write(args.output,receipt)
    expressions=[("rhs",model.concatenated_rhs),("algebraic",model.concatenated_algebraic)]
    for name in ("Voltage [V]","Volume-averaged cell temperature [K]","Total lithium [mol]"):
        expressions.append((name,model.get_processed_variable_or_event(name)))
    expressions.extend(("termination:"+event.name,event.expression) for event in termination)
    y_jax=jnp.asarray(anchor,dtype=jnp.float64)
    input_jax={key:jnp.asarray(value,dtype=jnp.float64) for key,value in inputs.items()}
    gpu_evaluations=[]
    for label,symbol in expressions:
        receipt["stage"]="EvaluatorJax:"+label
        record=dict(name=label,structure=_structure(symbol,pybamm),status="running")
        receipt["evaluations"].append(record);_write(args.output,receipt)
        try:
            started=time.perf_counter();evaluator=pybamm.EvaluatorJax(symbol)
            record["conversion_seconds"]=time.perf_counter()-started
            started=time.perf_counter();values=evaluator(t=0.,y=y_jax,inputs=input_jax)
            jax.block_until_ready(values);record["first_JIT_evaluation_seconds"]=time.perf_counter()-started
            actual=np.asarray(values,float)
            reference=symbol.evaluate(t=0.,y=anchor.reshape(-1,1),inputs=inputs)
            if hasattr(reference,"toarray"):reference=reference.toarray()
            reference=np.asarray(reference,float)
            if not np.isfinite(actual).all():raise ValueError("Nonfinite JAX expression value at real source anchor")
            record.update(shape=list(actual.shape),source_numpy_shape=list(reference.shape),
                max_abs_error=float(np.max(np.abs(actual-reference))),
                agrees_with_source_numpy=bool(actual.shape==reference.shape and np.allclose(actual,reference,rtol=1e-9,atol=1e-10)),
                evaluated_devices=[dict(platform=d.platform,device_kind=d.device_kind) for d in values.devices()])
            repeats=[]
            for _ in range(3):
                started=time.perf_counter();value=evaluator(t=0.,y=y_jax,inputs=input_jax)
                jax.block_until_ready(value);repeats.append(time.perf_counter()-started)
            record["warm_evaluation_seconds"]=repeats
            gpu_evaluations.append(any(d.platform in ("gpu","cuda","rocm") for d in values.devices()))
            if not args.skip_jacobian and label in ("rhs","algebraic"):
                receipt["stage"]="JAX_jacobian:"+label;_write(args.output,receipt)
                started=time.perf_counter();jac=evaluator.get_jacobian()(t=0.,y=y_jax,inputs=input_jax)
                jax.block_until_ready(jac);record["first_AD_jacobian_seconds"]=time.perf_counter()-started
                yy=casadi.MX.sym("compat_y",len(anchor));tt=casadi.MX.sym("compat_t")
                uu=casadi.MX.sym("compat_u",len(names))
                expression=symbol.to_casadi(tt,yy,inputs={name:uu[j] for j,name in enumerate(names)})
                original_jac=casadi.Function("compat_original_jac",[tt,yy,uu],[casadi.jacobian(expression,yy)])
                baseline=np.asarray(original_jac(0.,anchor,np.array([inputs[name] for name in names])),float)
                jac=np.asarray(jac,float)
                record["AD_jacobian_shape"]=list(jac.shape)
                record["AD_jacobian_max_abs_error"]=float(np.max(np.abs(jac-baseline)))
                record["AD_agrees_with_source_CasADi"]=bool(np.allclose(jac,baseline,rtol=1e-9,atol=1e-10))
            record["status"]="passed"
        except Exception as error:
            record.update(status="failed",failure_stage=receipt["stage"],error=_failure(error))
            if receipt["first_failure"] is None:
                receipt["first_failure"]=dict(name=label,stage=receipt["stage"],error=record["error"],
                    callback_candidates=record["structure"]["callbacks"],interpolants=record["structure"]["interpolants"])
        _write(args.output,receipt)
    # A full setup attempt can fail during JAX conversion even before reaching
    # the event guard. Keep that failure distinct from the explicit guard above.
    receipt["stage"]="JaxSolver_setup_original_events";_write(args.output,receipt)
    try:
        solver.set_up(diagnostic_model,inputs=inputs)
        receipt["jax_solver_setup"]=dict(success=True)
        try:
            solver.create_solve(diagnostic_model,np.array([0.,1.]))
            receipt["jax_solver_setup"]["create_solve_with_original_events"]="unexpectedly_created_callable_not_executed"
        except Exception as error:
            receipt["jax_solver_setup"]["create_solve_error"]=_failure(error)
    except Exception as error:receipt["jax_solver_setup"]=dict(success=False,error=_failure(error))
    events_after=[dict(name=e.name,type=e.event_type.name,expression_id=int(e.expression.id)) for e in model.events]
    receipt.update(status="completed_diagnostic",stage="complete",
        source_accepted_state_unchanged=cell.checkpoint()==original_checkpoint,
        original_events_unchanged=events_before==events_after,
        source_hashes_unchanged=before=={str(path):_sha(path) for path in watched},
        GPU_expression_evaluations_measured=bool(gpu_evaluations and all(gpu_evaluations)),
        full_DFN_JAX_drop_in_ready=False,
        limitations=["No time integration, driving profile, pack KCL or100cycle comparison was performed.",
            "CPU expression/Jacobian success is not a measured GPU acceleration result.",
            "Original termination events remain enabled; no events=[] workaround was used.",
            "A custom GPU DAE integrator would need equivalent IC, events, interpolation and transaction guards."])
    _write(args.output,receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--timeout-seconds",type=float,default=180.)
    parser.add_argument("--skip-jacobian",action="store_true")
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args();args.output=args.output.resolve()
    if not 1<=args.timeout_seconds<=180:parser.error("timeout-seconds must be1..180")
    if args.worker:
        try:_worker(args)
        except Exception as error:
            receipt=json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
            receipt.update(status="worker_failed",error=_failure(error));_write(args.output,receipt)
        return
    command=[sys.executable,str(Path(__file__).resolve()),"--worker","--output",str(args.output),
             "--timeout-seconds",str(args.timeout_seconds)]
    if args.skip_jacobian:command.append("--skip-jacobian")
    began=time.perf_counter();status="finished";returncode=None
    try:
        completed=subprocess.run(command,capture_output=True,text=True,timeout=args.timeout_seconds)
        output=completed.stdout+completed.stderr;returncode=completed.returncode
    except subprocess.TimeoutExpired as error:
        def as_text(value):
            return value.decode("utf-8",errors="replace") if isinstance(value,bytes) else (value or "")
        status="timeout";output=as_text(error.stdout)+as_text(error.stderr)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix(".log").write_text(output,encoding="utf-8")
    receipt=json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    receipt["watchdog"]=dict(status=status,returncode=returncode,wall_seconds=time.perf_counter()-began,
                            timeout_seconds=args.timeout_seconds,isolated_interpreter=sys.executable)
    if status=="timeout":receipt["status"]="timed_out_diagnostic"
    elif returncode:receipt["status"]="child_process_failed"
    _write(args.output,receipt)
    print(json.dumps(dict(status=receipt.get("status"),stage=receipt.get("stage"),output=str(args.output),
        jax_backend=receipt.get("jax_backend"),GPU_present=receipt.get("GPU_present"),
        full_DFN_JAX_drop_in_ready=receipt.get("full_DFN_JAX_drop_in_ready",False)),ensure_ascii=True))


if __name__=="__main__":main()
