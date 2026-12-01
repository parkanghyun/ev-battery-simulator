"""Audit/export the actual M50T symbolic DFN kernels for an array/GPU experiment.

No cell is time-integrated, no solver is set up, and no production file is changed.
The exported scalar program reuses the original equations, including the exact
not-a-knot cubic graphite OCP. It is NOT a DAE solver, a qualified ROM, or a GPU
speed measurement. Unsupported operations/calls fail closed instead of silently
approximating a constitutive function. NumPy is the independent CPU reference;
a caller may supply a compatible FP64 array namespace such as jax.numpy.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import casadi
import numpy as np
from scipy.interpolate import PPoly, make_interp_spline

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SCHEMA="M50T_exact_SX_array_program_v1"
OP_NAMES={getattr(casadi,name):name for name in dir(casadi) if name.startswith("OP_")}
UNARY={"OP_NEG","OP_EXP","OP_LOG","OP_SQRT","OP_SQ","OP_TWICE","OP_INV",
       "OP_SIN","OP_COS","OP_TAN","OP_ASIN","OP_ACOS","OP_ATAN",
       "OP_SINH","OP_COSH","OP_TANH","OP_ASINH","OP_ACOSH","OP_ATANH",
       "OP_FABS","OP_SIGN","OP_FLOOR","OP_CEIL","OP_NOT","OP_ERF","OP_ERFINV",
       "OP_LOG1P","OP_EXPM1"}
BINARY={"OP_ADD","OP_SUB","OP_MUL","OP_DIV","OP_POW","OP_CONSTPOW",
        "OP_LT","OP_LE","OP_EQ","OP_NE","OP_AND","OP_OR","OP_FMIN","OP_FMAX",
        "OP_IF_ELSE_ZERO","OP_ATAN2","OP_FMOD","OP_REMAINDER","OP_HYPOT"}
SUPPORTED=UNARY|BINARY|{"OP_CONST","OP_INPUT","OP_OUTPUT"}
# Special functions absent from NumPy's core namespace are intentionally NOT
# declared portable by this minimal kernel. A future explicit adapter must be
# validated before they can be accepted.
SUPPORTED-={"OP_ERF","OP_ERFINV","OP_REMAINDER"}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


class UnsupportedGraphError(ValueError):
    pass


def _shape_metadata(sparsity):
    rows,cols=sparsity.get_triplet()
    return dict(shape=[int(sparsity.size1()),int(sparsity.size2())],
        rows=[int(v) for v in rows],cols=[int(v) for v in cols],nnz=int(sparsity.nnz()))


def audit_function(function):
    """Report original call dependencies and the scalar operation frontier."""
    embedded=[]
    for child in function.find_functions(-1):
        operations=Counter(OP_NAMES.get(child.instruction_id(j),"UNKNOWN_"+str(child.instruction_id(j)))
                           for j in range(child.n_instructions())) if child.class_name() in ("MXFunction","SXFunction") else None
        embedded.append(dict(name=child.name(),class_name=child.class_name(),
            sha256=hashlib.sha256(child.serialize().encode()).hexdigest(),
            operation_counts=dict(sorted(operations.items())) if operations is not None else None))
    result=dict(name=function.name(),class_name=function.class_name(),
        serialized_sha256=hashlib.sha256(function.serialize().encode()).hexdigest(),
        inputs=[_shape_metadata(function.sparsity_in(j)) for j in range(function.n_in())],
        outputs=[_shape_metadata(function.sparsity_out(j)) for j in range(function.n_out())],
        embedded_functions=embedded)
    try:
        scalar=function.expand()
    except RuntimeError as error:
        result.update(expandable=False,portable=False,expansion_error=str(error),operation_counts=None)
        return result
    counts=Counter(OP_NAMES.get(scalar.instruction_id(j),"UNKNOWN_"+str(scalar.instruction_id(j)))
                   for j in range(scalar.n_instructions()))
    result.update(expandable=True,instructions=int(scalar.n_instructions()),
        operation_counts=dict(sorted(counts.items())),unsupported_operations=sorted(set(counts)-SUPPORTED),
        portable=not bool(set(counts)-SUPPORTED),scalarized_sha256=hashlib.sha256(scalar.serialize().encode()).hexdigest())
    return result


def export_array_program(function):
    """Export a versioned fail-closed scalar instruction tape, not native code."""
    report=audit_function(function)
    if not report["portable"]:
        raise UnsupportedGraphError("Graph cannot be exactly exported: "+json.dumps(report,sort_keys=True))
    scalar=function.expand();instructions=[]
    for j in range(scalar.n_instructions()):
        name=OP_NAMES[scalar.instruction_id(j)]
        row=dict(op=name,inputs=[int(v) for v in scalar.instruction_input(j)],
                 outputs=[int(v) for v in scalar.instruction_output(j)])
        if name=="OP_CONST":
            value=float(scalar.instruction_constant(j))
            if not np.isfinite(value):raise UnsupportedGraphError("Nonfinite embedded graph constant")
            row["constant"]=value
        instructions.append(row)
    payload=dict(schema=SCHEMA,function_name=function.name(),casadi_version=casadi.__version__,dtype="float64",
        original_function_sha256=report["serialized_sha256"],scalarized_sha256=report["scalarized_sha256"],
        inputs=report["inputs"],outputs=report["outputs"],instructions=instructions,
        layout="dense inputs and outputs flattened in CasADi column-major order; leading batch axes allowed",
        scope="exact source expression evaluation only; no DAE integration, events, circuit or ROM acceptance")
    payload["program_sha256"]=digest(payload)
    return payload


class ArrayProgram:
    """Static scalar graph evaluator; array-valued registers permit batching.

    A JAX caller should enable x64 BEFORE tracing/jitting this function, keep
    inputs on its intended device, and synchronize outputs in any benchmark.
    No conversion of runtime arrays to NumPy occurs inside evaluation.
    """
    def __init__(self,payload):
        self.payload=json.loads(json.dumps(payload,allow_nan=False))
        checksum=self.payload.pop("program_sha256",None)
        if checksum!=digest(self.payload):raise ValueError("Array program checksum mismatch")
        self.payload["program_sha256"]=checksum
        if self.payload.get("schema")!=SCHEMA or self.payload.get("dtype")!="float64":
            raise ValueError("Unsupported array program version or precision")
        for row in self.payload["instructions"]:
            if row["op"] not in SUPPORTED:raise UnsupportedGraphError("Unsupported operation "+row["op"])

    def __call__(self,*inputs,xp=np):
        if len(inputs)!=len(self.payload["inputs"]):raise ValueError("Wrong number of graph arguments")
        if str(xp.asarray(0.,dtype=xp.float64).dtype)!="float64":
            raise ValueError("Exact graph port requires FP64 enabled in the array backend")
        arrays=[]
        for value,metadata in zip(inputs,self.payload["inputs"],strict=True):
            value=xp.asarray(value,dtype=xp.float64)
            if not value.ndim or value.shape[-1]!=metadata["shape"][0]*metadata["shape"][1]:
                raise ValueError("Graph arguments require trailing dense column-major flattened length")
            arrays.append(value)
        zero=xp.asarray(0.,dtype=xp.float64)
        for array in arrays:
            if array.shape[-1]:zero=zero+array[...,0]*0.
        registers={};outputs=[{} for _ in self.payload["outputs"]]
        unary={"OP_NEG":lambda a:-a,"OP_EXP":xp.exp,"OP_LOG":xp.log,"OP_SQRT":xp.sqrt,
            "OP_SQ":lambda a:a*a,"OP_TWICE":lambda a:2*a,"OP_INV":lambda a:1/a,
            "OP_SIN":xp.sin,"OP_COS":xp.cos,"OP_TAN":xp.tan,"OP_ASIN":xp.arcsin,
            "OP_ACOS":xp.arccos,"OP_ATAN":xp.arctan,"OP_SINH":xp.sinh,"OP_COSH":xp.cosh,
            "OP_TANH":xp.tanh,"OP_ASINH":xp.arcsinh,"OP_ACOSH":xp.arccosh,"OP_ATANH":xp.arctanh,
            "OP_FABS":xp.abs,"OP_SIGN":xp.sign,"OP_FLOOR":xp.floor,"OP_CEIL":xp.ceil,
            "OP_NOT":xp.logical_not,"OP_LOG1P":xp.log1p,"OP_EXPM1":xp.expm1}
        binary={"OP_ADD":lambda a,b:a+b,"OP_SUB":lambda a,b:a-b,"OP_MUL":lambda a,b:a*b,
            "OP_DIV":lambda a,b:a/b,"OP_POW":lambda a,b:a**b,"OP_CONSTPOW":lambda a,b:a**b,
            "OP_LT":lambda a,b:a<b,"OP_LE":lambda a,b:a<=b,"OP_EQ":lambda a,b:a==b,
            "OP_NE":lambda a,b:a!=b,"OP_AND":xp.logical_and,"OP_OR":xp.logical_or,
            "OP_FMIN":xp.fmin,"OP_FMAX":xp.fmax,"OP_IF_ELSE_ZERO":lambda a,b:xp.where(a,b,zero),
            "OP_ATAN2":xp.arctan2,"OP_FMOD":xp.fmod,"OP_REMAINDER":xp.remainder,"OP_HYPOT":xp.hypot}
        for row in self.payload["instructions"]:
            op=row["op"];indices=row["inputs"];dest=row["outputs"]
            if op=="OP_INPUT":
                metadata=self.payload["inputs"][indices[0]]
                dense_index=metadata["rows"][indices[1]]+metadata["shape"][0]*metadata["cols"][indices[1]]
                value=arrays[indices[0]][...,dense_index]+zero
            elif op=="OP_CONST":value=zero+row["constant"]
            elif op=="OP_OUTPUT":
                outputs[dest[0]][dest[1]]=registers[indices[0]];continue
            elif op in unary:value=unary[op](registers[indices[0]])
            elif op in binary:value=binary[op](registers[indices[0]],registers[indices[1]])
            else:raise UnsupportedGraphError("Unsupported operation "+op)
            if op in {"OP_LT","OP_LE","OP_EQ","OP_NE","OP_AND","OP_OR","OP_NOT"}:
                # CasADi stores comparisons as numeric0/1. Preserve subsequent
                # arithmetic (in particular1+1=2), rather than bool addition.
                value=xp.asarray(value,dtype=xp.float64)
            if len(dest)!=1:raise UnsupportedGraphError("Unexpected multiple scalar register outputs")
            registers[dest[0]]=value
        result=[]
        for sparse,metadata in zip(outputs,self.payload["outputs"],strict=True):
            dense={row+metadata["shape"][0]*col:sparse[j]
                   for j,(row,col) in enumerate(zip(metadata["rows"],metadata["cols"],strict=True))}
            result.append(xp.stack([dense.get(j,zero) for j in range(np.prod(metadata["shape"]))],axis=-1)
                          if np.prod(metadata["shape"]) else xp.zeros(zero.shape+(0,),dtype=xp.float64))
        return tuple(result)


def cubic_table(x,y,derivatives=0):
    """Exact same SciPy not-a-knot spline as installed PyBaMM's CasADi path."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float).reshape(-1)
    if x.ndim!=1 or len(x)!=len(y) or len(x)<4 or not np.all(np.diff(x)>0):
        raise ValueError("A finite strictly increasing scalar cubic table is required")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or derivatives not in (0,1,2):
        raise ValueError("Only finite tables and derivative orders0..2 are supported")
    spline=make_interp_spline(x,y,k=3)
    for _ in range(derivatives):spline=spline.derivative()
    polynomial=PPoly.from_spline(spline)
    # Repeated endpoint knots have zero intervals and must not create branches.
    chosen=[j for j in range(len(polynomial.x)-1) if polynomial.x[j+1]>polynomial.x[j]
            and polynomial.x[j]>=x[0] and polynomial.x[j+1]<=x[-1]]
    return dict(breaks=[float(polynomial.x[j]) for j in chosen]+[float(x[-1])],
        coefficients=[polynomial.c[:,j].tolist() for j in chosen],derivative_order=derivatives,
        source_x_sha256=hashlib.sha256(x.tobytes()).hexdigest(),source_y_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        interpolation="scipy.make_interp_spline(k=3, default not-a-knot); exact piecewise polynomial",
        outside_domain="zero, matching CasADi BSpline; physical stoichiometry/event checks remain caller responsibility")


def cubic_expression(child,table):
    """Scalar/vector CasADi expression with no embedded BSpline/C callback."""
    def interval(index):
        shifted=child-table["breaks"][index];value=0.
        for coefficient in table["coefficients"][index]:value=value*shifted+coefficient
        return value
    result=interval(0)
    for index in range(1,len(table["coefficients"])):
        result=casadi.if_else(child>=table["breaks"][index],interval(index),result)
    return casadi.if_else(casadi.logic_or(child<table["breaks"][0],child>table["breaks"][-1]),0.,result)


def exact_cubic_to_casadi(symbol,children):
    if symbol.dimension!=1 or np.asarray(symbol.y).ndim!=1:
        raise UnsupportedGraphError("Only scalar1D cubic interpolation is ported")
    return cubic_expression(children[0],cubic_table(symbol.x[0],symbol.y,symbol._num_derivatives))


def build_symbolic_source(mesh_name):
    """Discretize only; never create DFNCellEngine or call any solver setup/step."""
    import pybamm
    from echem.engine import AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT
    from echem.m50t_calibrated import build_calibrated_candidate
    from echem.m50t_candidate import OPTIONS,MESH
    parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
    base_area=float(parameters[AREA_INPUT]);base_contact=float(parameters[CONTACT_INPUT])
    parameters.update({CURRENT_INPUT:"[input]",AMBIENT_INPUT:"[input]",AREA_INPUT:"[input]",
        CONTACT_INPUT:"[input]","Initial temperature [K]":298.15})
    mesh=MESH if mesh_name=="reference" else dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
    options={**OPTIONS,"contact resistance":"true"}
    inputs=dict(sorted({CURRENT_INPUT:0.,AMBIENT_INPUT:298.15,AREA_INPUT:base_area,CONTACT_INPUT:base_contact}.items()))
    simulation=pybamm.Simulation(pybamm.lithium_ion.DFN(options=options),parameter_values=parameters,
        var_pts={getattr(pybamm.standard_spatial_vars,key):value for key,value in mesh.items()})
    simulation.build(initial_soc=.6,inputs=inputs)
    model=simulation.built_model
    return model,inputs,dict(parameter_identity=identity,mesh=mesh,options=options,
        nd=int(model.len_rhs),na=int(model.len_alg),physical_time_integrated_s=0.,
        solver_set_up_called=False,consistent_DAE_state_computed=False,
        scope="same discretized source equations; uninitialized algebraic potentials only for graph arithmetic checks")


def build_functions(model,input_names,*,replace_cubic=False):
    import pybamm
    nd=int(model.len_rhs);n=int(model.len_rhs_and_alg)
    t=casadi.MX.sym("t");y=casadi.MX.sym("y",n);u=casadi.MX.sym("inputs",len(input_names))
    inputs={name:u[j] for j,name in enumerate(input_names)}
    context=patch.object(pybamm.Interpolant,"_cubic_to_casadi",exact_cubic_to_casadi) if replace_cubic else nullcontext()
    with context:
        raw_f=model.concatenated_rhs.to_casadi(t,y,inputs=inputs)
        mass=model.mass_matrix.entries[:nd,:nd].toarray()
        f=casadi.mtimes(casadi.DM(np.linalg.inv(mass)),raw_f)
        g=model.concatenated_algebraic.to_casadi(t,y,inputs=inputs)
        def expression(name):return model.get_processed_variable_or_event(name).to_casadi(t,y,inputs=inputs)
        def mean(name):
            values=casadi.vec(expression(name));return casadi.sum1(values)/values.numel()
        electrolyte=expression("Electrolyte concentration [mol.m-3]")
        # Match the existing SharedDFNTemplate observer: the composite model
        # has separate primary/secondary stoichiometries, no single bulk value.
        # This unavailable slot is not an electrode SOC measurement.
        bulk_stoichiometry=(mean("Negative electrode stoichiometry")
                            if "Negative electrode stoichiometry" in model.variables else 0.)
        observer=casadi.vertcat(mean("Voltage [V]"),mean("Volume-averaged cell temperature [K]"),
            bulk_stoichiometry,casadi.mmin(electrolyte),casadi.mmax(electrolyte))
        inventory=casadi.vertcat(*[expression(name) for name in ("Total lithium [mol]",
            "Total lithium in negative electrode [mol]","Total lithium in positive electrode [mol]",
            "Total lithium in electrolyte [mol]")])
        bounds=casadi.vertcat(*[expression(name) for name in (
            "Minimum negative primary particle stoichiometry","Maximum negative primary particle stoichiometry",
            "Minimum negative secondary particle stoichiometry","Maximum negative secondary particle stoichiometry",
            "Minimum positive particle stoichiometry","Maximum positive particle stoichiometry")])
    return {"f":casadi.Function("source_f",[y,u],[f]),"g":casadi.Function("source_g",[y,u],[g]),
        "jacobian":casadi.Function("source_jacobian",[y,u],[casadi.jacobian(f,y),casadi.jacobian(g,y)]),
        "g_jacobian":casadi.Function("source_g_jacobian",[y,u],[casadi.jacobian(g,y)[:,nd:]]),
        "observer":casadi.Function("source_observer",[y,u],[observer]),
        "inventory":casadi.Function("source_inventory",[y,u],[inventory]),
        "stoichiometry":casadi.Function("source_stoichiometry",[y,u],[bounds])}


def _as_tuple(value):return tuple(value) if isinstance(value,(tuple,list)) else (value,)


def arithmetic_correspondence(original,ported,program,y,u):
    a=_as_tuple(original(y,u));b=_as_tuple(ported(y,u));c=program(y,u)
    rows=[]
    for reference,replaced,array in zip(a,b,c,strict=True):
        reference=np.asarray(reference,float).ravel(order="F");replaced=np.asarray(replaced,float).ravel(order="F")
        array=np.asarray(array,float)
        finite=bool(np.isfinite(reference).all() and np.isfinite(replaced).all() and np.isfinite(array).all())
        scale=np.maximum(1.,np.abs(reference))
        rows.append(dict(finite=finite,exact_cubic_max_abs_error=float(np.max(np.abs(reference-replaced),initial=0.)),
            exact_cubic_max_scaled_error=float(np.max(np.abs(reference-replaced)/scale,initial=0.)),
            array_max_abs_error=float(np.max(np.abs(replaced-array),initial=0.)),
            array_max_scaled_error=float(np.max(np.abs(replaced-array)/scale,initial=0.))))
    return dict(outputs=rows,pass_arithmetic_only=all(row["finite"] and row["exact_cubic_max_scaled_error"]<1e-10
        and row["array_max_scaled_error"]<1e-10 for row in rows))


def source_receipt():
    import pybamm
    import pybamm.input.parameters.lithium_ion.Chen2020_composite as composite
    paths=[Path(__file__),ROOT/"echem/m50t_candidate.py",ROOT/"echem/m50t_calibrated.py",
        ROOT/"echem/m50t_rom.py",ROOT/"calibration/m50t_initial_state.json",Path(composite.__file__),
        Path(inspect.getfile(pybamm.Interpolant))]
    csv_path=Path(composite.__file__).parent/"data/graphite_ocp_Enertech_Ai2020.csv"
    if not csv_path.exists():
        matches=list(Path(composite.__file__).parent.rglob("graphite_ocp_Enertech_Ai2020.csv"))
        if len(matches)!=1:raise RuntimeError("Could not uniquely locate the actual shipped graphite OCP CSV")
        csv_path=matches[0]
    paths.append(csv_path)
    name,(xs,ys)=composite.graphite_ocp_Enertech_Ai2020_data
    return dict(runtime={name:importlib.metadata.version(name) for name in ("pybamm","casadi","numpy","scipy")},
        sources={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        graphite_OCP=dict(name=name,table=cubic_table(xs[0],ys),source_csv=str(csv_path.resolve())),
        current_sigmoid="Original PyBaMM current-sigmoid graph retained; no sign smoothing or OCP refit")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mesh",choices=("fast","reference"),default="fast")
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();model,inputs,scope=build_symbolic_source(args.mesh)
    original=build_functions(model,tuple(inputs));replaced=build_functions(model,tuple(inputs),replace_cubic=True)
    initial=np.asarray(model.concatenated_initial_conditions.evaluate(t=0.,inputs=inputs),float).reshape(-1)
    vector=np.array(list(inputs.values()),float)
    result=dict(status="symbolic_arithmetic_audit_only",source=source_receipt(),source_model=scope,
        input_names=list(inputs),original={},exact_cubic_port={},no_GPU_measurement=True,
        no_DAE_integration=True,limitations=["Array kernel evaluation is not an event-safe DAE integrator or a pack solver.",
        "No GPU speed, complete ROM trajectory, ageing or100cycle accuracy is inferred from graph arithmetic.",
        "JAX/GPU requires explicit FP64 and a separate warmed, synchronized whole-workload comparison."])
    np.savez(args.output/"graph_arithmetic_inputs.npz",y=initial,u=vector,
        input_names=np.array(list(inputs),dtype=str),signed_current_cases_a=np.array([0.,.25,-.75,1.5]))
    checks=[]
    for name in original:
        result["original"][name]=audit_function(original[name])
        result["exact_cubic_port"][name]=audit_function(replaced[name])
        (args.output/(name+"_original.casadi")).write_text(original[name].serialize(),encoding="utf-8")
        (args.output/(name+"_exact_cubic.casadi")).write_text(replaced[name].serialize(),encoding="utf-8")
        if result["exact_cubic_port"][name]["portable"]:
            payload=export_array_program(replaced[name]);program=ArrayProgram(payload)
            (args.output/(name+"_array_program.json")).write_text(json.dumps(payload,indent=2),encoding="utf-8")
            comparisons=[]
            for current in (0.,.25,-.75,1.5):
                test_u=vector.copy();test_u[list(inputs).index("Current function [A]")]=current
                comparisons.append(dict(current_a=current,**arithmetic_correspondence(original[name],replaced[name],program,initial,test_u)))
            result["exact_cubic_port"][name]["arithmetic_checks"]=comparisons
            checks.extend(row["pass_arithmetic_only"] for row in comparisons)
    result["all_requested_kernels_exported"]=all(row["portable"] for row in result["exact_cubic_port"].values())
    result["all_graph_arithmetic_checks_pass"]=bool(checks) and all(checks) and result["all_requested_kernels_exported"]
    result["wall_seconds"]=time.perf_counter()-started
    (args.output/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({key:result[key] for key in ("status","all_requested_kernels_exported","all_graph_arithmetic_checks_pass","wall_seconds")},indent=2))


if __name__=="__main__":main()
