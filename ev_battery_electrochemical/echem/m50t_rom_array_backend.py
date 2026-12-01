"""Opt-in FP64 JAX evaluation of the unchanged M50T nonlinear ROM kernels.

Only expression evaluation is replaced: this module owns no accepted physical or
ROM state, DAE time integration, Newton acceptance, pack circuit or ageing law.
JAX is imported only when an explicitly requested backend is constructed.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import casadi
import numpy as np
from scipy.interpolate import PPoly, make_interp_spline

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


FUNCTION_NAMES=("_f","_g","_g_jac","_observer","_inventory","_stoichiometry")


def source_functions(source):
    """Rebuild source expressions with a caller-owned exact-cubic cache.

    Source objects, their expression trees, converters and classes are untouched.
    This works when the source's existing callable has already been AOT-compiled.
    Observer time is retained explicitly even though these M50T equations are
    autonomous; no assumption about an implicit time-zero observation is made.
    """
    import pybamm
    from .shared_engine import DIAGNOSTICS
    source=getattr(source,"_source_cell",source)
    if not hasattr(source,"template") or not hasattr(source,"simulation"):
        raise TypeError("Actual shared DFN source cell or LocalDFNROM required")
    model=source.simulation.built_model
    names=tuple(source.template.input_names);nd=int(model.len_rhs);na=int(model.len_alg)
    t=casadi.MX.sym("array_source_time");y=casadi.MX.sym("array_source_y",nd+na)
    u=casadi.MX.sym("array_source_inputs",len(names));inputs={name:u[j] for j,name in enumerate(names)}
    converted={};interpolants={}
    def expression(symbol):
        # Fill only this caller's cache. Children are converted before parents,
        # including any nested interpolants. PyBaMM explicitly supports sharing
        # this cache across related expressions under the same t/y/u symbols.
        for node in reversed(list(symbol.pre_order())):
            if isinstance(node,pybamm.Interpolant) and node.interpolator=="cubic" and node not in converted:
                children=[child.to_casadi(t,y,inputs=inputs,casadi_symbols=converted) for child in node.children]
                converted[node]=exact_cubic_to_casadi(node,children)
                interpolants[int(node.id)]=dict(name=node.name,
                    table=cubic_table(node.x[0],node.y,node._num_derivatives))
        return symbol.to_casadi(t,y,inputs=inputs,casadi_symbols=converted)
    def variable(name):return expression(model.get_processed_variable_or_event(name))
    def mean(name):
        values=casadi.vec(variable(name));return casadi.sum1(values)/values.numel()
    mass=np.asarray(model.mass_matrix.entries[:nd,:nd].toarray(),float)
    f=casadi.mtimes(casadi.DM(np.linalg.inv(mass)),expression(model.concatenated_rhs))
    g=expression(model.concatenated_algebraic)
    if casadi.depends_on(f,t) or casadi.depends_on(g,t):
        raise UnsupportedGraphError("Existing LocalDFNROM requires autonomous f/g; source violates that contract")
    electrolyte=variable("Electrolyte concentration [mol.m-3]")
    has_stoichiometry="Negative electrode stoichiometry" in model.variables
    observer=[mean("Voltage [V]"),mean("Volume-averaged cell temperature [K]"),
        mean("Negative electrode stoichiometry") if has_stoichiometry else 0.,
        casadi.mmin(electrolyte),casadi.mmax(electrolyte)]
    observer.extend(mean(name) if name in model.variables else 0. for name in DIAGNOSTICS.values())
    inventory=casadi.vertcat(*[variable(name) for name in (
        "Total lithium [mol]","Total lithium in negative electrode [mol]",
        "Total lithium in positive electrode [mol]","Total lithium in electrolyte [mol]")])
    stoichiometry=casadi.vertcat(*[variable(name) for name in (
        "Minimum negative primary particle stoichiometry","Maximum negative primary particle stoichiometry",
        "Minimum negative secondary particle stoichiometry","Maximum negative secondary particle stoichiometry",
        "Minimum positive particle stoichiometry","Maximum positive particle stoichiometry")])
    outputs={"_f":f,"_g":g,"_g_jac":casadi.jacobian(g,y)[:,nd:],
        "_observer":casadi.vertcat(*observer),"_inventory":inventory,"_stoichiometry":stoichiometry}
    functions={name:casadi.Function("exact_array"+name,[t,y,u],[value]) for name,value in outputs.items()}
    identity=dict(source_shared_graph_sha256=source.template.graph_signature,
        source_model_expression_ids=dict(rhs=int(model.concatenated_rhs.id),algebraic=int(model.concatenated_algebraic.id)),
        original_input_names=list(names),differential_order=nd,algebraic_order=na,
        source_parameter_sha256=source.identity.get("parameter_sha256"),
        exact_cubic_interpolants=list(interpolants.values()),
        aggregate_negative_stoichiometry_available=has_stoichiometry,
        unavailable_aggregate_stoichiometry_slot="zero_matches_existing_SharedDFNTemplate_semantics",
        source_state_not_advanced=True,global_converter_not_modified=True)
    return functions,names,nd,na,identity


def _select_cuda_device(jax):
    try:
        devices = jax.local_devices(backend="cuda")
    except (RuntimeError, ValueError) as error:
        raise RuntimeError(f"Requested NVIDIA CUDA backend is unavailable: {error}") from error
    for device in devices:
        platform = str(device.platform).lower()
        version = str(getattr(device.client, "platform_version", "")).lower()
        if platform == "cuda" or (platform == "gpu" and "cuda" in version):
            return device
    raise RuntimeError("Requested GPU mode requires a local NVIDIA CUDA device")


def _cuda_jit(jax, function, device):
    sharding = jax.sharding.SingleDeviceSharding(device)
    return jax.jit(function, in_shardings=sharding, out_shardings=sharding)


def _verify_cuda_result(array, device):
    if array.devices() != {device} or str(array.dtype) != "float64":
        raise RuntimeError("Requested CUDA evaluation did not stay on the selected device in FP64")


def require_jax_gpu():
    """Select a local NVIDIA device and verify a tiny FP64 solve before setup."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as error:
        raise RuntimeError("Requested GPU mode requires JAX with a CUDA plugin") from error
    jax.config.update("jax_enable_x64", True)
    device = _select_cuda_device(jax)
    try:
        argument = jax.device_put(np.array([[2., 0., 4.], [0., 4., 8.]], dtype=np.float64), device)
        def solve(values):
            return jnp.linalg.solve(values[:, :2], values[:, 2])
        result = _cuda_jit(jax, solve, device)(argument)
        _verify_cuda_result(result, device)
        jax.block_until_ready(result)
        if not np.array_equal(np.asarray(result), [2., 2.]):
            raise RuntimeError("FP64 preflight solve produced an unexpected result")
    except Exception as error:
        raise RuntimeError(f"NVIDIA CUDA FP64 preflight failed on {device}: {error}") from error
    return device


def _cuda_package_versions():
    versions = {}
    for cuda_major in (12, 13):
        for component in ("plugin", "pjrt"):
            package = f"jax-cuda{cuda_major}-{component}"
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                continue
    return versions


class M50TROMArrayBackend:
    """Fixed-shape kernel provider for BatchedLocalDFNROM._mapped.

    Each subset is padded with its first real row. This does not introduce a
    physical state: padded outputs are discarded and callers retain all Newton,
    voltage, concentration, inventory, time-domain and transaction acceptance.
    """
    @classmethod
    def from_cell(cls,cell,*,capacity_rows,device="cpu"):
        start=time.perf_counter()
        functions,names,nd,na,source_identity=source_functions(cell)
        source_function_sha256=({name:hashlib.sha256(getattr(cell,name).serialize().encode()).hexdigest()
            for name in FUNCTION_NAMES} if all(hasattr(cell,name) for name in FUNCTION_NAMES) else None)
        return cls(functions,capacity_rows=capacity_rows,input_names=names,nd=nd,na=na,device=device,
            source_identity=source_identity,source_function_sha256=source_function_sha256,
            symbolic_build_seconds=time.perf_counter()-start)

    def __init__(self,functions,*,capacity_rows,input_names,nd,na,device="cpu",
                 source_identity=None,source_function_sha256=None,symbolic_build_seconds=0.):
        if type(capacity_rows) is not int or capacity_rows<1:
            raise ValueError("Positive integer fixed batch capacity required")
        if device not in ("cpu", "gpu"):
            raise ValueError("Array backend device must be 'cpu' or 'gpu'")
        self._gpu_mode = device == "gpu"
        if set(functions)!=set(FUNCTION_NAMES):raise ValueError("All six original-source kernels are required")
        self.capacity_rows=capacity_rows;self.input_names=tuple(input_names);self.nd=int(nd);self.na=int(na)
        self.source_function_sha256=copy.deepcopy(source_function_sha256)
        if self.nd<1 or self.na<1 or not self.input_names:raise ValueError("Invalid source graph dimensions")
        self._programs={};self._compiled={};self._statistics={};self._functions=dict(functions)
        self._consistent_compiled=None;self._consistent_statistics={}
        build=time.perf_counter()
        for name,function in functions.items():
            expected=[(1,1),(self.nd+self.na,1),(len(self.input_names),1)]
            if function.n_in()!=3 or function.n_out()!=1 or any(function.size_in(j)!=shape for j,shape in enumerate(expected)):
                raise ValueError("Kernel signature must be(time1,full-y,input-vector)->one output: "+name)
            self._programs[name]=ArrayProgram(export_array_program(function))
            output_shape=self._programs[name].payload["outputs"][0]["shape"]
            if name=="_g_jac" and output_shape!=[self.na,self.na]:raise ValueError("Algebraic Jacobian shape mismatch")
        export_seconds=time.perf_counter()-build
        # Do not import JAX at module load: ordinary DFN users need no new dependency.
        jax_start=time.perf_counter()
        cuda_device = require_jax_gpu() if self._gpu_mode else None
        try:
            import jax
            jax.config.update("jax_enable_x64",True)
            import jax.numpy as jnp
        except ImportError as error:
            raise ImportError("The explicitly selected array backend requires JAX in this isolated interpreter") from error
        if not self._gpu_mode and (not jax.config.jax_enable_x64 or str(jnp.asarray(0.,dtype=jnp.float64).dtype)!="float64"):
            raise RuntimeError("The array backend requires JAX FP64")
        self._jax=jax;self._jnp=jnp;self._device=cuda_device if self._gpu_mode else jax.devices("cpu")[0]
        jax_import_seconds=time.perf_counter()-jax_start
        stable_source=copy.deepcopy(source_identity or {})
        expression_ids=stable_source.pop("source_model_expression_ids",None)
        backend_name = "JAX_CUDA_FP64_exact_source_kernels_v1" if self._gpu_mode else "JAX_CPU_FP64_exact_source_kernels_v1"
        self.identity=dict(backend=backend_name,device=str(self._device),
            row_capacity=capacity_rows,dtype="float64",source=stable_source,
            original_local_function_sha256=copy.deepcopy(self.source_function_sha256),
            original_input_names=list(self.input_names),nd=self.nd,na=self.na,
            exported_program_sha256={name:program.payload["program_sha256"] for name,program in self._programs.items()},
            function_sha256={name:hashlib.sha256(function.serialize().encode()).hexdigest() for name,function in functions.items()},
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            runtime={name:importlib.metadata.version(name) for name in ("jax","jaxlib","casadi","numpy","scipy")},
            padding_policy="repeat_first_actual_row; discard_padding; one_fixed_compiled_shape_per_kernel",
            acceptance_policy="execution_only; caller_owns_all_ROM_and_circuit_acceptance",
            fused_consistency_policy=dict(max_newton_evaluations=50,max_line_search_trials=16,
                algebraic_residual_atol=1e-10,line_acceptance="finite_strict_norm_decrease",
                inactive_linear_system="identity_Jacobian_and_zero_rhs",post_limit_extra_acceptance=False))
        if self._gpu_mode:
            self.identity.update(cuda_device_kind=str(self._device.device_kind),
                cuda_client_platform_version=str(self._device.client.platform_version),
                cuda_package_versions=_cuda_package_versions(),
                cuda_transfer_policy="one_packed_upload_and_one_download_per_kernel_call")
        self.build_statistics=dict(source_model_expression_ids=expression_ids,symbolic_build_seconds=float(symbolic_build_seconds),
            export_seconds=export_seconds,jax_import_and_device_seconds=jax_import_seconds)

    def _arguments(self,y,u,times):
        y=np.asarray(y,float);u=np.asarray(u,float)
        if y.ndim!=2 or u.ndim!=2 or y.shape!=(len(u),self.nd+self.na) or u.shape[1]!=len(self.input_names):
            raise ValueError("Source batch y/input shapes differ")
        count=len(y)
        if not 1<=count<=self.capacity_rows:raise ValueError("Nonempty batch must fit the fixed row capacity")
        if times is None:times=np.zeros(count)
        times=np.asarray(times,float)
        if times.shape!=(count,) or not all(np.isfinite(value).all() for value in (y,u,times)):
            raise ValueError("Finite source states, inputs and one time per evaluated row required")
        if self._gpu_mode:
            state_end = 1 + self.nd + self.na
            packed = np.empty((self.capacity_rows, state_end + len(self.input_names)), dtype=np.float64)
            packed[:count, 0] = times
            packed[:count, 1:state_end] = y
            packed[:count, state_end:] = u
            packed[count:] = packed[0]
            return count, (self._jax.device_put(packed, self._device),)
        def padded(value):
            value=np.asarray(value,float)
            if count<self.capacity_rows:value=np.concatenate((value,np.repeat(value[:1],self.capacity_rows-count,axis=0)),axis=0)
            return self._jax.device_put(value,self._device)
        return count,(padded(times[:,None]),padded(y),padded(u))

    def mapped(self,name,y,u,times=None):
        if name not in self._programs:raise ValueError("Unknown original source kernel: "+str(name))
        count,arguments=self._arguments(y,u,times)
        if name not in self._compiled:
            program=self._programs[name]
            started=time.perf_counter()
            if self._gpu_mode:
                state_end = 1 + self.nd + self.na
                def evaluate_packed(packed):
                    return program(packed[:, :1], packed[:, 1:state_end], packed[:, state_end:], xp=self._jnp)[0]
                function = _cuda_jit(self._jax, evaluate_packed, self._device)
            else:
                def evaluate(t, full_y, inputs):
                    return program(t, full_y, inputs, xp=self._jnp)[0]
                function = self._jax.jit(evaluate)
            self._compiled[name]=function.lower(*arguments).compile()
            self._statistics[name]=dict(compile_seconds=time.perf_counter()-started,evaluations=0,
                synchronized_evaluation_seconds=0.,compiled_shape_rows=self.capacity_rows)
        started=time.perf_counter()
        device_result=self._compiled[name](*arguments)
        if self._gpu_mode:
            _verify_cuda_result(device_result, self._device)
        self._jax.block_until_ready(device_result)
        result=np.asarray(device_result,float)[:count].copy()
        stats=self._statistics[name];stats["evaluations"]+=1
        stats["synchronized_evaluation_seconds"]+=time.perf_counter()-started
        if name=="_g_jac":return result.reshape(count,self.na,self.na).transpose(0,2,1)
        return result

    def warmup(self,y,u,times=None):
        """Compile/evaluate six fixed shapes; owns no accepted cell state."""
        started=time.perf_counter()
        for name in FUNCTION_NAMES:self.mapped(name,y,u,times)
        return dict(wall_seconds=time.perf_counter()-started,**self.receipt())

    def _compile_consistent(self,argument):
        """One fixed-shape graph keeps every masked Newton trial on its device."""
        jax=self._jax;jnp=self._jnp;capacity=self.capacity_rows;nd=self.nd;na=self.na
        nu=len(self.input_names);g_program=self._programs["_g"];jac_program=self._programs["_g_jac"]
        def kernel(packed):
            x=packed[:,:nd];u=packed[:,nd:nd+nu];guess=packed[:,nd+nu:nd+nu+na]
            present=packed[:,-1]>0.;times=jnp.zeros((capacity,1),dtype=jnp.float64)
            eye=jnp.eye(na,dtype=jnp.float64)[None,:,:]
            def residual(z):
                return g_program(times,jnp.concatenate((x,z),axis=1),u,xp=jnp)[0]
            def jacobian(z):
                flat=jac_program(times,jnp.concatenate((x,z),axis=1),u,xp=jnp)[0]
                return flat.reshape((capacity,na,na)).transpose((0,2,1))
            # Status per row:0=okay,1=nonfinite residual/state,2=nonfinite or
            # singular Newton system,3=line search stalled,4=50-evaluation cap.
            start=(guess,present,jnp.zeros(capacity,dtype=jnp.int32),
                jnp.zeros(capacity,dtype=jnp.int32),jnp.array(0,dtype=jnp.int32),
                jnp.zeros(capacity,dtype=jnp.int32))
            def outer_condition(state):
                _,remaining,_,_,iteration,status=state
                return (iteration<50)&jnp.any(remaining)&(~jnp.any(status!=0))
            def outer_body(state):
                z,remaining,iterations,line_trials,iteration,status=state
                values=residual(z);norm=jnp.max(jnp.abs(values),axis=1)
                invalid=remaining&(~jnp.all(jnp.isfinite(values),axis=1)|~jnp.all(jnp.isfinite(z),axis=1))
                status=jnp.where(invalid,1,status)
                active=remaining&(norm>1e-10)&~invalid
                iterations=iterations+active.astype(jnp.int32)
                def update(args):
                    z,active,iterations,line_trials,status=args
                    raw=jacobian(z)
                    system=jnp.where(active[:,None,None],raw,eye)
                    rhs=jnp.where(active[:,None],-values,0.)
                    change=jnp.linalg.solve(system,rhs[:,:,None])[:,:,0]
                    invalid_solve=active&(~jnp.all(jnp.isfinite(raw),axis=(1,2))|
                        ~jnp.all(jnp.isfinite(change),axis=1))
                    status=jnp.where(invalid_solve,2,status)
                    def line_search(args):
                        z,line_trials,status=args
                        initial=(z,active,jnp.array(0,dtype=jnp.int32),line_trials)
                        def line_condition(line):return (line[2]<16)&jnp.any(line[1])
                        def line_body(line):
                            at,pending,attempt,trials=line
                            candidate=at+change*(.5**attempt)
                            candidate=jnp.where(pending[:,None],candidate,at)
                            after=residual(candidate)
                            accepted=pending&jnp.all(jnp.isfinite(after),axis=1)&(
                                jnp.max(jnp.abs(after),axis=1)<norm)
                            return (jnp.where(accepted[:,None],candidate,at),pending&~accepted,
                                attempt+1,trials+pending.astype(jnp.int32))
                        final,pending,_,line_trials=jax.lax.while_loop(line_condition,line_body,initial)
                        return final,line_trials,jnp.where(pending,3,status)
                    z,line_trials,status=jax.lax.cond(jnp.any(invalid_solve),
                        lambda args:args,line_search,(z,line_trials,status))
                    return z,active,iterations,line_trials,status
                z,active,iterations,line_trials,status=jax.lax.cond(
                    jnp.any(active)&~jnp.any(invalid),update,lambda args:args,
                    (z,active,iterations,line_trials,status))
                return z,active,iterations,line_trials,iteration+1,status
            z,remaining,iterations,line_trials,evaluations,status=jax.lax.while_loop(
                outer_condition,outer_body,start)
            status=jnp.where((evaluations>=50)&remaining&(status==0),4,status)
            if self._gpu_mode:
                # These bounded integer diagnostics are represented exactly in
                # FP64, so all Newton outputs can share one host transfer.
                return jnp.column_stack((z, iterations, line_trials,
                    jnp.broadcast_to(evaluations, (capacity,)), status))
            return z,iterations,line_trials,evaluations,status
        began=time.perf_counter()
        function = _cuda_jit(jax, kernel, self._device) if self._gpu_mode else jax.jit(kernel)
        self._consistent_compiled=function.lower(argument).compile()
        self._consistent_statistics=dict(compile_seconds=time.perf_counter()-began,evaluations=0,
            synchronized_evaluation_seconds=0.,compiled_shape_rows=self.capacity_rows,
            host_argument_transfers_per_call=1,algorithm="source50_Newton16_backtracks_masked_on_device")

    def consistent(self,x,u,guess):
        """Return solved potentials/statistics with the original batch algorithm.

        Only scratch numerical arrays enter this kernel. A rejected/singular row
        rejects the whole operation; no supplied array or accepted state changes.
        One packed host argument includes the real-row mask, so shrinking active
        subsets never add JIT shapes or thousands of per-trial host transfers.
        """
        from .m50t_rom import ROMDomainError
        x=np.asarray(x,float);u=np.asarray(u,float);guess=np.asarray(guess,float)
        if u.ndim!=2:raise ValueError("Algebraic inputs must be a row matrix")
        count=len(u)
        if (x.shape!=(count,self.nd) or guess.shape!=(count,self.na)
                or u.shape[1]!=len(self.input_names) or not 1<=count<=self.capacity_rows):
            raise ValueError("Algebraic batch shapes differ or exceed fixed capacity")
        if not all(np.isfinite(value).all() for value in (x,u,guess)):
            raise ROMDomainError("BatchedROM originalDFN consistency rejected: Nonfinite source state/input")
        packed=np.concatenate((x,u,guess,np.ones((count,1))),axis=1)
        if count<self.capacity_rows:
            padding=np.repeat(packed[:1],self.capacity_rows-count,axis=0);padding[:,-1]=0.
            packed=np.concatenate((packed,padding),axis=0)
        argument=self._jax.device_put(packed,self._device)
        if self._consistent_compiled is None:self._compile_consistent(argument)
        began=time.perf_counter()
        try:
            device_outputs=self._consistent_compiled(argument)
            self._jax.block_until_ready(device_outputs)
            if self._gpu_mode:
                _verify_cuda_result(device_outputs, self._device)
                packed_result = np.asarray(device_outputs)
                solved = packed_result[:, :self.na]
                iterations, trials, evaluation_counts, status = packed_result[:, self.na:].astype(np.int32).T
                evaluations = evaluation_counts[0]
            else:
                solved,iterations,trials,evaluations,status=[np.asarray(value) for value in device_outputs]
        except Exception as error:
            raise ROMDomainError("BatchedROM originalDFN fused consistency rejected: "+str(error)) from error
        elapsed=time.perf_counter()-began
        self._consistent_statistics["evaluations"]+=1
        self._consistent_statistics["synchronized_evaluation_seconds"]+=elapsed
        if np.any(status[:count]!=0):
            failed=np.flatnonzero(status[:count]!=0)
            reasons={1:"nonfinite residual/state",2:"singular or nonfinite Newton system",
                3:"line search stalled",4:"50 Newton residual evaluations exhausted"}
            details=[(int(row),reasons.get(int(status[row]),"unknown failure")) for row in failed]
            raise ROMDomainError("BatchedROM originalDFN consistency rejected in rows "+str(details))
        statistics=dict(algebraic_rows=count,newton_iterations=iterations[:count].tolist(),
            line_search_trials=trials[:count].tolist(),residual_evaluations=int(evaluations),
            fused_JAX_consistency=True,synchronized_seconds=elapsed,
            compiled_shape_rows=self.capacity_rows,host_argument_transfers=1)
        return solved[:count].copy(),statistics

    def receipt(self):
        return dict(identity=copy.deepcopy(self.identity),kernels=copy.deepcopy(self._statistics),
            build_statistics=copy.deepcopy(self.build_statistics),
            fused_consistency=copy.deepcopy(self._consistent_statistics),
            total_compile_seconds=sum(row["compile_seconds"] for row in self._statistics.values())+
                self._consistent_statistics.get("compile_seconds",0.),
            compiled_kernel_count=len(self._compiled),fused_consistency_compiled=self._consistent_compiled is not None,
            physical_or_ROM_state_owned=False)


