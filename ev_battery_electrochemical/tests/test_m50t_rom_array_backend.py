"""Exact graph conversion and fixed-shape backend contracts; no DFN driving."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import casadi as ca
import numpy as np
import pybamm
from scipy.sparse import eye

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from echem.m50t_rom_array_backend import (ArrayProgram,M50TROMArrayBackend,source_functions,
    export_array_program,UnsupportedGraphError,_select_cuda_device)
from echem.m50t_rom import ROMDomainError
from echem.m50t_rom_batch import BatchedLocalDFNROM


def fixture_source():
    """Small PyBaMM expression fixture, explicitly not a battery substitute."""
    y=[pybamm.StateVector(slice(j,j+1)) for j in range(4)];x=np.linspace(0.,1.,8)
    curve=pybamm.Interpolant(x,np.sin(x),y[0],name="fixture_cubic",interpolator="cubic")
    rhs=pybamm.NumpyConcatenation(curve+2*y[0],-y[1])
    alg=pybamm.NumpyConcatenation(y[2]-y[0],y[3]-y[1])
    variables={"Voltage [V]":3.+curve+.001*pybamm.t,
        "Volume-averaged cell temperature [K]":298.+y[1],
        "Electrolyte concentration [mol.m-3]":pybamm.NumpyConcatenation(y[0]+1,y[1]+2),
        "Total lithium [mol]":y[0]+y[1],"Total lithium in negative electrode [mol]":y[0],
        "Total lithium in positive electrode [mol]":y[1],"Total lithium in electrolyte [mol]":pybamm.Scalar(0.)}
    for name in ("Minimum negative primary particle stoichiometry","Maximum negative primary particle stoichiometry",
        "Minimum negative secondary particle stoichiometry","Maximum negative secondary particle stoichiometry",
        "Minimum positive particle stoichiometry","Maximum positive particle stoichiometry"):
        variables[name]=y[0]
    model=SimpleNamespace(len_rhs=2,len_alg=2,mass_matrix=SimpleNamespace(entries=eye(4,format="csr")),
        concatenated_rhs=rhs,concatenated_algebraic=alg,variables=variables,
        get_processed_variable_or_event=lambda name:variables[name])
    return SimpleNamespace(simulation=SimpleNamespace(built_model=model),
        template=SimpleNamespace(input_names=("fixture_input",),graph_signature="fixture_graph_sha"),
        identity={"parameter_sha256":"fixture_parameter_sha"})


def nonlinear_functions(kind="cubic"):
    functions=source_functions(fixture_source())[0]
    t=ca.MX.sym("t");y=ca.MX.sym("y",4);u=ca.MX.sym("u")
    if kind=="cubic":g=ca.vertcat(y[2]**3-y[0],y[3]**3-y[1])
    elif kind=="nonfinite":g=ca.vertcat(ca.sqrt(y[2])-y[0],y[3]-y[1])
    elif kind=="slow":g=ca.vertcat(y[2]**.1,y[3])
    else:raise ValueError(kind)
    functions["_g"]=ca.Function("fixture_g_"+kind,[t,y,u],[g])
    functions["_g_jac"]=ca.Function("fixture_gz_"+kind,[t,y,u],[ca.jacobian(g,y)[:,2:]])
    return functions


def original_numpy_consistency(functions,x,u,guess):
    """Call the untouched original batch algorithm with its CasADi kernels."""
    instance=object.__new__(BatchedLocalDFNROM)
    instance._nd=2;instance._na=2
    def mapped(name,y,u,rows=None):
        value=np.asarray(functions[name].map(len(y),"serial")(np.zeros((1,len(y))),y.T,u.T),float)
        return value.reshape(2,len(y),2).transpose(1,0,2) if name=="_g_jac" else value.T
    instance._mapped=mapped
    result=instance._consistent(x,u,guess)
    return result,instance.last_kernel_statistics


class SourceConversionTests(unittest.TestCase):
    def test_core_import_does_not_import_jax(self):
        # The source is also checked so a JAX-enabled test session remains valid.
        import ast
        tree=ast.parse((ROOT/"echem/m50t_rom_array_backend.py").read_text(encoding="utf-8"))
        imports=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any((getattr(node,"module","") or "").startswith("jax") or
            any(alias.name.startswith("jax") for alias in getattr(node,"names",[])) for node in imports))

    def test_local_exact_cubic_cache_preserves_original_converter_and_expressions(self):
        source=fixture_source();model=source.simulation.built_model
        converter=pybamm.Interpolant._cubic_to_casadi
        ids=(model.concatenated_rhs.id,model.concatenated_algebraic.id)
        functions,names,nd,na,receipt=source_functions(source)
        self.assertIs(pybamm.Interpolant._cubic_to_casadi,converter)
        self.assertEqual(ids,(model.concatenated_rhs.id,model.concatenated_algebraic.id))
        self.assertEqual((nd,na,names),(2,2,("fixture_input",)))
        self.assertFalse(receipt["aggregate_negative_stoichiometry_available"])
        self.assertTrue(receipt["global_converter_not_modified"])
        yy=ca.MX.sym("y",4);uu=ca.MX.sym("u");tt=ca.MX.sym("t")
        original=ca.Function("original_fixture",[tt,yy,uu],
            [model.concatenated_rhs.to_casadi(tt,yy,inputs={"fixture_input":uu})])
        for point in (.1,.3,.7):
            state=np.array([point,.2,.3,.4]);u=np.array([1.])
            np.testing.assert_allclose(functions["_f"](2.,state,u),original(2.,state,u),rtol=1e-13,atol=1e-13)
            for function in functions.values():
                self.assertTrue(export_array_program(function)["program_sha256"])

    def test_observer_time_and_unavailable_stoichiometry_slot_are_preserved(self):
        functions,*_=source_functions(fixture_source());state=np.array([.3,.2,.3,.4]);u=np.array([1.])
        first=np.asarray(functions["_observer"](0.,state,u),float).ravel()
        later=np.asarray(functions["_observer"](7.,state,u),float).ravel()
        self.assertAlmostEqual(later[0]-first[0],.007,places=12)
        self.assertEqual(first[2],0.)
        self.assertEqual(len(first),10)

    def test_source_cell_and_rom_descriptor_use_identical_exact_graph(self):
        source=fixture_source();a=source_functions(source)[0]
        b=source_functions(SimpleNamespace(_source_cell=source))[0]
        self.assertEqual({key:value.serialize() for key,value in a.items()},
                         {key:value.serialize() for key,value in b.items()})

    def test_unported_source_input_rejected_without_constructing_jax(self):
        with self.assertRaises(TypeError):source_functions(object())
        functions,*_=source_functions(fixture_source())
        with self.assertRaises(ValueError):M50TROMArrayBackend(functions,capacity_rows=0,input_names=("u",),nd=2,na=2)
        with self.assertRaisesRegex(ValueError,"'cpu' or 'gpu'"):
            M50TROMArrayBackend(functions,capacity_rows=2,input_names=("u",),nd=2,na=2,device="tpu")

    def test_gpu_selection_rejects_cpu_and_rocm_devices(self):
        cpu = SimpleNamespace(platform="cpu", client=SimpleNamespace(platform_version="cpu"))
        rocm = SimpleNamespace(platform="gpu", client=SimpleNamespace(platform_version="rocm 7"))
        cuda = SimpleNamespace(platform="gpu", client=SimpleNamespace(platform_version="cuda 12.8"))
        requests = []
        def devices(backend):
            requests.append(backend)
            return [cpu, rocm]
        with self.assertRaisesRegex(RuntimeError,"requires a local NVIDIA CUDA device"):
            _select_cuda_device(SimpleNamespace(local_devices=devices))
        self.assertEqual(requests, ["cuda"])
        self.assertIs(_select_cuda_device(SimpleNamespace(local_devices=lambda backend: [cpu, rocm, cuda])), cuda)

    def test_gpu_arguments_pack_three_source_inputs_in_one_fixed_shape_transfer(self):
        backend = M50TROMArrayBackend.__new__(M50TROMArrayBackend)
        backend._gpu_mode = True
        backend.nd, backend.na, backend.capacity_rows = 2, 1, 4
        backend.input_names = ("u",)
        backend._device = object()
        calls = []
        def device_put(values, device):
            calls.append(device)
            return values
        backend._jax = SimpleNamespace(device_put=device_put)
        count, (argument,) = backend._arguments([[1., 2., 3.], [4., 5., 6.]], [[7.], [8.]], [9., 10.])
        self.assertEqual(count, 2)
        self.assertEqual(calls, [backend._device])
        np.testing.assert_array_equal(argument, [[9., 1., 2., 3., 7.], [10., 4., 5., 6., 8.],
            [9., 1., 2., 3., 7.], [9., 1., 2., 3., 7.]])


@unittest.skipUnless(importlib.util.find_spec("jax") is not None,"JAX is opt-in and absent from the ordinary environment")
class JAXCPUBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=fixture_source()
        cls.functions,_,_,_,_=source_functions(cls.source)
        cls.backend=M50TROMArrayBackend.from_cell(cls.source,capacity_rows=8)
        cls.y=np.array([[.1+.03*j,.2,.3,.4] for j in range(8)])
        cls.u=np.ones((8,1));cls.times=np.arange(8,dtype=float)

    def test_all_six_cpu_kernels_match_casadi_and_preserve_time(self):
        receipt=self.backend.warmup(self.y,self.u,self.times)
        self.assertEqual(receipt["compiled_kernel_count"],6)
        self.assertFalse(receipt["physical_or_ROM_state_owned"])
        for name,function in self.functions.items():
            actual=self.backend.mapped(name,self.y,self.u,self.times)
            expected=np.stack([np.asarray(function(t,y,u),float) for t,y,u in zip(self.times,self.y,self.u)])
            if name!="_g_jac":expected=expected[:,:,0]
            np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)

    def test_varying_newton_subset_sizes_reuses_exactly_one_compiled_shape(self):
        compiled_ids={}
        for count in (8,3,1,7,2,8):
            for name in self.functions:
                actual=self.backend.mapped(name,self.y[:count],self.u[:count],self.times[:count])
                self.assertEqual(len(actual),count)
                prior=compiled_ids.setdefault(name,id(self.backend._compiled[name]))
                self.assertEqual(id(self.backend._compiled[name]),prior)
        self.assertEqual(self.backend.receipt()["compiled_kernel_count"],6)
        self.assertTrue(all(row["compiled_shape_rows"]==8 for row in self.backend.receipt()["kernels"].values()))

    def test_rejected_input_changes_no_kernel_or_source_state(self):
        self.backend.mapped("_g",self.y,self.u)
        before=copy.deepcopy(self.backend.receipt())
        with self.assertRaises(ValueError):self.backend.mapped("_g",self.y,self.u,np.zeros(3))
        with self.assertRaises(ValueError):self.backend.mapped("_g",np.repeat(self.y[:1],9,axis=0),np.ones((9,1)))
        bad=self.y.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):self.backend.mapped("_g",bad,self.u)
        self.assertEqual(self.backend.receipt(),before)

    def test_exact_identity_excludes_nondeterministic_build_and_compile_timings(self):
        another=M50TROMArrayBackend.from_cell(self.source,capacity_rows=8)
        self.assertEqual(another.identity,self.backend.identity)
        self.assertIn("export_seconds",another.receipt()["build_statistics"])
        self.assertNotIn("export_seconds",another.identity)

    def test_packed_io_path_matches_unpacked_kernels_on_cpu(self):
        # Exercise the additional argument/result layout and explicit sharding
        # in a CPU-only test. CUDA selection has separate fail-closed coverage.
        packed = M50TROMArrayBackend.from_cell(self.source, capacity_rows=8)
        packed._gpu_mode = True
        for name in self.functions:
            actual = packed.mapped(name, self.y[:3], self.u[:3], self.times[:3])
            reference = self.backend.mapped(name, self.y[:3], self.u[:3], self.times[:3])
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)
        x, guess, u = self.y[:3, :2], self.y[:3, 2:], self.u[:3]
        actual, actual_stats = packed.consistent(x, u, guess)
        reference, reference_stats = self.backend.consistent(x, u, guess)
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)
        for name in ("newton_iterations", "line_search_trials", "residual_evaluations"):
            self.assertEqual(actual_stats[name], reference_stats[name])


@unittest.skipUnless(importlib.util.find_spec("jax") is not None,"JAX is opt-in and absent from the ordinary environment")
class JAXFusedNewtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions=nonlinear_functions()
        cls.backend=M50TROMArrayBackend(cls.functions,capacity_rows=8,input_names=("fixture_input",),nd=2,na=2)

    def test_original_masked_numpy_algorithm_and_row_trial_counts_match(self):
        x=np.array([[0.,0.],[.5,.3],[.2,.4],[.7,.1],[.1,.8]])
        guess=np.array([[0.,0.],[.1,.2],[1.8,1.5],[.2,2.],[.7,.9]])
        u=np.ones((len(x),1));before=[value.copy() for value in (x,u,guess)]
        expected,reference_stats=original_numpy_consistency(self.functions,x,u,guess)
        actual,stats=self.backend.consistent(x,u,guess)
        np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-11)
        self.assertEqual(stats["newton_iterations"],reference_stats["newton_iterations"])
        self.assertEqual(stats["line_search_trials"],reference_stats["line_search_trials"])
        self.assertEqual(stats["newton_iterations"][0],0)
        self.assertGreater(max(stats["line_search_trials"]),max(stats["newton_iterations"]))
        for value,copy_ in zip((x,u,guess),before):np.testing.assert_array_equal(value,copy_)

    def test_subset_sizes_use_one_fused_compilation_and_one_host_transfer(self):
        compiled=None
        for count in (8,1,3,6,2):
            x=np.full((count,2),.25);u=np.ones((count,1));guess=np.ones((count,2))
            _,stats=self.backend.consistent(x,u,guess)
            if compiled is None:compiled=id(self.backend._consistent_compiled)
            self.assertEqual(id(self.backend._consistent_compiled),compiled)
            self.assertEqual(stats["host_argument_transfers"],1)
            self.assertEqual(stats["compiled_shape_rows"],8)

    def test_one_active_singular_row_rejects_all_rows_without_mutation(self):
        x=np.array([[.2,.3],[.4,.5]]);u=np.ones((2,1));guess=np.array([[0.,0.],[1.,1.]])
        before=[value.copy() for value in (x,u,guess)]
        with self.assertRaises(ROMDomainError):original_numpy_consistency(self.functions,x,u,guess)
        with self.assertRaisesRegex(ROMDomainError,"singular or nonfinite"):
            self.backend.consistent(x,u,guess)
        for value,copy_ in zip((x,u,guess),before):np.testing.assert_array_equal(value,copy_)

    def test_nonfinite_residual_rejects_all_rows_without_mutation(self):
        functions=nonlinear_functions("nonfinite")
        backend=M50TROMArrayBackend(functions,capacity_rows=4,input_names=("fixture_input",),nd=2,na=2)
        x=np.full((2,2),.3);u=np.ones((2,1));guess=np.array([[-.2,.4],[1.,1.]])
        before=guess.copy()
        with self.assertRaises(ROMDomainError):original_numpy_consistency(functions,x,u,guess)
        with self.assertRaisesRegex(ROMDomainError,"nonfinite residual"):
            backend.consistent(x,u,guess)
        np.testing.assert_array_equal(guess,before)

    def test_exact_fifty_residual_evaluation_limit_is_not_relaxed(self):
        functions=nonlinear_functions("slow")
        backend=M50TROMArrayBackend(functions,capacity_rows=2,input_names=("fixture_input",),nd=2,na=2)
        x=np.zeros((1,2));u=np.ones((1,1));guess=np.ones((1,2))
        with self.assertRaises(ROMDomainError):original_numpy_consistency(functions,x,u,guess)
        with self.assertRaisesRegex(ROMDomainError,"50 Newton residual evaluations exhausted"):
            backend.consistent(x,u,guess)


if __name__=="__main__":unittest.main()
