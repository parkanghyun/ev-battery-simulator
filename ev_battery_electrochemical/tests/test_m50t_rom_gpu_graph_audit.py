"""Small exact-expression fixtures; no DFN trajectory or GPU is required."""
import copy
from pathlib import Path
import sys
import unittest

import casadi as ca
import numpy as np
from scipy.interpolate import make_interp_spline

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from m50t_rom_gpu_graph_audit import (ArrayProgram,UnsupportedGraphError,audit_function,
    cubic_expression,cubic_table,digest,export_array_program)


class GraphAuditTests(unittest.TestCase):
    def test_nonlinear_signed_current_arithmetic_and_leading_batch_axes(self):
        y=ca.MX.sym("y",3);u=ca.MX.sym("u",1)
        sigmoid=1/(1+ca.exp(-100*u[0]))
        outputs=ca.vertcat(ca.exp(y[0])+ca.log(y[1])+ca.sqrt(y[2]),
            ca.tanh(u[0])+(2*sigmoid-1)*y[0],ca.if_else(u[0]>=0,y[1]**2,-y[2]))
        fn=ca.Function("signed_fixture",[y,u],[outputs])
        array=ArrayProgram(export_array_program(fn))
        ys=np.array([[.1,1.2,4.],[.2,1.1,9.],[.3,1.5,16.]])
        us=np.array([[-.25],[0.],[.5]])
        actual=array(ys,us)[0]
        expected=np.stack([np.asarray(fn(a,b),float).ravel() for a,b in zip(ys,us)])
        np.testing.assert_allclose(actual,expected,rtol=2e-15,atol=2e-15)

    def test_sparse_input_and_matrix_output_keep_casadi_column_major_layout(self):
        sparsity=ca.Sparsity.triplet(2,2,[0,1],[0,1])
        y=ca.MX.sym("diagonal",sparsity)
        fn=ca.Function("sparse_fixture",[y],[ca.vertcat(y,2*y)])
        dense=np.array([1.,0.,0.,3.])
        actual=ArrayProgram(export_array_program(fn))(dense)[0]
        expected=np.asarray(fn(np.array([[1.,0.],[0.,3.]])),float).ravel(order="F")
        np.testing.assert_array_equal(actual,expected)

    def test_batch_axes_broadcast_across_graph_arguments(self):
        y=ca.MX.sym("y",2);u=ca.MX.sym("u")
        fn=ca.Function("broadcast",[y,u],[ca.vertcat(y[0]+u,y[1],2.)])
        program=ArrayProgram(export_array_program(fn))
        result=program(np.array([1.,2.]),np.array([[0.],[.5],[-.5]]))[0]
        np.testing.assert_array_equal(result,[[1.,2.,2.],[1.5,2.,2.],[.5,2.,2.]])

    def test_comparison_results_keep_casadi_numeric_arithmetic(self):
        x=ca.MX.sym("x",2)
        fn=ca.Function("numeric_boolean",[x],[(x[0]>0)+(x[1]>0)])
        program=ArrayProgram(export_array_program(fn))
        np.testing.assert_array_equal(program(np.array([[1.,1.],[1.,-1.],[-1.,-1.]]))[0],[[2.],[1.],[0.]])

    def test_unported_call_is_refused_instead_of_substituting_a_linear_curve(self):
        x=np.linspace(0,1,8);y=np.sin(x*2)
        spline=make_interp_spline(x,y,k=3)
        bs=ca.Function.bspline("deliberate_BSpline",[spline.t],spline.c.tolist(),[3],1)
        z=ca.MX.sym("z");fn=ca.Function("unported",[z],[bs(z)])
        report=audit_function(fn)
        self.assertFalse(report["portable"])
        self.assertTrue(any("OP_BSPLINE" in (row["operation_counts"] or {}) for row in report["embedded_functions"]))
        with self.assertRaises(UnsupportedGraphError):export_array_program(fn)

    def test_exact_cubic_matches_bspline_values_and_first_derivative_at_and_between_knots(self):
        x=np.array([0.,.07,.19,.4,.6,.9,1.]);y=np.cos(x*4)+x*x
        spline=make_interp_spline(x,y,k=3)
        z=ca.MX.sym("z");bs=ca.Function.bspline("source_BSpline",[spline.t],spline.c.tolist(),[3],1)
        exact=cubic_expression(z,cubic_table(x,y))
        original=ca.Function("source",[z],[bs(z),ca.jacobian(bs(z),z)])
        port=ca.Function("polynomial",[z],[exact,ca.jacobian(exact,z)])
        evaluator=ArrayProgram(export_array_program(port))
        for point in np.unique(np.r_[x,np.linspace(0,1,37)]):
            reference=original(point);converted=port(point);array=evaluator(np.array([point]))
            for a,b,c in zip(reference,converted,array):
                np.testing.assert_allclose(a,b,rtol=2e-12,atol=2e-12)
                np.testing.assert_allclose(np.asarray(b).ravel(),c,rtol=2e-12,atol=2e-12)

    def test_cubic_outside_domain_matches_casadi_zero_and_derivatives_are_explicit(self):
        x=np.linspace(0,1,8);y=x**3-x
        z=ca.MX.sym("z")
        for order in (0,1,2):
            spline=make_interp_spline(x,y,k=3).derivative(order)
            source=ca.Function.bspline("curve"+str(order),[spline.t],spline.c.tolist(),[spline.k],1)
            port=ca.Function("ported"+str(order),[z],[cubic_expression(z,cubic_table(x,y,order))])
            for point in (-.1,0.,.33,1.,1.1):
                self.assertAlmostEqual(float(source(point)),float(port(point)),places=11)

    def test_actual_shipped_graphite_ocp_table_preserves_values_and_slope(self):
        import pybamm
        import pybamm.input.parameters.lithium_ion.Chen2020_composite as composite
        name,(xs,ys)=composite.graphite_ocp_Enertech_Ai2020_data
        z=ca.MX.sym("sto")
        original=composite.graphite_ocp_Enertech_Ai2020(pybamm.InputParameter("sto"))
        curve=original.to_casadi(inputs={"sto":z})
        converted=cubic_expression(z,cubic_table(xs[0],ys))
        reference=ca.Function("actual_csv_source",[z],[curve,ca.jacobian(curve,z)])
        port=ca.Function("actual_csv_polynomial",[z],[converted,ca.jacobian(converted,z)])
        points=np.unique(np.r_[xs[0],(xs[0][:-1]+xs[0][1:])/2])
        max_value=max_slope=0.
        for point in points:
            a=reference(point);b=port(point)
            max_value=max(max_value,abs(float(a[0])-float(b[0])))
            max_slope=max(max_slope,abs(float(a[1])-float(b[1])))
        self.assertLess(max_value,1e-12)
        self.assertLess(max_slope,1e-9)

    def test_tampered_or_unsupported_instruction_is_fail_closed(self):
        x=ca.MX.sym("x");program=export_array_program(ca.Function("simple",[x],[x+1]))
        altered=copy.deepcopy(program);altered["instructions"][0]["op"]="OP_FAKE"
        with self.assertRaisesRegex(ValueError,"checksum"):ArrayProgram(altered)
        altered.pop("program_sha256");altered["program_sha256"]=digest(altered)
        with self.assertRaises(UnsupportedGraphError):ArrayProgram(altered)

    def test_fp32_backend_is_refused_before_computation(self):
        class FakeFP32:
            float64=np.float32
            asarray=staticmethod(np.asarray)
        x=ca.MX.sym("x");program=ArrayProgram(export_array_program(ca.Function("precision",[x],[x+1])))
        with self.assertRaisesRegex(ValueError,"FP64"):program(np.array([1.]),xp=FakeFP32)


if __name__=="__main__":unittest.main()
