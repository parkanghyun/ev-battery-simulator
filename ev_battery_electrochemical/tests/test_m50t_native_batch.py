"""Batch routing/transaction tests plus bounded two-cell DFN equivalence.

The real-DFN tests use sub-second intervals only. They do not validate pack or
vehicle fidelity; full-pack timing/equivalence belongs to the isolated tool.
"""
import copy
from pathlib import Path
import unittest

import numpy as np

from test_weighted_parallel import AnalyticCell
from echem.engine import StepRejectedError
from echem.weighted_parallel import WeightedParallelPack


class BatchAnalyticCell(AnalyticCell):
    calls=0

    @staticmethod
    def batch_eligible(engines):
        return len(engines)>1 and all(type(e) is BatchAnalyticCell for e in engines)

    @staticmethod
    def preview_batch(engines,dt,currents,boundaries,retentions,resistances):
        BatchAnalyticCell.calls+=1
        return [e.preview_step(dt,i,t,capacity_retention=q,extra_resistance_ohm=r)
                for e,i,t,q,r in zip(engines,currents,boundaries,retentions,resistances)]


class BatchRoutingTests(unittest.TestCase):
    @staticmethod
    def make(enabled,cls=BatchAnalyticCell):
        return WeightedParallelPack([cls(3.8+.001*i,.025+.001*i,cubic=.0002)
                                     for i in range(4)],[1,7,10,14],use_native_batch=enabled)

    def assert_same(self,a,b):
        for x,y in zip(a.engines,b.engines):self.assertEqual(x.state,y.state)
        self.assertEqual(a.time_s,b.time_s);self.assertEqual(a.accepted_steps,b.accepted_steps)
        np.testing.assert_array_equal(a._last_currents,b._last_currents)
        for key in ("iterations","preview_integrations","kcl_residual_a","common_voltage_residual_v",
                    "slope_refreshes","line_search_trials","solver_policy"):
            self.assertEqual(a.last_diagnostics[key],b.last_diagnostics[key],key)

    def test_batch_linear_nonlinear_and_symmetric_probes_keep_same_states(self):
        a,b=self.make(False),self.make(True);BatchAnalyticCell.calls=0
        for current in (40.,-20.,0.,0.):
            x=a.step_current(.25,current);y=b.step_current(.25,current)
            self.assert_same(a,b)
            self.assertEqual(x["mean_heat_to_boundary_w_by_engine"],y["mean_heat_to_boundary_w_by_engine"])
        self.assertGreater(BatchAnalyticCell.calls,0)
        self.assertGreater(b.last_diagnostics["native_batch_calls"],0)
        self.assertEqual(a.last_diagnostics["native_batch_calls"],0)

    def test_unsupported_engine_falls_back_to_original_route(self):
        a,b=self.make(False,AnalyticCell),self.make(True,AnalyticCell)
        for current in (40.,-20.,0.):
            a.step_current(.5,current);b.step_current(.5,current);self.assert_same(a,b)
        self.assertEqual(b.last_diagnostics["native_batch_calls"],0)

    def test_failed_batch_and_partially_completed_commit_roll_back_all_cells(self):
        for failure in ("preview","commit"):
            a=self.make(True);saved=a.runtime_snapshot()
            setattr(a.engines[-1],"fail_"+failure,True)
            with self.assertRaises(StepRejectedError):a.step_current(.25,40.)
            self.assertEqual(a.runtime_snapshot()["cells"],saved["cells"])
            self.assertEqual(a.runtime_snapshot()["scalars"],saved["scalars"])
            np.testing.assert_array_equal(a._last_currents,saved["currents"])
        with self.assertRaises(ValueError):WeightedParallelPack([AnalyticCell()],use_native_batch="yes")


class TwoCellDFNBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from echem.m50t_calibrated import build_calibrated_candidate
        from echem.m50t_candidate import MESH,OPTIONS
        from echem.shared_engine import SharedDFNTemplate
        root=Path(__file__).resolve().parents[1]
        parameters,identity=build_calibrated_candidate(root/"calibration/m50t_initial_state.json")
        cls.template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=MESH,
            empirical_aging=True,initial_soc=.6,initial_temperature_c=25.,
            solver_settings={"options":{"num_threads":1,"compile":False}})

    def cells(self):
        return [self.template.create_cell(capacity_scale=q) for q in (.97,1.03)]

    def assert_candidates_equal(self,engines,left,right):
        for e,a,b in zip(engines,left,right):
            np.testing.assert_allclose(a["solution"].all_ys[-1],b["solution"].all_ys[-1],atol=1e-10,rtol=1e-12)
            np.testing.assert_allclose(a["solution"].all_yps[-1],b["solution"].all_yps[-1],atol=1e-10,rtol=1e-12)
            self.assertEqual(a["counters"],b["counters"])
            self.assertAlmostEqual(a["mean_heat_to_boundary_w"],b["mean_heat_to_boundary_w"],places=11)
            x,y=e.preview_state(a),e.preview_state(b)
            for key in ("voltage_v","temperature_c","reference_soc"):
                self.assertAlmostEqual(x[key],y[key],places=10)

    def test_first_use_and_distinct_histories_match_individual_preview(self):
        from echem.shared_engine import SharedDFNCellEngine
        engines=self.cells();old=[e.checkpoint() for e in engines]
        batch=SharedDFNCellEngine.preview_batch(engines,.125,[.7,-.4],[25.]*2,[1.]*2,[0.]*2)
        sequential=[e.preview_step(.125,i,25.) for e,i in zip(engines,[.7,-.4])]
        self.assert_candidates_equal(engines,sequential,batch)
        self.assertEqual([e.checkpoint() for e in engines],old)
        for e,current in zip(engines,[.8,-.7]):e.step(.125,current,25.)
        self.assertFalse(np.array_equal(engines[0]._accepted_solution.all_ys[-1],engines[1]._accepted_solution.all_ys[-1]))
        self.assertFalse(np.array_equal(engines[0]._accepted_solution.all_yps[-1],engines[1]._accepted_solution.all_yps[-1]))
        old=[e.checkpoint() for e in engines]
        for currents in ([1.1,.9],[-.3,-.5],[.0001,-.0002]):
            sequential=[e.preview_step(.25,i,25.) for e,i in zip(engines,currents)]
            batch=SharedDFNCellEngine.preview_batch(engines,.25,currents,[25.]*2,[1.]*2,[0.]*2)
            self.assert_candidates_equal(engines,sequential,batch)
            self.assertEqual([e.checkpoint() for e in engines],old)

    def test_one_row_voltage_event_preserves_every_accepted_cell(self):
        from echem.shared_engine import SharedDFNCellEngine
        engines=self.cells();old=[e.checkpoint() for e in engines]
        with self.assertRaises(StepRejectedError):
            [e.preview_step(1.,i,25.) for e,i in zip(engines,[.2,-100.])]
        with self.assertRaises(StepRejectedError):
            SharedDFNCellEngine.preview_batch(engines,1.,[.2,-100.],[25.]*2,[1.]*2,[0.]*2)
        self.assertEqual([e.checkpoint() for e in engines],old)

    def test_invalid_numeric_types_match_engine_and_preserve_all_states(self):
        from echem.shared_engine import SharedDFNCellEngine
        engines=self.cells();old=[e.checkpoint() for e in engines]
        # Native input validation must never make bool/string/bytes physical
        # numbers merely because float(value) succeeds. No solve is attempted.
        for bad in (True,False,"0.5",b"0.5",float("nan"),float("inf")):
            for field in ("dt","current","boundary","retention","resistance"):
                with self.subTest(field=field,bad=repr(bad)):
                    args=dict(dt=.125,cell_current_a=.5,ambient_c=25.,
                              capacity_retention=1.,extra_resistance_ohm=0.)
                    key={"dt":"dt","current":"cell_current_a","boundary":"ambient_c",
                         "retention":"capacity_retention","resistance":"extra_resistance_ohm"}[field]
                    args[key]=bad
                    with self.assertRaises(ValueError):engines[0].preview_step(**args)
                    dt=bad if field=="dt" else .125
                    vectors=[[.5,.7],[25.,25.],[1.,1.],[0.,0.]]
                    if field!="dt":vectors[["current","boundary","retention","resistance"].index(field)][0]=bad
                    with self.assertRaises(ValueError):
                        SharedDFNCellEngine.preview_batch(engines,dt,*vectors)
                    self.assertEqual([e.checkpoint() for e in engines],old)


if __name__=="__main__":unittest.main()
