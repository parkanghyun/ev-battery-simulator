"""Shared processing must preserve four independent actual DFN cell histories."""
import copy
import os
from pathlib import Path
import unittest

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
import numpy as np

from echem.checkpoint import seal_checkpoint
from echem.engine import (AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT,
                          DFNCellEngine, StepRejectedError)
from echem.e78_parameters import apply_e78_dynamic_fit, build_e78_candidate
from echem.parameters import bind_identity
from echem.shared_engine import SharedDFNTemplate

MESH = {"x_n":5,"x_s":4,"x_p":5,"r_n":6,"r_p":6}


class SharedEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.identity, _ = apply_e78_dynamic_fit(*build_e78_candidate())

    def common(self):
        return dict(options={"SEI":"none","lithium plating":"none"},
                    empirical_aging=True, initial_soc=.6, initial_temperature_c=20,
                    mesh=MESH, solver_settings={"options":{"num_threads":1}})

    def parameterized(self, factor):
        p = self.p.copy()
        p.update({"Nominal cell capacity [A.h]":78*factor,
                  "Number of electrodes connected in parallel to make a cell":36*factor})
        i = copy.deepcopy(self.identity);i.pop("parameter_sha256",None)
        i["test_capacity_factor"] = factor
        return p, bind_identity(p,i)

    def test_four_cells_match_independent_engines_with_capacity_scatter(self):
        template = SharedDFNTemplate(self.p,identity=self.identity,**self.common())
        references, shared = [], []
        for factor in (.96,1.,1.04,.98):
            p,i = self.parameterized(factor)
            references.append(DFNCellEngine(p,identity=i,**self.common()))
            shared.append(template.create_cell(p,identity=i))
        self.assertEqual(len({id(e.simulation) for e in shared}),1)
        self.assertEqual(len({id(e._accepted_solution) for e in shared}),4)
        snapshots = [e.checkpoint() for e in shared]
        self.assertFalse(np.shares_memory(shared[0]._accepted_solution.all_ys[-1],
                                         shared[1]._accepted_solution.all_ys[-1]))
        for tick in range(3):
            for j,(a,b) in enumerate(zip(shared,references)):
                current = ((22.,-31.,0.,48.)[j]) * (-1 if tick==1 else 1)
                actual,expected = a.step(4.,current,20.),b.step(4.,current,20.)
                self.assertAlmostEqual(actual["voltage_v"],expected["voltage_v"],delta=2e-6)
                self.assertAlmostEqual(actual["temperature_c"],expected["temperature_c"],delta=2e-6)
                self.assertEqual(actual["counters"],expected["counters"])
                self.assertAlmostEqual(actual["soc_electrode_reference"],expected["soc_electrode_reference"],delta=1e-8)
                for later in range(j+1,4):
                    if tick==0:self.assertEqual(shared[later].checkpoint(),snapshots[later])

    def test_trial_interleaving_and_restore_keep_cell_state_isolated(self):
        template = SharedDFNTemplate(self.p,identity=self.identity,**self.common())
        a = template.create_cell(capacity_scale=.97)
        b = template.create_cell(capacity_scale=1.03)
        before_a,before_b = a.checkpoint(),b.checkpoint()
        trial_a = a.preview_step(3,30,20)
        trial_b = b.preview_step(3,-20,20)
        self.assertEqual(a.checkpoint(),before_a);self.assertEqual(b.checkpoint(),before_b)
        a.commit_preview(trial_a)
        self.assertEqual(b.checkpoint(),before_b)
        b.commit_preview(trial_b)
        self.assertNotEqual(a.state["soc_electrode_reference"],b.state["soc_electrode_reference"])
        saved = a.checkpoint()
        restored = template.create_cell(capacity_scale=.97,checkpoint=saved)
        fresh_template = SharedDFNTemplate(self.p,identity=self.identity,**self.common())
        restored_new_graph = fresh_template.create_cell(capacity_scale=.97,checkpoint=saved)
        self.assertEqual(restored.state,a.state)
        self.assertEqual(restored_new_graph.state,a.state)
        x,y,z = a.step(4,12,20),restored.step(4,12,20),restored_new_graph.step(4,12,20)
        self.assertAlmostEqual(x["voltage_v"],y["voltage_v"],delta=2e-6)
        self.assertAlmostEqual(x["voltage_v"],z["voltage_v"],delta=2e-6)
        self.assertEqual(x["counters"],y["counters"])
        with self.assertRaisesRegex(ValueError,"Stale"):
            a.commit_preview(trial_a)

    def test_other_material_changes_are_rejected_and_rejection_preserves_peers(self):
        template = SharedDFNTemplate(self.p,identity=self.identity,**self.common())
        a = template.create_cell()
        p,i = self.parameterized(1.)
        p.update({"Contact resistance [Ohm]":.002})
        with self.assertRaisesRegex(ValueError,"material/geometry"):
            template.create_cell(p)
        p,i = self.parameterized(.97)
        p.update({"Number of electrodes connected in parallel to make a cell":36.})
        with self.assertRaisesRegex(ValueError,"proportionally"):
            template.create_cell(p)
        peer = template.create_cell(capacity_scale=1.02)
        before = peer.checkpoint()
        with self.assertRaises(StepRejectedError):
            a.preview_step(100000,156,20)
        self.assertEqual(peer.checkpoint(),before)

    def test_common_thermal_boundary_override_is_preserved(self):
        kwargs=self.common();kwargs["thermal_boundary_conductance_w_k"]=2.3
        template=SharedDFNTemplate(self.p,identity=self.identity,**kwargs)
        p,i=self.parameterized(.98)
        shared=template.create_cell(p,identity=i)
        reference=DFNCellEngine(p,identity=i,**kwargs)
        a=shared.preview_step(5,10,10)
        b=reference.preview_step(5,10,10)
        self.assertAlmostEqual(a["mean_heat_to_boundary_w"],b["mean_heat_to_boundary_w"],delta=1e-5)
        self.assertAlmostEqual(shared.preview_state(a)["temperature_c"],
                               reference.preview_state(b)["temperature_c"],delta=2e-6)
        self.assertEqual(shared.thermal_boundary_conductance_w_k,2.3)

    def assert_observer_matches_processed_state(self, cell):
        """Compare on the very same full DAE state, without solver tolerances."""
        actual=cell.state
        with cell.template.lock:
            expected=DFNCellEngine.state.fget(cell)
        self.assertEqual(set(actual),set(expected))
        self.assertEqual(actual["counters"],expected["counters"])
        self.assertEqual(set(actual["_diagnostics"]),set(expected["_diagnostics"]))
        for key,value in expected.items():
            if key=="_diagnostics":
                for name,diagnostic in value.items():
                    self.assertAlmostEqual(actual[key][name],diagnostic,delta=2e-12,
                                           msg=f"diagnostic {name}")
            elif isinstance(value,(int,float)):
                self.assertAlmostEqual(actual[key],value,delta=2e-10,msg=key)
            else:self.assertEqual(actual[key],value,key)

    def test_vector_observer_matches_every_existing_output_and_cache_rollbacks(self):
        template=SharedDFNTemplate(self.p,identity=self.identity,**self.common())
        cell=template.create_cell(capacity_scale=.97)
        peer=template.create_cell(capacity_scale=1.03)
        self.assert_observer_matches_processed_state(cell)
        self.assert_observer_matches_processed_state(peer)
        accepted=cell.runtime_snapshot()
        before=cell.state
        peer_before=peer.checkpoint()
        trial=cell.preview_step(6,28,12,capacity_retention=.98,extra_resistance_ohm=.0001)
        # Preview evaluation must not leave its cached values as accepted state.
        self.assertEqual(cell.state,before)
        viewed=cell.preview_state(trial)
        self.assertEqual(viewed["counters"]["accepted_steps"],1)
        self.assertEqual(cell.state,before)
        committed=cell.commit_preview(trial)
        self.assertEqual(committed,cell.state)
        self.assert_observer_matches_processed_state(cell)
        self.assertEqual(peer.checkpoint(),peer_before)
        self.assert_observer_matches_processed_state(peer)
        # Mutating a returned report cannot mutate the accepted counter cache.
        returned=cell.state
        returned["counters"]["accepted_steps"]=10000
        returned["_diagnostics"]["negative_sei_thickness_m"]=10000
        self.assertEqual(cell.state["counters"]["accepted_steps"],1)
        self.assert_observer_matches_processed_state(cell)
        restored=template.create_cell(capacity_scale=.97,checkpoint=cell.checkpoint())
        self.assert_observer_matches_processed_state(restored)
        self.assertEqual(restored.state,cell.state)
        cell.restore_runtime(accepted)
        self.assertEqual(cell.state,before)
        self.assert_observer_matches_processed_state(cell)

    def test_temperature_observer_uses_candidate_inputs_and_same_adaptive_samples(self):
        kwargs=self.common();kwargs["thermal_boundary_conductance_w_k"]=2.3
        template=SharedDFNTemplate(self.p,identity=self.identity,**kwargs)
        cell=template.create_cell(capacity_scale=.97)
        cell.step(2,22,20)
        inputs=dict(sorted({CURRENT_INPUT:-31.,AMBIENT_INPUT:278.15,
                            AREA_INPUT:cell.base_interfaces*.98,
                            CONTACT_INPUT:cell.base_contact_ohm+.0001}.items()))
        before=cell.checkpoint()
        with template.lock:
            candidate=cell.simulation.step(7,starting_solution=cell._accepted_solution,
                                           inputs=inputs,save=False)
            self.assertEqual(len(candidate.all_ts),1)
            temperatures=np.asarray(candidate["Volume-averaged cell temperature [K]"].entries).reshape(-1)
            expected=float(np.trapezoid(temperatures,candidate.t)/7)-273.15
            actual=cell._mean_temperature_c(candidate,7)
        self.assertAlmostEqual(actual,expected,delta=2e-12)
        self.assertEqual(cell.checkpoint(),before)


if __name__=="__main__":unittest.main()
