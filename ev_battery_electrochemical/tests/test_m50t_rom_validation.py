"""Failure-sensitive validation arithmetic and hold-out provenance checks."""
import copy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import m50t_rom_validation as validation


def row(current=1.,voltage=3.7,charge=0.,discharge=1/3600):
    return dict(input=dict(dt_s=1.),state=dict(time_s=1.,cell_current_a=current,voltage_v=voltage,
        temperature_c=25.,reference_soc=.6,counters=dict(charge_ah=charge,discharge_ah=discharge),
        lithium_inventory_residual_mol=0.,source_evaluated_inventory_residual_mol=0.),
        mean_heat_to_boundary_w=.001,wall_seconds=.1)


class ROMValidationTests(unittest.TestCase):
    def test_holdout_overlap_is_an_error(self):
        with self.assertRaisesRegex(ValueError,"training provenance"):
            validation.assert_holdout_disjoint(["abc"],["abc","def"])
        self.assertTrue(validation.assert_holdout_disjoint(["abc"],["def"]))

    def test_equal_traces_pass_and_time_is_separate_from_accuracy(self):
        teacher=[row()];rom=copy.deepcopy(teacher);rom[0]["wall_seconds"]=.001
        result=validation.compare_traces(teacher,rom)
        self.assertTrue(result["passed"]);self.assertEqual(result["integration_speedup"],100.)

    def test_initial_voltage_mismatch_is_not_hidden_by_later_good_endpoints(self):
        teacher=row()["state"];rom=copy.deepcopy(teacher)
        rom["voltage_v"]+=.1
        self.assertFalse(validation.compare_initial_states(teacher,rom)["passed"])

    def test_missing_or_nonconserved_inventory_cannot_pass(self):
        candidate=[row()];candidate[0]["state"].pop("lithium_inventory_residual_mol")
        self.assertFalse(validation.compare_traces([row()],candidate)["passed"])
        candidate=[row()];candidate[0]["state"]["source_evaluated_inventory_residual_mol"]=1e-5
        self.assertFalse(validation.compare_traces([row()],candidate)["passed"])

    def test_programming_error_is_not_a_successful_domain_rejection(self):
        class Broken:
            def checkpoint(self):return {"state":0.}
            def step(self,*args,**kwargs):raise AttributeError("implementation bug")
        probe=validation.atomic_rejection_probe(Broken(),dict(dt_s=1.,current_a=4.,ambient_c=25.,
            capacity_retention=1.,extra_resistance_ohm=0.),"test")
        self.assertFalse(probe["passed"])
        self.assertTrue(probe["state_unchanged"])

    def test_warmup_never_commits_and_exactly_preserves_origin(self):
        class Fake:
            def __init__(self):self.accepted=0.;self.commit_calls=0
            def checkpoint(self):return dict(time_s=self.accepted)
            def runtime_snapshot(self):return self.accepted
            def restore_runtime(self,snapshot):self.accepted=snapshot
            def preview_step(self,*args,**kwargs):return dict(candidate_time=1.)
            def preview_state(self,candidate):return candidate
            def commit_preview(self,candidate):self.commit_calls+=1
        engine=Fake();receipt=validation.noncommitting_warmup(engine)
        self.assertEqual(engine.accepted,0.);self.assertEqual(engine.commit_calls,0)
        self.assertTrue(receipt["accepted_state_unchanged_after_preview"])
        self.assertTrue(receipt["accepted_state_unchanged_after_restore"])

    def test_mutating_preview_cannot_be_hidden_by_warmup_restore(self):
        class Bad:
            def __init__(self):self.accepted=0.
            def checkpoint(self):return dict(time_s=self.accepted)
            def runtime_snapshot(self):return self.accepted
            def restore_runtime(self,snapshot):self.accepted=snapshot
            def preview_step(self,*args,**kwargs):self.accepted=1.;return {}
            def preview_state(self,candidate):return candidate
        engine=Bad()
        with self.assertRaisesRegex(RuntimeError,"changed accepted"):
            validation.noncommitting_warmup(engine)
        self.assertEqual(engine.accepted,0.)

    def test_voltage_charge_and_temperature_fail_independently(self):
        changes=[("voltage_v",.02),("temperature_c",.5)]
        for key,delta in changes:
            candidate=[row()];candidate[0]["state"][key]+=delta
            with self.subTest(key=key):self.assertFalse(validation.compare_traces([row()],candidate)["passed"])
        candidate=[row()];candidate[0]["state"]["counters"]["discharge_ah"]+=1e-5
        self.assertFalse(validation.compare_traces([row()],candidate)["passed"])

    def test_missing_prefix_cannot_produce_false_speedup(self):
        result=validation.compare_traces([row(),row()],[row()])
        self.assertFalse(result["passed"]);self.assertFalse(result["speedup_comparable"])

    def test_sign_reversal_errors_do_not_cancel_energy(self):
        teacher=[row(current=1.),row(current=-1.,charge=1/3600,discharge=0.)]
        rom=copy.deepcopy(teacher)
        rom[0]["state"]["voltage_v"]+=.1
        rom[1]["state"]["voltage_v"]-=.1
        result=validation.compare_traces(teacher,rom)
        self.assertFalse(result["passed"])
        self.assertGreater(result["max_errors"]["charge_energy_relative"],.01)
        self.assertGreater(result["max_errors"]["discharge_energy_relative"],.01)

    def test_memory_histories_have_equal_net_charge_and_final_input(self):
        a,b=validation.protocol("memory_a"),validation.protocol("memory_b")
        self.assertEqual(sum(s["dt_s"]*s["current_a"] for s in a),0.)
        self.assertEqual(sum(s["dt_s"]*s["current_a"] for s in b),0.)
        self.assertEqual(a[-1]["current_a"],b[-1]["current_a"])
        self.assertNotEqual(validation.content_hash(a),validation.content_hash(b))

    def test_longer_holdout_has_balanced_charge_and_ten_second_rests(self):
        trace=validation.protocol("balanced_54s")
        self.assertEqual(len(trace),54)
        self.assertAlmostEqual(sum(s["current_a"]*s["dt_s"] for s in trace),0.,places=14)
        self.assertTrue(all(s["current_a"]==0. for s in trace[-10:]))
        self.assertFalse(any(abs(s["current_a"]) in (1.,3.) for s in trace))


if __name__=="__main__":unittest.main()
