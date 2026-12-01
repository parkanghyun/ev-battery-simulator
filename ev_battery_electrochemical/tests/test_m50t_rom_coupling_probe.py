"""Independent seed-only/full-corrector contracts using a soluble circuit."""
import copy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import m50t_rom_coupling_probe as probe
from echem.engine import StepRejectedError
from echem.weighted_parallel import WeightedParallelPack
from echem.m50t_rom_coupling import ROMAssistedParallelPack


class LinearCell:
    """Closed-form3.8-RI terminal model; never a DFN accuracy stand-in."""
    def __init__(self,resistance,ocv=3.8):
        self.resistance=resistance;self.ocv=ocv;self.time=0.;self.current=0.;self.trials=0
        self.counters=dict(accepted_steps=0,net_discharge_ah=0.,discharge_ah=0.,charge_ah=0.,throughput_ah=0.)
    @property
    def state(self):
        return dict(time_s=self.time,cell_current_a=self.current,voltage_v=self.ocv-self.resistance*self.current,
            temperature_c=25.,reference_soc=.6-self.counters["net_discharge_ah"]/5.,nominal_capacity_ah=5.,
            counters=copy.deepcopy(self.counters))
    def runtime_snapshot(self):return self.time,self.current,copy.deepcopy(self.counters)
    def restore_runtime(self,saved):self.time,self.current=saved[:2];self.counters=copy.deepcopy(saved[2])
    def checkpoint(self):return dict(time_s=self.time,current=self.current,counters=copy.deepcopy(self.counters))
    def preview_step(self,dt,current,ambient,**kwargs):
        self.trials+=1
        if abs(current)>4.:raise StepRejectedError("Deliberate analytic trial bound")
        counters=copy.deepcopy(self.counters);ah=current*dt/3600
        counters["accepted_steps"]+=1;counters["net_discharge_ah"]+=ah
        counters["discharge_ah"]+=max(ah,0.);counters["charge_ah"]+=max(-ah,0.);counters["throughput_ah"]+=abs(ah)
        return dict(owner=self,start=self.time,time=self.time+dt,current=current,counters=counters,mean_heat_to_boundary_w=0.)
    def preview_state(self,candidate):
        if candidate["owner"] is not self or candidate["start"]!=self.time:raise ValueError("Stale analytic candidate")
        before=self.runtime_snapshot()
        try:
            self.time=candidate["time"];self.current=candidate["current"];self.counters=copy.deepcopy(candidate["counters"])
            return self.state
        finally:self.restore_runtime(before)
    def commit_preview(self,candidate):
        state=self.preview_state(candidate);self.time=candidate["time"];self.current=candidate["current"]
        self.counters=copy.deepcopy(candidate["counters"]);return state


class Predictor:
    def __init__(self,seed):self.seed=seed;self.calls=0
    def predict(self,*args,**kwargs):
        self.calls+=1
        return dict(currents_a=self.seed,diagnostics=dict(status="analytic_seed",build_seconds=0.,predict_seconds=0.))


def make(assisted=False,seed=None,policy="always"):
    cells=[LinearCell(.02),LinearCell(.03)]
    kwargs=dict(max_abs_cell_current_a=12.,use_native_batch=False)
    return (ROMAssistedParallelPack(cells,[1,1],predictor=Predictor(seed),prediction_policy=policy,**kwargs)
            if assisted else WeightedParallelPack(cells,[1,1],**kwargs))


class CouplingProbeTests(unittest.TestCase):
    def test_seed_is_only_a_guess_and_full_corrector_matches_soluble_root(self):
        baseline=make();assisted=make(True,[1.2,.8])
        a=baseline.step_current(1.,2.,25.);b=assisted.step_current(1.,2.,25.)
        self.assertTrue(b["full_dfn_corrector"]);self.assertTrue(b["predictor_seed_used"])
        self.assertFalse(b["predictor_retry_baseline"])
        self.assertAlmostEqual(a["pack_voltage_v"],b["pack_voltage_v"],places=7)
        for cell,expected in zip(assisted.engines,[1.2,.8]):
            self.assertAlmostEqual(cell.current,expected,places=7)
            self.assertEqual(cell.time,1.);self.assertEqual(cell.counters["accepted_steps"],1)

    def test_rejected_seed_retries_from_exact_prefix_and_advances_once(self):
        baseline=make();assisted=make(True,[5.,-5.])
        a=baseline.step_current(1.,2.,25.);b=assisted.step_current(1.,2.,25.)
        self.assertTrue(b["predictor_retry_baseline"])
        self.assertGreater(sum(cell.trials for cell in assisted.engines),sum(cell.trials for cell in baseline.engines))
        self.assertAlmostEqual(a["pack_voltage_v"],b["pack_voltage_v"],places=8)
        for cell in assisted.engines:
            self.assertEqual(cell.time,1.);self.assertEqual(cell.counters["accepted_steps"],1)

    def test_absent_seed_is_exact_original_baseline_path(self):
        baseline=make();assisted=make(True,None)
        baseline.step_current(1.,2.,25.);result=assisted.step_current(1.,2.,25.)
        self.assertFalse(result["predictor_seed_used"])
        self.assertEqual(probe.physical_checkpoint(baseline),probe.physical_checkpoint(assisted))

    def test_noncommitting_warmup_preserves_all_full_source_checkpoints(self):
        group=make();before=probe.physical_checkpoint(group)
        receipt=probe.warm_full_DFN_previews(group,[1.,1.],[0.,0.],[25.,25.])
        self.assertTrue(receipt["accepted_full_DFN_checkpoint_unchanged"])
        self.assertEqual(probe.physical_checkpoint(group),before)

    def test_rejected_request_preserves_previously_accepted_prefix(self):
        group=make(True,None);group.step_current(1.,2.,25.)
        before=probe.physical_checkpoint(group)
        with self.assertRaises(ValueError):group.step_current(1.,100.,25.)
        self.assertEqual(probe.physical_checkpoint(group),before)

    def test_adaptive_policy_skips_an_ordinary_interval(self):
        group=make(True,None,"near_zero_expensive")
        result=group.step_current(1.,2.,25.)
        self.assertFalse(result["predictor_seed_used"])
        self.assertEqual(group._rom_current_predictor.calls,0)
        self.assertEqual(result["rom_predictor"]["status"],"skipped_cheap_DFN_interval")

    def test_uniform_seed_still_solves_real_circulating_currents_at_net_zero(self):
        cells=[LinearCell(.02,3.81),LinearCell(.03,3.79)]
        predictor=Predictor(None)
        group=ROMAssistedParallelPack(cells,[1,1],predictor=predictor,
            prediction_policy="equal_current_transition",use_native_batch=False,max_abs_cell_current_a=12.)
        group.step_current(1.,2.,25.)
        result=group.step_current(1.,0.,25.)
        self.assertTrue(result["predictor_seed_used"])
        self.assertTrue(result["full_dfn_corrector"])
        self.assertEqual(predictor.calls,0)
        self.assertAlmostEqual(cells[0].current,.4,places=7)
        self.assertAlmostEqual(cells[1].current,-.4,places=7)
        self.assertAlmostEqual(result["pack_current_a"],0.,places=9)
        self.assertLessEqual(result["voltage_spread_v"],1e-6)
        self.assertEqual([cell.counters["accepted_steps"] for cell in cells],[2,2])

    def test_unexpected_predictor_error_restores_entire_accepted_prefix(self):
        group=make(True,None)
        group.step_current(1.,2.,25.)
        before=copy.deepcopy(probe.physical_checkpoint(group))
        diagnostics=copy.deepcopy(group.last_diagnostics)
        trials=[cell.trials for cell in group.engines]

        class MutatingPredictor:
            def predict(self,*args,**kwargs):
                # Model a broken cache implementation assigning new accepted
                # objects, rather than merely mutating a scratch preview.
                for cell in group.engines:
                    cell.time=99.;cell.current=3.
                    cell.counters={key:999 for key in cell.counters}
                group.time_s=99.;group.current_a=6.
                group.discharge_ah=9.;group.charge_ah=8.
                group.accepted_steps=999
                group._last_currents=group._last_currents*0.+3.
                group.last_diagnostics={"corrupted":True}
                raise RuntimeError("Deliberate unexpected predictor failure")

        group._rom_current_predictor=MutatingPredictor()
        with self.assertRaisesRegex(RuntimeError,"Deliberate unexpected predictor failure"):
            group.step_current(1.,0.,25.)
        self.assertEqual(probe.physical_checkpoint(group),before)
        self.assertEqual(group.last_diagnostics,diagnostics)
        self.assertEqual([cell.trials for cell in group.engines],trials)


if __name__=="__main__":unittest.main()
