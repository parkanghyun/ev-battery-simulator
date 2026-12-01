"""Analytic non-DFN tests of seed-only current solving and source ownership."""
from collections import OrderedDict
from types import SimpleNamespace
import unittest

import numpy as np

from echem.engine import AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT
from echem.m50t_rom_predictor import ROMCurrentPredictor,PredictorOptions,_source_token,_PredictorBudget


NAMES=(AMBIENT_INPUT,AREA_INPUT,CONTACT_INPUT,CURRENT_INPUT)


class AnalyticSource:
    def __init__(self,index):
        self.resistance=.04+.003*index
        self.base_interfaces=1.;self.base_contact_ohm=0.
        self._inputs=dict(zip(NAMES,[298.15,1.,0.,0.]))
        self._counters=dict(accepted_steps=0,net_discharge_ah=0.,discharge_ah=0.,charge_ah=0.,throughput_ah=0.)
        self._accepted_solution=SimpleNamespace(t=np.array([0.]),
            all_ys=[np.array([[3.8+.002*index],[298.15],[0.]])],all_yps=[np.zeros((3,1))])

    @property
    def state(self):
        y=self._accepted_solution.all_ys[-1][:,-1];current=self._inputs[CURRENT_INPUT]
        voltage=y[0]-(self.resistance+self._inputs[CONTACT_INPUT])*current-.005*np.tanh(100.*current)
        return dict(voltage_v=float(voltage),temperature_c=float(y[1])-273.15,
                    cell_current_a=current,reference_soc=.6)


class AnalyticChart:
    def __init__(self,source,domain):
        self._nd=2;self._na=1;self._anchor_x=source._accepted_solution.all_ys[-1][:2,-1].copy()
        self._anchor_z=np.zeros(1);self._basis=np.eye(2);self._scale=np.ones(2);self._a=np.zeros((2,2));self._z=np.zeros(2)
        self._anchor_time=float(source._accepted_solution.t[-1]);self._anchor_soc=.6;self._anchor_temperature=25.
        self._anchor_retention=source._inputs[AREA_INPUT];self._anchor_extra_r=source._inputs[CONTACT_INPUT]
        self._input_names=NAMES;self.domain=domain
        self._consistent=lambda x,u,guess:np.zeros(1)
        def observer(t,y,u):
            current=u[3]
            return np.array([y[0]-(source.resistance+u[2])*current-.005*np.tanh(100.*current),y[1],0.,1000.,1000.])
        self._observer=observer


class AnalyticBatch:
    def __init__(self,charts,sources):
        self.count=len(charts);self._indices=dict(zip(NAMES,range(4)))
        for name in ("_anchor_x","_anchor_z","_basis","_scale","_a"):
            setattr(self,name,np.stack([getattr(c,name) for c in charts]))
        self._u0=np.array([[e._inputs[name] for name in NAMES] for e in sources])
        self.base_interfaces=np.ones(self.count);self.base_contact_ohm=np.zeros(self.count)
        self._voltage_min_v=np.full(self.count,2.5);self._voltage_max_v=np.full(self.count,4.2)
        self._transitions=OrderedDict();self.resistance=np.array([s.resistance for s in sources]);self.seen_inputs=[]
    def _consistent(self,x,u,guess):self.seen_inputs.append(u.copy());return np.zeros((len(x),1))
    def _mapped(self,name,y,u):
        if name=="_f":return np.zeros((len(y),2))
        if name=="_stoichiometry":return np.full((len(y),6),.5)
        if name=="_observer":
            current=u[:,3]
            voltage=y[:,0]-(self.resistance+u[:,2])*current-.005*np.tanh(100.*current)
            return np.column_stack([voltage,y[:,1],np.zeros(len(y)),np.full(len(y),1000.),np.full(len(y),1000.)])
        raise AssertionError(name)


class ROMPredictorTests(unittest.TestCase):
    def make(self,**overrides):
        sources=[AnalyticSource(j) for j in range(8)]
        defaults=dict(cold_build_budget_seconds=10.,online_budget_seconds=2.)
        defaults.update(overrides)
        predictor=ROMCurrentPredictor(sources,[1,1,2,3,4,5,7,9],options=PredictorOptions(**defaults))
        builds=[]
        def factory(source,**kwargs):builds.append(source);return AnalyticChart(source,kwargs["domain"])
        predictor._rom_factory=factory
        def blocks():
            if predictor._blocks is None:
                predictor._blocks=[dict(indices=np.arange(8),batch=AnalyticBatch(predictor._charts,sources))]
        predictor._ensure_blocks=blocks
        return predictor,sources,builds

    def test_seed_preserves_weighted_KCL_without_accepting_source_or_ROM_states(self):
        predictor,sources,builds=self.make();before=[_source_token(s) for s in sources]
        self.assertEqual(predictor.warmup()["status"],"warmup_ready")
        result=predictor.predict(.5,.05,25.)
        self.assertIsNotNone(result["currents_a"])
        self.assertLess(abs(predictor.weights@result["currents_a"]-.05),1e-9)
        self.assertTrue(result["diagnostics"]["DFN_acceptance_required"])
        self.assertEqual(result["diagnostics"]["accepted_ROM_states"],0)
        self.assertLessEqual(result["diagnostics"]["max_proxy_voltage_spread_v"],2e-5)
        self.assertEqual(before,[_source_token(s) for s in sources]);self.assertEqual(len(builds),8)

    def test_requested_q_and_resistance_are_evaluated_exactly_within_seed_envelope(self):
        predictor,sources,_=self.make();predictor.warmup();before=[_source_token(s) for s in sources]
        result=predictor.predict(.5,.05,capacity_retention=.998,extra_resistance_ohm=.0002)
        self.assertIsNotNone(result["currents_a"])
        seen=predictor._blocks[0]["batch"].seen_inputs
        self.assertTrue(any(np.all(u[:,1]==.998) and np.all(u[:,2]==.0002) for u in seen))
        self.assertEqual(before,[_source_token(s) for s in sources])
        result=predictor.predict(.5,.05,capacity_retention=.98)
        self.assertIsNone(result["currents_a"])
        self.assertEqual(result["diagnostics"]["reason"],"requested_material_jump_outside_predictor_envelope")

    def test_source_clock_rewind_invalidates_future_chart_without_state_reset(self):
        predictor,sources,_=self.make(max_chart_builds_per_call=1)
        for source in sources:source._accepted_solution.t[0]=10.
        predictor.warmup()
        for source in sources:source._accepted_solution.t[0]=5.
        before=[_source_token(s) for s in sources]
        result=predictor.predict(.5,.05)
        self.assertIsNone(result["currents_a"])
        self.assertEqual(result["diagnostics"]["future_anchor_invalidations"],8)
        self.assertEqual(result["diagnostics"]["charts_available"],1)
        self.assertEqual(before,[_source_token(s) for s in sources])

    def test_each_prediction_reprojects_current_true_DFN_memory_not_old_ROM_latents(self):
        predictor,sources,_=self.make();predictor.warmup()
        first=predictor.predict(.5,.05)["currents_a"]
        sources[0]._accepted_solution.all_ys[-1][0,0]+=.005
        before=[_source_token(s) for s in sources]
        second=predictor.predict(.5,.05)["currents_a"]
        self.assertIsNotNone(second)
        self.assertGreater(second[0],first[0]+.001)
        self.assertEqual(before,[_source_token(s) for s in sources])
        self.assertTrue(all(np.array_equal(chart._z,np.zeros(2)) for chart in predictor._charts))

    def test_cold_cache_builds_are_bounded_and_amortized_across_calls(self):
        predictor,sources,builds=self.make(max_chart_builds_per_call=2)
        before=[_source_token(s) for s in sources]
        for expected in (2,4,6):
            result=predictor.predict(.5,.05)
            self.assertIsNone(result["currents_a"])
            self.assertEqual(result["diagnostics"]["charts_available"],expected)
            self.assertEqual(result["diagnostics"]["charts_built"],2)
        self.assertIsNotNone(predictor.predict(.5,.05)["currents_a"])
        self.assertEqual(len(builds),8);self.assertEqual(before,[_source_token(s) for s in sources])

    def test_online_budget_exhaustion_returns_no_seed_and_no_source_change(self):
        predictor,sources,_=self.make(online_budget_seconds=1e-12);predictor.warmup()
        before=[_source_token(s) for s in sources]
        result=predictor.predict(.5,.05)
        self.assertIsNone(result["currents_a"])
        self.assertEqual(result["diagnostics"]["reason"],"online_prediction_budget_exhausted")
        self.assertEqual(before,[_source_token(s) for s in sources])

    def test_invalid_inputs_are_rejected_before_any_chart_build(self):
        predictor,sources,builds=self.make();before=[_source_token(s) for s in sources]
        for kwargs in (dict(dt=float("nan"),target=0.),dict(dt=.5,target=0.,capacity_retention=[1.]),
                       dict(dt=.5,target=0.,initial_currents=[0.]*8,initial_currents_a=[0.]*8)):
            with self.assertRaises(ValueError):predictor.predict(**kwargs)
        self.assertFalse(builds);self.assertEqual(before,[_source_token(s) for s in sources])
        with self.assertRaises(ValueError):ROMCurrentPredictor(sources,[True]*8)

    def test_interior_KCL_projection_uses_exact_unbounded_common_shift(self):
        predictor,_,_=self.make()
        currents=np.array([.1,.15,.2,.25,.3,.35,.4,.45])
        target=2.3
        expected=currents+(target-predictor.weights@currents)/sum(predictor.weights)
        np.testing.assert_array_equal(predictor._project_kcl(currents,target),expected)
        self.assertLess(abs(predictor.weights@expected-target),1e-12)

    def test_budget_keeps_uniform_partial_only_when_it_halves_projected_last_spread(self):
        predictor,sources,_=self.make();predictor.warmup();predictor._ensure_blocks()
        batch=predictor._blocks[0]["batch"];original=batch._mapped;calls=[]
        def mapped(name,y,u):
            if name=="_observer":
                calls.append(1)
                if len(calls)>=3:raise _PredictorBudget()
            return original(name,y,u)
        batch._mapped=mapped
        before=[_source_token(s) for s in sources]
        result=predictor.predict(.5,.05,initial_currents_a=np.array([-1.,-.8,-.6,-.4,.4,.6,.8,1.]))
        self.assertIsNotNone(result["currents_a"])
        self.assertEqual(result["diagnostics"]["initial_seed_basis"],"uniform")
        self.assertEqual(result["diagnostics"]["reason"],"online_budget_use_improved_partial_seed")
        self.assertGreaterEqual(result["diagnostics"]["best_partial_spread_improvement_fraction"],.5)
        np.testing.assert_allclose(result["currents_a"],np.full(8,.05/sum(predictor.weights)),atol=1e-15)
        self.assertEqual(before,[_source_token(s) for s in sources])

    def test_budget_discards_partial_when_no_fifty_percent_improvement_is_demonstrated(self):
        predictor,sources,_=self.make();predictor.warmup();predictor._ensure_blocks()
        batch=predictor._blocks[0]["batch"];original=batch._mapped;calls=[]
        def mapped(name,y,u):
            if name=="_observer":
                calls.append(1)
                if len(calls)>=3:raise _PredictorBudget()
            return original(name,y,u)
        batch._mapped=mapped
        before=[_source_token(s) for s in sources]
        result=predictor.predict(.5,.05,initial_currents_a=np.full(8,.05/sum(predictor.weights)))
        self.assertIsNone(result["currents_a"])
        self.assertEqual(result["diagnostics"]["reason"],"online_prediction_budget_exhausted")
        self.assertEqual(before,[_source_token(s) for s in sources])


if __name__=="__main__":unittest.main()
