"""Non-DFN bookkeeping tests of guarded series weights, source identity and resume.

The algebraic mock is intentionally independent of the production DFN solve.
It exercises physical sums and atomic state ownership, not electrochemistry.
"""
import copy
import types
import unittest
from unittest.mock import patch

import numpy as np

from echem.engine import StepRejectedError
from echem.m50t_pack import M50TPack


class MockCell:
    def __init__(self,soc,temperature,scale,checkpoint=None):
        self.nominal_capacity_ah=5.*scale
        self._fingerprint=dict(soc=soc,temperature=temperature,capacity_scale=scale)
        self._state=dict(time_s=0.,cell_current_a=0.,voltage_v=3.+soc,
                         temperature_c=temperature,reference_soc=soc)
        self._counters=dict(net_discharge_ah=0.,charge_ah=0.,discharge_ah=0.,throughput_ah=0.,accepted_steps=0)
        if checkpoint is not None:self.restore_runtime(checkpoint)

    @property
    def state(self):return copy.deepcopy(self._state)
    def runtime_snapshot(self):return dict(state=copy.deepcopy(self._state),counters=copy.deepcopy(self._counters))
    def restore_runtime(self,saved):self._state=copy.deepcopy(saved["state"]);self._counters=copy.deepcopy(saved["counters"])
    def checkpoint(self):return self.runtime_snapshot()


class MockTemplate:
    def __init__(self,*args,initial_soc,initial_temperature_c,**kwargs):
        self.soc=initial_soc;self.temperature=initial_temperature_c
    def create_cell(self,capacity_scale,checkpoint=None):
        return MockCell(self.soc,self.temperature,capacity_scale,checkpoint)


def algebraic_step(zone,dt,current,ambient,**kwargs):
    """Every branch carries I/32 and a deterministic cell heat2W."""
    amperes=current/sum(zone.weights)
    for engine in zone.engines:
        engine._state["time_s"]+=dt;engine._state["cell_current_a"]=amperes
        ah=amperes*dt/3600
        engine._counters["net_discharge_ah"]+=ah
        engine._counters["discharge_ah"]+=max(ah,0.)
        engine._counters["charge_ah"]+=max(-ah,0.)
        engine._counters["throughput_ah"]+=abs(ah)
        engine._counters["accepted_steps"]+=1
    zone.time_s+=dt;zone.current_a=current;zone.accepted_steps+=1
    zone.discharge_ah+=max(current,0.)*dt/3600;zone.charge_ah+=max(-current,0.)*dt/3600
    zone._last_currents=np.full(len(zone.engines),amperes)
    return dict(kcl_residual_a=float(zone.weights@zone._last_currents-current),
                common_voltage_residual_v=0.,preview_integrations=len(zone.engines),iterations=1,
                mean_heat_to_boundary_w_by_engine=[2.]*len(zone.engines))


class GuardedPackTests(unittest.TestCase):
    def setUp(self):
        self.config=dict(series=12,parallel=32,modules=1,series_zones=3,
            series_grouping="guarded_module3",parallel_representatives=8,
            initial_soc_pct=60.,initial_soc_spread_pct=2.,initial_temperature_c=25.,
            initial_temperature_spread_c=1.,seed=42,compile_solver=False)
        template=patch("echem.m50t_pack.SharedDFNTemplate",MockTemplate)
        backend=patch("echem.m50t_pack.verify_template_backend",return_value={})
        candidate=patch("echem.m50t_pack.build_calibrated_candidate",return_value=({"Nominal cell capacity [A.h]":5.},{"mock":True}))
        for item in (template,backend,candidate):item.start();self.addCleanup(item.stop)

    def make(self,config=None,checkpoint=None):
        pack=M50TPack(config or self.config,checkpoint=checkpoint,progress=lambda _:None)
        for zone in pack.zones:zone.step_current=types.MethodType(algebraic_step,zone)
        self.addCleanup(pack.close)
        return pack

    def test_full_layout_uses_216_distinct_states_and_nonuniform_explicit_mapping(self):
        pack=self.make(dict(self.config,series=108,modules=9,series_zones=27))
        self.assertEqual(len(pack.engines),216)
        self.assertEqual(len({id(e) for e in pack.engines}),216)
        self.assertIsNone(pack.serial_multiplicity)
        self.assertEqual(pack.zone_serial_multiplicities,[1,1,10]*9)
        self.assertEqual(sum(m["represented_physical_cells"] for m in pack.mapping),3456)
        for zone in pack.zones:self.assertEqual(sum(zone.weights),32)
        self.assertEqual(sorted(g for ids in pack.zone_series_group_ids for g in ids),list(range(1,109)))

    def test_selected_sources_and_soc_draws_match_independent_baseline_exactly(self):
        guarded=self.make()
        independent=self.make(dict(self.config,series_grouping="independent",series_zones=12))
        for zone,mapping in enumerate(guarded.mapping[::8]):
            original=mapping["source_physical_series_group_id"]-1
            for j in range(8):
                selected=zone*8+j;baseline=original*8+j
                self.assertEqual(guarded.initial_representatives[selected],independent.initial_representatives[baseline])
                self.assertEqual(guarded.source_cell_ids[selected],independent.source_cell_ids[baseline])
                self.assertEqual(guarded.engines[selected].state,independent.engines[baseline].state)
        # Unset profile and explicit independent have identical numerical inputs.
        implicit=dict(independent.initial_config);implicit.pop("series_grouping")
        self.assertEqual(self.make(implicit).state,independent.state)

    def test_noncontiguous_voltage_heat_soc_ah_sums_use_physical_weights(self):
        pack=self.make();result=pack.step_current(2.,32.,25.)
        self.assertEqual(len(result["group_voltages_v"]),12)
        expected_voltage=0.
        for zone,ids in zip(pack.zones,pack.zone_series_group_ids):
            voltage=zone.state["pack_voltage_v"];expected_voltage+=len(ids)*voltage
            for physical in ids:self.assertEqual(result["group_voltages_v"][physical-1],voltage)
            self.assertAlmostEqual(zone.weights@zone._last_currents,32.,places=12)
        self.assertAlmostEqual(result["pack_voltage_v"],expected_voltage,places=12)
        self.assertAlmostEqual(result["modules"][0]["module_total_voltage_v"],expected_voltage,places=12)
        self.assertAlmostEqual(result["mean_heat_to_boundary_w_total"],2.*12*32,places=12)
        weights=np.array([c["represented_physical_cells"] for c in result["cells"]])
        self.assertAlmostEqual(result["soc_reference_pct"],weights@np.array([c["soc_pct"] for c in result["cells"]])/384)
        self.assertAlmostEqual(pack.discharge_ah,32.*2/3600,places=12)
        self.assertAlmostEqual(pack.efc,pack.discharge_ah/(2*160),places=12)

    def test_checkpoint_mode_guard_and_same_mode_resume_with_new_ui_initial_soc(self):
        pack=self.make();pack.step_current(1.,32.,25.);saved=pack.checkpoint()
        restored=self.make(dict(self.config,initial_soc_pct=80.),saved)
        self.assertEqual(pack.state,restored.state)
        self.assertEqual(pack.step_current(1.,-16.,25.),restored.step_current(1.,-16.,25.))
        with self.assertRaisesRegex(ValueError,"not this M50T"):
            self.make(dict(self.config,series_grouping="independent",series_zones=12),saved)

    def test_failure_after_prior_guard_commits_restores_complete_pack(self):
        pack=self.make();before=pack.checkpoint()
        def fail(*args,**kwargs):raise StepRejectedError("injected last medoid failure")
        pack.zones[-1].step_current=fail
        with self.assertRaisesRegex(StepRejectedError,"last medoid"):
            pack.step_current(2.,32.,25.)
        self.assertEqual(pack.checkpoint(),before)

    def test_invalid_guard_layout_fails_before_constructing_any_engine(self):
        for changes in (dict(series=24),dict(series_zones=12),dict(series_grouping=True)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.make(dict(self.config,**changes))


if __name__=="__main__":unittest.main()
