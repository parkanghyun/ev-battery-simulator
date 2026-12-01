"""Actual DFN voltage constraints must accept one coherent physical interval."""
from copy import deepcopy
import unittest
import numpy as np
from evsim.config import ROOT,read_config
from evsim.battery import create_pack,SimulationLimit


class DFNPredictiveVoltageTests(unittest.TestCase):
    def pack(self):
        c=read_config(ROOT/'configs/id3_dfn.json')
        c['battery'].update(series_groups=2,parallel_cells=2,modules=1,
                            initial_soc_pct=90,initial_temperature_c=20)
        p=create_pack(c,progress=lambda _:None);p.set_mode('drive');return p

    def test_limited_charge_obeys_each_cell_bound_and_advances_once(self):
        p=self.pack();before=p.checkpoint()
        command=p.step_power(2,-1000,20,-300,420,voltage_ceiling_v=4.12)
        self.assertTrue(command['voltage_limited'])
        self.assertTrue(command['power_limited'])
        self.assertLess(command['current_a'],0)
        self.assertLessEqual(max(c['voltage_v'] for c in p.state['cells']),4.1200001)
        self.assertEqual(p.state['time_s'],2)
        self.assertEqual(command['accepted_power_w'],command['actual_power_w'])
        for engine in p.inner.engines:self.assertEqual(engine.state['counters']['accepted_steps'],1)
        expected=-command['current_a']*2/3600
        self.assertAlmostEqual(p.inner.charge_ah,expected,places=10)
        self.assertEqual(before['dfn']['time_s'],0)
        self.assertLess(abs(p.last_thermal_balance['energy_residual_j']),1e-6)

    def test_unlimited_target_retains_integrated_power_and_KCL(self):
        p=self.pack();q=p.step_power(1,-100,20,-300,420,voltage_ceiling_v=4.2)
        self.assertFalse(q['voltage_limited'])
        self.assertAlmostEqual(q['actual_power_w'],-100,delta=.001)
        cells=p.state['cells']
        for group in range(2):self.assertAlmostEqual(sum(c['current_a'] for c in cells[group*2:group*2+2]),q['current_a'],places=8)

    def test_infeasible_zero_current_voltage_rolls_back_whole_pack(self):
        p=self.pack();before=p.checkpoint()
        with self.assertRaises(SimulationLimit):p.step_power(2,-1000,20,-300,420,voltage_ceiling_v=3.9)
        self.assertEqual(p.checkpoint(),before)

    def test_invalid_voltage_bound_cannot_advance_state(self):
        p=self.pack();before=p.checkpoint()
        for value in (True,'4.2',float('nan'),4.21,3.7):
            with self.subTest(value=value),self.assertRaises(ValueError):
                p.step_power(1,-100,20,voltage_ceiling_v=value)
            self.assertEqual(p.checkpoint(),before)


if __name__=='__main__':unittest.main()
