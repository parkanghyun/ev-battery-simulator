"""Physical power tracking, constrained regen, and fixed-origin trial audits."""
import copy
import unittest
from unittest.mock import patch
import numpy as np

from evsim.config import ROOT,read_config
from evsim.battery import SimulationLimit
from evsim.cell_pack import CellResolvedPack
from evsim.operating import cooling_power


def build(temperature=25):
    c=read_config(ROOT/"configs/id3_realistic.json")
    c["battery"]["initial_temperature_c"]=temperature
    return CellResolvedPack(c,lambda *_:None)


def native_mean_power(pack):
    """Use PyBaMM's symbolic variable, independently of numeric output lookup."""
    sol=pack.sim.solution
    voltage=np.asarray(sol["Pack voltage [V]"].entries).reshape(-1)
    return float(pack.current_a*np.trapezoid(voltage,sol.t)/(sol.t[-1]-sol.t[0]))


class IntervalPowerControlTests(unittest.TestCase):
    def test_positive_negative_and_standby_power_at_three_temperatures(self):
        for temperature in (0,25,45):
            pack=build(temperature)
            for target in (20000,100000,-30000,24.1666666667):
                with self.subTest(temperature=temperature,target=target):
                    t0=float(pack.sim.solution.t[-1])
                    diagnostic=pack.step_power(1,target,temperature,-200,420)
                    measured=native_mean_power(pack)
                    tolerance=max(2e-4,abs(target)*1.01e-6)
                    self.assertLess(abs(measured-target),tolerance)
                    self.assertAlmostEqual(measured,diagnostic["actual_power_w"],places=7)
                    self.assertFalse(diagnostic["power_limited"])
                    self.assertEqual(diagnostic["accepted_power_w"],target)
                    self.assertLessEqual(diagnostic["iterations"],5)
                    self.assertAlmostEqual(pack.sim.solution.t[-1]-t0,1,places=10)

    def test_trials_advance_physical_state_once_and_preserve_charge(self):
        pack=build(35)
        reference=build(35)
        initial_soc=np.asarray(pack.sim.solution.y)[pack._slices["soc"],-1].copy()
        diagnostic=pack.step_power(2,100000,35,-200,420)
        reference.step(2,diagnostic["current_a"],35)
        self.assertGreater(diagnostic["iterations"],1)
        np.testing.assert_allclose(np.asarray(pack.sim.solution.y)[:,-1],
            np.asarray(reference.sim.solution.y)[:,-1],rtol=1e-8,atol=1e-8)
        final_soc=np.asarray(pack.sim.solution.y)[pack._slices["soc"],-1]
        withdrawn=float(np.sum((initial_soc-final_soc)*pack.capacities_ah))
        expected=pack.series*pack.current_a*2/3600
        self.assertAlmostEqual(withdrawn,expected,places=7)
        self.assertAlmostEqual(pack.mean_voltage_v*pack.current_a,
                               diagnostic["actual_power_w"],places=8)

    def test_regen_current_limit_is_explicit_and_uses_actual_integrated_power(self):
        pack=build()
        diagnostic=pack.step_power(1,-30000,25,-5,420)
        self.assertTrue(diagnostic["power_limited"])
        self.assertEqual(pack.current_a,-5)
        self.assertAlmostEqual(diagnostic["accepted_power_w"],native_mean_power(pack),places=7)
        self.assertEqual(diagnostic["power_error_w"],0)
        self.assertAlmostEqual(diagnostic["unserved_regen_power_w"],
            diagnostic["actual_power_w"]+30000,places=8)
        self.assertGreater(diagnostic["unserved_regen_power_w"],27000)
        self.assertGreater(pack.state["physical_cell_soc_min_pct"],
                           pack.initial_soc.min()*100)

    def test_zero_allowed_charge_still_advances_a_real_resting_interval(self):
        pack=build(-5)
        start=float(pack.sim.solution.t[-1])
        diagnostic=pack.step_power(1,-50000,-5,0,420)
        self.assertTrue(diagnostic["power_limited"])
        self.assertEqual(pack.current_a,0)
        self.assertEqual(diagnostic["actual_power_w"],0)
        self.assertEqual(diagnostic["unserved_regen_power_w"],50000)
        self.assertAlmostEqual(pack.sim.solution.t[-1]-start,1,places=10)

    def test_infeasible_discharge_rejects_interval_without_committing_state(self):
        pack=build(35)
        pack.step_power(1,5000,35,-200,420)
        start=pack.sim.solution
        current,voltage,state,command=pack.current_a,pack.mean_voltage_v,pack.state,pack.last_cooling_command
        with self.assertRaisesRegex(SimulationLimit,"Discharge current limit"):
            pack.step_power(1,10000,35,-200,1)
        self.assertIs(pack.sim.solution,start)
        self.assertEqual(pack.current_a,current)
        self.assertEqual(pack.mean_voltage_v,voltage)
        self.assertIs(pack.state,state)
        self.assertIs(pack.last_cooling_command,command)

    def test_cooling_command_is_frozen_once_for_all_electrical_trials(self):
        pack=build(35)
        expected=cooling_power("drive",pack.state,pack.full_config)
        with patch("evsim.operating.cooling_power",wraps=cooling_power) as helper:
            diagnostic=pack.step_power(1,100000,35,-200,420)
        self.assertGreater(diagnostic["iterations"],1)
        self.assertEqual(helper.call_count,1)
        self.assertEqual(pack.last_cooling_command,expected)
        self.assertGreater(expected["pack_heat_rejection_w"],0)
        self.assertAlmostEqual(expected["pack_heat_rejection_w"],
            expected["cop"]*expected["cooling_electric_power_w"],places=9)
        pack.set_mode("rest")
        pack.step_power(30,24.1666666667,35,-200,420)
        self.assertEqual(pack.last_cooling_command["pack_heat_rejection_w"],0)
        self.assertEqual(pack.last_cooling_command["cooling_electric_power_w"],0)


if __name__=="__main__":
    unittest.main()
