"""Existing pack API must retain independent cells and thermal/power behavior."""
from copy import deepcopy
import unittest
import numpy as np

from evsim.battery import create_pack, SimulationLimit
from evsim.config import read_config
from evsim.operating import cooling_power


class DFNAdapterTests(unittest.TestCase):
    def config(self, temperature=35):
        c=read_config("configs/id3_dfn.json")
        c["battery"].update(series_groups=2,parallel_cells=2,modules=1,initial_temperature_c=temperature)
        c["lifetime"]={"enabled":True,"battery_id":"dfn_adapter_test","repeat_days":1}
        return c

    def test_cooling_module_node_energy_and_observation_current_are_retained(self):
        c=self.config();p=create_pack(c,progress=lambda _:None);p.set_mode("drive")
        before=p.checkpoint();command=cooling_power("drive",p.state,c)
        value=p.step_power(2,300,35)
        self.assertEqual(p.last_cooling_command,command)
        self.assertGreater(command["pack_heat_rejection_w"],0)
        self.assertAlmostEqual(command["pack_heat_rejection_w"]/command["cop"],command["cooling_electric_power_w"])
        self.assertLess(p.jig[0],35)
        self.assertAlmostEqual(p.last_thermal_balance["energy_residual_j"],0,places=9)
        self.assertAlmostEqual(p.inner.discharge_ah,value["current_a"]*2/3600,places=12)
        self.assertAlmostEqual(value["actual_power_w"],300,delta=.0003)
        self.assertEqual(len({id(e._accepted_solution) for e in p.inner.engines}),4)
        self.assertEqual(len({id(e.simulation.built_model) for e in p.inner.engines}),1)
        r=create_pack(c,checkpoint=p.checkpoint(),progress=lambda _:None)
        self.assertAlmostEqual(r.state["pack_voltage_v"],p.state["pack_voltage_v"],places=10)
        np.testing.assert_array_equal(r.jig,p.jig)
        self.assertEqual(r.inner.discharge_ah,p.inner.discharge_ah)

    def test_infeasible_drive_rolls_back_all_cells_jig_counters_and_aging(self):
        p=create_pack(self.config(),progress=lambda _:None);p.set_mode("drive")
        before=deepcopy(p.checkpoint())
        with self.assertRaises(SimulationLimit):
            p.step_power(2,1000,35,max_current_a=.01)
        self.assertEqual(before,p.checkpoint())

    def test_saved_initial_state_is_not_reset_by_new_session_temperature_or_soc(self):
        c=self.config(20);p=create_pack(c,progress=lambda _:None)
        p.step(1,5,20);saved=p.checkpoint()
        changed=deepcopy(c);changed["battery"].update(initial_soc_pct=40,initial_temperature_c=35)
        r=create_pack(changed,checkpoint=saved,progress=lambda _:None)
        self.assertEqual(r.inner.time_s,p.inner.time_s)
        self.assertAlmostEqual(r.state["pack_voltage_v"],p.state["pack_voltage_v"],places=10)
        r.step(1,5,35)
        self.assertFalse(r.aging_diagnostics["aging_in_domain"])
        r.step(1,5,20)
        self.assertTrue(r.aging_diagnostics["aging_in_domain"])


if __name__=="__main__":unittest.main()
