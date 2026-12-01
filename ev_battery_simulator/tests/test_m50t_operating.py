"""Operating limits and conservative transfer of pack-total thermal hardware."""
import json
import unittest
from evsim.config import ROOT,read_config
from evsim.operating import cooling_power,regen_charge_policy,regen_charge_limit


class M50TOperatingTests(unittest.TestCase):
    def setUp(self):
        self.c=read_config(ROOT/"configs/m50t_dfn.json")

    def test_pack_hardware_totals_are_not_multiplied_by_increased_cell_count(self):
        th=json.loads((ROOT/"calibration/m50t_virtual_pack_thermal.json").read_text(encoding="utf-8"))
        for name,total in th["transferred_pack_hardware_totals"].items():
            self.assertAlmostEqual(th[name]*3456,total)
        state=dict(jig_temperatures_c=[40.]*9,represented_cells=[384]*9,thermal_parameters=th)
        cmd=cooling_power("drive",state,self.c)
        self.assertAlmostEqual(cmd["pack_heat_rejection_w"],5400.)
        self.assertAlmostEqual(cmd["cooling_electric_power_w"]*cmd["cop"],5400.)
        self.assertEqual(cooling_power("rest",state,self.c)["pack_heat_rejection_w"],0.)

    def test_drive_recovery_is_not_cut_at_external_85_percent_target(self):
        p=regen_charge_policy(self.c)
        value=regen_charge_limit(self.c,25.,90.,4.05,mode="drive",policy=p)
        self.assertGreater(value["current_limit_a"],0.)
        self.assertEqual(value["predictive_voltage_ceiling_v"],4.18)
        self.assertTrue(value["voltage_constraint_required"])
        self.assertEqual(regen_charge_limit(self.c,25.,100.,4.18,mode="drive",policy=p)["current_limit_a"],0.)

    def test_coldest_and_hottest_representatives_both_limit_charge(self):
        p=regen_charge_policy(self.c)
        for mode in ("drive","charge"):
            self.assertEqual(regen_charge_limit(self.c,-1.,50.,3.8,mode=mode,policy=p)["current_limit_a"],0.)
            self.assertEqual(regen_charge_limit(self.c,35.,50.,3.8,mode=mode,policy=p,
                                               highest_temperature_c=46.)["current_limit_a"],0.)
        self.assertGreater(regen_charge_limit(self.c,25.,50.,3.8,mode="charge",policy=p)["current_limit_a"],0.)


if __name__=="__main__":unittest.main()
