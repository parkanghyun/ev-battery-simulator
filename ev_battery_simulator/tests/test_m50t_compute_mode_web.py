"""Single, cycle and fleet requests must use the unified guarded DFN policy."""
import copy
import unittest

from evsim.config import ConfigError
from evsim.config import ROOT,read_config
from evsim.fleet import validate_fleet
from evsim.web_config import from_web, preview


def request(cycles=False):
    p=dict(interface_version=3,driving_mode="general",distance_km=1,speed_kph=40,
           park_time=0,park_unit="minutes",temperature_c=25,initial_soc_pct=60,
           hard_acceleration_count=0,hard_braking_count=0,seed=42)
    if cycles:
        p.update(interface_version=4,lifetime_enabled=True,battery_id="NEW-GUARDED-WEB",
                 cycle_count=1,discharge_stop_mode="distance",lower_soc_pct=20,upper_soc_pct=80,
                 post_charge_rest_minutes=0,charge_kw=7,charger_type="AC")
    return p


class ComputeModeWebTests(unittest.TestCase):
    def test_unchanged_request_contract_uses_unified_model(self):
        p=request();before=copy.deepcopy(p)
        c=from_web(p)
        self.assertEqual(p,before)
        self.assertEqual(c["battery"]["dfn_series_grouping"],"guarded_module3")
        self.assertEqual(preview(p)["battery_model"]["independent_dfn_states"],216)

    def test_every_production_preset_and_preview_has_same_policy(self):
        for name in ("default","hot_highway","m50t_dfn","m50t_fast","m50t_cycles",
                     "m50t_lifetime","m50t_id1_replay","m50t_comparison"):
            with self.subTest(preset=name):
                b=read_config(ROOT/"configs"/(name+".json"))["battery"]
                self.assertEqual((b["dfn_series_grouping"],b["dfn_mesh_profile"],
                                  b["dfn_power_tolerance_relative"]),("guarded_module3","fast",.001))
        m=preview(request())["battery_model"]
        self.assertEqual((m["physical_cells"],m["independent_dfn_states"]),(3456,216))
        self.assertTrue(m["serial_coarsening"])

    def test_fleet_preserves_per_vehicle_mode_and_cycle_boundaries(self):
        p=request(True)
        c=from_web(p)
        self.assertEqual(c["cycling"]["cycle_count"],1)
        self.assertEqual(c["phases"][-1]["stop_soc_pct"],80)
        fleet=dict(kind="fleet_request",schema_version=1,fleet_name="Mode validation",
                   vehicles=[dict(vehicle_id="GUARD-1",name="Test vehicle",enabled=True,request=p)])
        cleaned=validate_fleet(fleet)["vehicles"][0]["request"]
        self.assertEqual(from_web(cleaned)["battery"]["dfn_series_grouping"],"guarded_module3")

    def test_frontend_request_cannot_override_physical_policy(self):
        with self.assertRaises(ConfigError):
            from_web(dict(request(),compute_mode="reference"))


if __name__=="__main__":unittest.main()
