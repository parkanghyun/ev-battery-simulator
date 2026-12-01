from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from evsim.config import ROOT,ConfigError
from evsim.route import RouteProfile
from evsim.web_config import from_web,preview
from evsim.simulator import run_simulation
from compare_driving import compare


def payload():
    return dict(interface_version=2,drive_profile="custom",drive_time=30,drive_time_unit="minutes",
        rest_time=2,rest_time_unit="hours",charge_time=30,charge_time_unit="minutes",
        charger_type="DC",charge_kw=50,ambient_c=25,initial_soc_pct=60,sample_period_s=5,
        seed=42,sensor_noise=False,park_power_w=20,compare_driving=True,segments=[
            dict(target_speed_kph=60,distance_km=3,acceleration_style="hard",
                 braking_style="hard",stop_duration_s=30,grade_pct=0)])


class RoutePlanningTests(unittest.TestCase):
    def test_minutes_hours_and_parked_load(self):
        c=from_web(payload())
        self.assertEqual(c["phases"][1]["duration_s"],7200)
        self.assertEqual(c["phases"][2]["duration_s"],1800)
        self.assertEqual(c["phases"][1]["park_power_w"],20)
        self.assertEqual(c["phases"][0]["sample_period_s"],1)
        p=payload();p["rest_time"]=24
        with self.assertRaises(ConfigError):
            from_web(p)

    def test_distance_includes_acceleration_braking_and_stops(self):
        p=payload()
        p["segments"]*=2
        c=from_web(p)
        route=RouteProfile(c["phases"][0]["drive_plan"],c["vehicle"])
        distance=sum((a[1]+b[1])/2*(b[0]-a[0])/3600 for a,b in zip(route.rows,route.rows[1:]))
        self.assertAlmostEqual(distance,6,places=9)
        self.assertEqual(route.rows[0][1],0)
        self.assertEqual(route.rows[-1][1],0)
        self.assertEqual(max(r[1] for r in route.rows),60)
        self.assertTrue(all(b[0]>a[0] for a,b in zip(route.rows,route.rows[1:])))
        self.assertEqual(preview(p)["distance_km"],6)

    def test_impossible_short_distance_does_not_silently_change_target_speed(self):
        p=payload();p["segments"][0].update(target_speed_kph=160,distance_km=.05)
        with self.assertRaisesRegex(ConfigError,"최소"):
            from_web(p)

    def test_planned_acceleration_respects_reference_power_envelope(self):
        from evsim.route import driving_dynamics
        from evsim.vehicle import drive_demand
        p=payload();p["segments"][0].update(target_speed_kph=120,distance_km=10)
        c=from_web(p);route=RouteProfile(c["phases"][0]["drive_plan"],c["vehicle"])
        cap=driving_dynamics()["planning_battery_power_limit_kw"]*1000
        for a,b in zip(route.rows,route.rows[1:]):
            if b[1]>a[1]:
                power=drive_demand(c["vehicle"],a[1],b[1],0,b[0]-a[0])["requested_battery_power_w"]
                self.assertLessEqual(power,cap+1e-5)


class StateComparisonTests(unittest.TestCase):
    def test_same_distance_initial_state_and_real_solver_changes_current_load(self):
        c=from_web(payload())
        c["battery"]["modules"]=1
        c["phases"]=c["phases"][:1]
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as tmp:
            output=Path(tmp)/"comparison"
            manifest=compare(c,output,progress=lambda *_:None)
            self.assertEqual(manifest["status"],"completed")
            a,b=manifest["baseline"],manifest["requested"]
            self.assertAlmostEqual(a["distance_km"],3,places=8)
            self.assertAlmostEqual(b["distance_km"],3,places=8)
            self.assertGreater(b["peak_discharge_a"],a["peak_discharge_a"]*2)
            self.assertGreater(b["cell_i2t_a2s"],a["cell_i2t_a2s"])
            self.assertFalse(manifest["soh_loss_modelled"])
            import pandas as pd
            for name in ["baseline","requested"]:
                d=pd.read_csv(output/name/"private/diagnostics/obd_timeseries.csv")
                self.assertEqual(d.soc_bms_pct.iloc[0],60)
                self.assertEqual(set(d.soh_bms_pct),{100})
            self.assertTrue((output/"private/diagnostics/comparison.csv").exists())
            self.assertEqual(manifest["columns"],6)
            public=pd.read_csv(output/"team_data/raw_input.csv")
            self.assertEqual(list(public),["vehicle_id","cycle_id","timestamp_s","voltage_v","current_a","temperature_c"])
            self.assertEqual(set(public.vehicle_id),{"baseline","requested"})

    def test_high_soc_braking_goes_to_friction_when_regen_cannot_enter_pack(self):
        p=payload();p.update(initial_soc_pct=90,rest_time=0,charge_time=0)
        p["segments"][0].update(target_speed_kph=40,distance_km=.5,stop_duration_s=0)
        c=from_web(p);c["battery"]["modules"]=1
        r=run_simulation(c,progress=lambda *_:None)
        braking=[e for e in r["drive_events"] if e["driving_event"]=="braking"]
        self.assertEqual(r["status"],"completed")
        self.assertTrue(any(e["power_limited"] and e["friction_brake_power_kw"]>0 for e in braking))
        self.assertTrue(all(e["pack_current_a"]>=0 for e in braking))


if __name__=="__main__":
    unittest.main()
