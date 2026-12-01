"""Actual 216-cell cycle endpoints, identity, completion and export checks."""
import os
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evsim.config import ROOT, read_config
from evsim.data_drive import DataDriveProfile
from evsim.export import export_run
from evsim.history import HistoryStore
from evsim.simulator import run_simulation


def base_config(battery_id, initial_soc=60.0):
    c = read_config(ROOT/"configs/id3_realistic.json")
    c["battery"]["cell_variation_enabled"] = True
    c["battery"]["initial_soc_pct"] = initial_soc
    c["battery"]["initial_temperature_c"] = 25
    c["battery"]["charge_target_soc_pct"] = 60
    c["sensors"]["enabled"] = False
    c["lifetime"] = dict(enabled=True, battery_id=battery_id, repeat_days=1)
    c["cycling"] = dict(cycle_count=1, discharge_stop_mode="soc",
        upper_soc_pct=60, lower_soc_pct=59, post_charge_rest_s=0,
        max_stage_duration_s=3000)
    c["cycle_context"] = dict(cycle_id=1, cycle_stage="discharge",
        complete_cycle_on_success=False)
    return c


def drive_phase(c, distance=.05, *, target=None, duration=None):
    spec = dict(mode="general", distance_km=distance, max_speed_kph=20 if distance < .125 else 40,
        hard_acceleration_count=0, hard_braking_count=0)
    profile = DataDriveProfile(spec, c["vehicle"], c["seed"])
    phase = dict(name="cycle_drive", mode="drive", ambient_temperature_c=25,
        duration_s=profile.duration_s if duration is None else duration,
        data_drive=spec, sample_period_s=1, cycle_stage="discharge")
    if target is not None:
        phase.update(stop_soc_pct=target, stop_when="below", repeat_profile=True)
    return phase, profile


def charge_phase(*, duration=3000, temperature=25):
    return dict(name="cycle_charge", mode="charge", duration_s=duration,
        ambient_temperature_c=temperature, charger_type="DC",
        charger_power_kw=60, charger_efficiency=.96, sample_period_s=30,
        cycle_stage="charge", stop_when="above", stop_soc_pct=60)


class CyclePhysicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent,
                                    prefix=".cycle_physical_")
        cls.base = Path(cls.tmp.name)
        cls.db = cls.base/"history.sqlite3"

        repeated = base_config("repeated")
        drive, cls.profile = drive_phase(repeated, target=59.8, duration=3000)
        repeated["phases"] = [drive]
        cls.repeated = run_simulation(repeated, lambda *_: None, history_db=cls.db)

        charge = base_config("charge_endpoint", initial_soc=59.9)
        charge["cycle_context"].update(cycle_id=0, cycle_stage="conditioning")
        charge["phases"] = [dict(charge_phase(), cycle_stage="conditioning")]
        cls.charged = run_simulation(charge, lambda *_: None, history_db=cls.db)

        full = base_config("complete_cycle")
        full["cycling"]["discharge_stop_mode"] = "distance"
        full["cycle_context"]["complete_cycle_on_success"] = True
        phase, _ = drive_phase(full, distance=1)
        full["phases"] = [phase, charge_phase()]
        cls.full = run_simulation(full, lambda *_: None, history_db=cls.db)
        cls.full_output = export_run(cls.full, cls.base/"full_export")

        resumed = copy.deepcopy(full)
        resumed["cycle_context"]["cycle_id"] = 2
        phase, _ = drive_phase(resumed, target=59, duration=1)
        resumed["phases"] = [phase, charge_phase()]
        cls.resumed_failed = run_simulation(resumed, lambda *_: None, history_db=cls.db)

        tiny = base_config("tiny_distance")
        tiny["cycling"]["discharge_stop_mode"] = "distance"
        tiny["cycle_context"]["complete_cycle_on_success"] = True
        phase, _ = drive_phase(tiny, distance=.05)
        charging = charge_phase()
        charging["charger_power_kw"] = 7
        tiny["phases"] = [phase, charging]
        cls.tiny = run_simulation(tiny, lambda *_: None, history_db=cls.db)

        failed = base_config("time_limited")
        failed["cycle_context"]["complete_cycle_on_success"] = True
        phase, _ = drive_phase(failed, target=59, duration=1)
        failed["phases"] = [phase, charge_phase()]
        cls.failed = run_simulation(failed, lambda *_: None, history_db=cls.db)

        cold = base_config("cold_charge", initial_soc=59)
        cold["battery"]["initial_temperature_c"] = -5
        cold["cycle_context"]["complete_cycle_on_success"] = True
        cold["phases"] = [charge_phase(duration=10, temperature=-5)]
        cls.cold = run_simulation(cold, lambda *_: None, history_db=cls.db)

    @classmethod
    def tearDownClass(cls):
        assert cls.base.resolve().is_relative_to(Path(__file__).resolve().parent)
        cls.tmp.cleanup()

    def test_repeated_pattern_reaches_soc_endpoint_without_running_safety_duration(self):
        r = self.repeated
        self.assertEqual(r["status"], "completed")
        self.assertLess(r["duration_s"], 3000)
        self.assertGreater(r["duration_s"], self.profile.duration_s)
        endpoint = r["phase_terminations"][-1]
        self.assertEqual(endpoint["reason"], "soc_target")
        self.assertTrue(endpoint["target_reached"])
        self.assertLessEqual(endpoint["soc_bms_pct"], 59.85+1e-7)
        self.assertGreater(endpoint["soc_bms_pct"], 59.75)
        self.assertGreater(r["observations"][-1]["odometer_km"], .05)

    def test_repeated_pattern_time_distance_and_current_are_continuous(self):
        rows = self.repeated["observations"]
        self.assertTrue(all(b["timestamp_s"] > a["timestamp_s"]
                            for a,b in zip(rows,rows[1:])))
        self.assertTrue(all(b["odometer_km"] >= a["odometer_km"]
                            for a,b in zip(rows,rows[1:])))
        self.assertTrue(all(row["cycle_id"] == 1 and row["cycle_stage"] == "discharge"
                            for row in rows))
        self.assertGreater(rows[-1]["cumulative_discharge_ah"], 0)
        self.assertEqual(self.repeated["lifetime"]["completed_cycles"], 0)

    def test_charging_stops_at_observed_soc_and_conditioning_never_counts(self):
        r = self.charged
        self.assertEqual(r["status"], "completed")
        self.assertLess(r["duration_s"], 3000)
        self.assertGreater(r["duration_s"], 0)
        endpoint = r["phase_terminations"][-1]
        self.assertTrue(endpoint["target_reached"])
        self.assertGreaterEqual(endpoint["soc_bms_pct"], 59.95-1e-7)
        self.assertLessEqual(endpoint["soc_bms_pct"], 60.05)
        self.assertGreater(r["observations"][-1]["cumulative_charge_ah"], 0)
        self.assertFalse(r["cycle_completed"])
        self.assertEqual(r["lifetime"]["completed_cycles"], 0)

    def test_cycle_requires_real_drive_and_recharge_before_increment(self):
        r = self.full
        self.assertEqual(r["status"], "completed")
        self.assertTrue(r["cycle_completed"])
        self.assertEqual(r["lifetime"]["completed_cycles"], 1)
        self.assertEqual([p["cycle_stage"] for p in r["phase_terminations"]],
                         ["discharge","charge"])
        snapshot = HistoryStore(self.db).get_battery("complete_cycle")["snapshot"]
        self.assertEqual(snapshot["completed_cycles"], 1)
        self.assertEqual(snapshot["last_cycle_id"], 2)

    def test_short_distance_is_a_partial_cycle_and_recharges_even_with_small_soc_gap(self):
        r = self.tiny
        self.assertEqual(r["status"], "completed")
        self.assertTrue(r["cycle_completed"])
        self.assertEqual(r["lifetime"]["completed_cycles"], 1)
        self.assertLess(r["lifetime"]["total_efc"], .1)
        charge = r["phase_terminations"][-1]
        self.assertGreater(charge["charge_ah"], 0)
        self.assertTrue(charge["target_reached"])

    def test_incomplete_following_attempt_preserves_completed_count_and_continues_soc(self):
        r = self.resumed_failed
        self.assertEqual(r["status"], "stopped_at_limit")
        self.assertFalse(r["cycle_completed"])
        self.assertEqual(r["lifetime"]["completed_cycles"], 1)
        self.assertEqual(r["lifetime"]["last_cycle_id"], 2)
        self.assertAlmostEqual(r["observations"][0]["timestamp_s"],
                               self.full["observations"][-1]["timestamp_s"])
        self.assertAlmostEqual(r["observations"][0]["soc_bms_pct"],
                               self.full["observations"][-1]["soc_bms_pct"], places=8)

    def test_safety_timeout_keeps_partial_cycle_out_of_completed_count(self):
        r = self.failed
        self.assertEqual(r["status"], "stopped_at_limit")
        self.assertFalse(r["cycle_completed"])
        self.assertEqual(r["lifetime"]["completed_cycles"], 0)
        self.assertEqual(len(r["phase_terminations"]), 1)
        endpoint = r["phase_terminations"][0]
        self.assertEqual(endpoint["reason"], "time_limit")
        self.assertFalse(endpoint["target_reached"])
        self.assertLess(r["observations"][-1]["soc_bms_pct"], 60)
        self.assertGreater(r["observations"][-1]["soc_bms_pct"], 59.9)

    def test_cold_charge_is_incomplete_and_does_not_invent_charge_or_completion(self):
        r = self.cold
        self.assertEqual(r["status"], "stopped_at_limit")
        self.assertEqual(r["lifetime"]["completed_cycles"], 0)
        self.assertFalse(r["cycle_completed"])
        self.assertAlmostEqual(r["observations"][-1]["cumulative_charge_ah"], 0)

    def test_held_current_intervals_reproduce_observed_ah_without_boundary_bias(self):
        for result in (self.full, self.tiny, self.resumed_failed):
            rows=result["observations"]
            self.assertEqual(rows[0]["interval_s"],0)
            discharge=sum(max(0,row["pack_current_a"])*row["interval_s"]
                          for row in rows)/3600
            charge=sum(max(0,-row["pack_current_a"])*row["interval_s"]
                       for row in rows)/3600
            self.assertAlmostEqual(discharge,
                rows[-1]["cumulative_discharge_ah"]-rows[0]["cumulative_discharge_ah"],places=9)
            self.assertAlmostEqual(charge,
                rows[-1]["cumulative_charge_ah"]-rows[0]["cumulative_charge_ah"],places=9)

    def test_public_csvs_preserve_cycle_identity_without_feature_or_truth_leakage(self):
        with (self.full_output/"team_data/obd_timeseries.csv").open(
                encoding="utf-8-sig", newline="") as f:
            reader=csv.DictReader(f)
            fields=reader.fieldnames
            rows=list(reader)
        self.assertIn("cycle_id", fields)
        self.assertIn("cycle_stage", fields)
        self.assertEqual(len(fields),152)
        self.assertIn("interval_s",fields)
        self.assertEqual({row["cycle_id"] for row in rows},{"1"})
        self.assertEqual({row["cycle_stage"] for row in rows},{"discharge","charge"})
        self.assertFalse(any("true" in name or "rul" in name for name in fields))
        with (self.full_output/"team_data/cell_vit.csv").open(
                encoding="utf-8-sig", newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),len(self.full["observations"])*216)
        self.assertEqual({row["cycle_id"] for row in rows},{"1"})
        self.assertEqual({row["cycle_stage"] for row in rows},{"discharge","charge"})
        contract=json.loads((self.full_output/"team_data/model_contract.json").read_text())
        self.assertFalse(contract["rul_label"]["available"])


if __name__ == "__main__":
    unittest.main()
