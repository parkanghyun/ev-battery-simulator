"""Actual DFN through the preserved legacy controller and history ledger.

The small low-power 2S2P rig tests the integration contract, not EV range or
full-pack performance. Real vehicle conditions remain in the unchanged UI.
"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from evsim.config import ROOT, read_config, validate_config
from evsim.history import HistoryStore
from evsim.simulator import run_simulation


class DFNFlowIntegrationTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".test_tmp").mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=ROOT/".test_tmp", prefix="dfn_flow_")
        self.folder = Path(self.temp.name)
        self.db = self.folder / "history.sqlite3"
        self.profile = self.folder / "low_power.csv"
        self.profile.write_text("time_s,speed_kph,grade_pct\n0,0,0\n1,0.5,0\n2,0.5,0\n3,0,0\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def config(self):
        c = read_config(ROOT/"configs/cycles_dfn.json")
        c["battery"].update(series_groups=2, parallel_cells=2, modules=1,
                            initial_soc_pct=60, initial_temperature_c=20, charge_target_soc_pct=60,
                            dfn_resolution="full")
        c["vehicle"]["auxiliary_power_w"] = 0
        if "power_model" in c["vehicle"]:
            c["vehicle"]["power_model"]["non_drive_auxiliary_power_w"]=0
        c["vehicle"]["mass_kg"] = 500
        c["lifetime"]["battery_id"] = "same_virtual_car"
        c["cycling"].update(cycle_count=1, discharge_stop_mode="distance", upper_soc_pct=60,
                            lower_soc_pct=20, post_charge_rest_s=0, max_stage_duration_s=600)
        c["cycle_context"] = {"cycle_id":1, "cycle_stage":"discharge", "complete_cycle_on_success":True}
        c["phases"] = [dict(name="drive", mode="drive", duration_s=3,
                            ambient_temperature_c=20, profile_csv=str(self.profile),
                            profile_time_mode="original", cycle_stage="discharge"),
                        dict(name="charge", mode="charge", duration_s=600,
                            ambient_temperature_c=20, charger_type="AC", charger_power_kw=.1,
                            charger_efficiency=.93, sample_period_s=30,
                            stop_soc_pct=60,stop_when="above",cycle_stage="charge")]
        return validate_config(c)

    def test_same_battery_changes_conditions_without_resetting_dfn_or_counters(self):
        c = self.config()
        first = run_simulation(c, progress=lambda _:None, history_db=self.db)
        self.assertEqual(first["status"], "completed")
        self.assertTrue(first["cycle_completed"])
        self.assertEqual(first["final_checkpoint"]["completed_cycles"], 1)
        self.assertGreater(first["observations"][-1]["cumulative_charge_ah"], 0)
        second_config = deepcopy(c)
        second_config["battery"]["initial_soc_pct"] = 70  # Must not reset an existing battery.
        second_config["battery"]["initial_temperature_c"] = 25
        second_config["cycle_context"]["cycle_id"] = 2
        for phase in second_config["phases"]:
            phase["ambient_temperature_c"] = 21
        second = run_simulation(second_config, progress=lambda _:None, history_db=self.db)
        self.assertEqual(second["status"], "completed")
        self.assertEqual(second["final_checkpoint"]["completed_cycles"], 2)
        before, after = first["observations"][-1], second["observations"][0]
        self.assertAlmostEqual(before["soc_bms_pct"], after["soc_bms_pct"], places=10)
        self.assertEqual(before["timestamp_s"], after["timestamp_s"])
        self.assertEqual(before["cumulative_discharge_ah"], after["cumulative_discharge_ah"])
        self.assertEqual(first["lifetime"]["origin_pack_id"], second["lifetime"]["origin_pack_id"])
        self.assertGreater(second["observations"][-1]["odometer_km"], before["odometer_km"])
        self.assertIn("DFN", str(second.get("dfn_provenance")))
        saved = HistoryStore(self.db).get_battery("same_virtual_car")
        self.assertEqual(saved["snapshot"]["completed_cycles"], 2)

    def test_incomplete_cycle_does_not_increment_completed_count(self):
        c = self.config()
        c["phases"][1].update(duration_s=1, stop_soc_pct=80)
        c["cycling"]["upper_soc_pct"] = 80
        c["battery"]["charge_target_soc_pct"] = 80
        result = run_simulation(c, progress=lambda _:None, history_db=self.db)
        self.assertEqual(result["status"], "stopped_at_limit")
        self.assertFalse(result["cycle_completed"])
        self.assertEqual(result["final_checkpoint"]["completed_cycles"], 0)
        saved = HistoryStore(self.db).get_battery("same_virtual_car")
        self.assertEqual(saved["snapshot"]["completed_cycles"], 0)
        self.assertGreater(saved["snapshot"]["elapsed_s"], 0)

    def test_dfn_durable_pause_resume_preserves_prefix_and_final_state(self):
        from evsim.durable_journal import DurableJournal
        from tools.dfn_durable_cycle_simulator import run_simulation as durable_run, DurablePause
        c = self.config()
        c["sensors"]["enabled"] = False
        common = dict(progress=lambda _:None, journal_run_id="physical_000001",
                      checkpoint_interval_s=1, checkpoint_wall_s=10)
        baseline = durable_run(c, history_db=self.folder/"baseline_history.sqlite3",
                               journal_path=self.folder/"baseline_runtime.sqlite3", **common)
        journal_path = self.folder/"resumed_runtime.sqlite3"
        calls = 0
        def pause_after_first_interval():
            nonlocal calls
            calls += 1
            return calls == 1
        with self.assertRaises(DurablePause):
            durable_run(c, history_db=self.db, journal_path=journal_path,
                        pause_requested=pause_after_first_interval, **common)
        journal = DurableJournal(journal_path)
        paused = journal.load("physical_000001")
        prefix = [row for chunk in journal.iter_deltas("physical_000001")
                  for row in chunk["delta"].get("observations", [])]
        self.assertEqual(paused["checkpoint"]["status"], "paused")
        self.assertEqual(paused["checkpoint"]["physics"]["completed_cycles"], 0)
        self.assertGreater(paused["checkpoint"]["runtime"]["phase_elapsed"], 0)
        resumed = durable_run(c, history_db=self.db, journal_path=journal_path, **common)
        self.assertEqual(resumed["observations"][:len(prefix)], prefix)
        self.assertEqual(resumed["final_checkpoint"]["completed_cycles"], 1)
        self.assertEqual(len(baseline["observations"]), len(resumed["observations"]))
        for left, right in zip(baseline["observations"], resumed["observations"]):
            for field in ("timestamp_s", "soc_bms_pct", "pack_voltage_v", "pack_current_a",
                          "cumulative_charge_ah", "cumulative_discharge_ah", "odometer_km"):
                self.assertAlmostEqual(left[field], right[field], places=8, msg=field)
        np.testing.assert_allclose(baseline["cell_samples"], resumed["cell_samples"], rtol=1e-9, atol=1e-9)
        self.assertEqual(journal.load("physical_000001")["checkpoint"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
