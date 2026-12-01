"""End-to-end public data, circuit, parking-energy and provenance checks."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evsim.config import ROOT
from evsim.export import export_run
from evsim.operating import parking_reference
from evsim.simulator import run_simulation
from evsim.web_config import from_web


class RealismIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = from_web(dict(
            interface_version=3, driving_mode="general",
            distance_km=1, speed_kph=40, temperature_c=35,
            park_time=30, park_unit="minutes",
            hard_acceleration_count=1, hard_braking_count=1, seed=42))
        cls.result = run_simulation(cls.config, progress=lambda *_: None)
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT / ".tmp")
        cls.output = export_run(cls.result, Path(cls.tmp.name) / "result")
        cls.meta = json.loads((cls.output / "team_data/metadata.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_web_run_completes_events_and_preserves_photo_contract(self):
        r = self.result
        self.assertTrue(self.config["battery"]["cell_variation_enabled"])
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["driving_event_summary"]["actual"],
                         {"hard_acceleration": 1, "hard_braking": 1})
        self.assertAlmostEqual(r["observations"][-1]["odometer_km"], 1, places=8)
        self.assertEqual(len(r["cell_samples"]), len(r["observations"]))
        self.assertTrue(all(a.shape == (216, 4) for a in r["cell_samples"]))
        with (self.output / "team_data/obd_timeseries.csv").open(encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            self.assertEqual(len(reader.fieldnames), 149)
            self.assertTrue({"cell_108_voltage_v", "module_09_temperature_c",
                             "pack_current_a", "soc_bms_pct"} <= set(reader.fieldnames))
            self.assertEqual(sum(1 for _ in reader), len(r["observations"]))
        drive = [r for r in r["observations"] if r["mode"] == "drive"]
        self.assertTrue(any(r["cell_voltage_max_v"] > r["cell_voltage_min_v"] + 1e-6
                            for r in drive[1:]))
        self.assertTrue(any(r["battery_temp_max_c"] > r["battery_temp_min_c"] + 1e-6
                            for r in drive[1:]))

    def test_public_vit_has_all_physical_cells_actual_currents_and_no_private_labels(self):
        path = self.output / "team_data/cell_vit.csv"
        unequal = False
        count = 0
        with path.open(encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames)
            self.assertTrue({"cell_id", "series_group_id", "parallel_branch_id",
                             "voltage_v", "current_a", "temperature_c"} <= fields)
            self.assertFalse({"soc_pct", "capacity_ah", "r0_factor", "r1_factor"} & fields)
            for obs in self.result["observations"]:
                block = [next(reader) for _ in range(216)]
                self.assertEqual({int(r["cell_id"]) for r in block}, set(range(1, 217)))
                self.assertTrue(all(float(r["timestamp_s"]) == obs["timestamp_s"] for r in block))
                self.assertEqual(len({r["origin_cell_id"] for r in block}), 216)
                currents = np.array([float(r["current_a"]) for r in block]).reshape(108, 2)
                volts = np.array([float(r["voltage_v"]) for r in block]).reshape(108, 2)
                np.testing.assert_allclose(currents.sum(axis=1), obs["pack_current_a"],
                                           atol=3e-8, rtol=0)
                np.testing.assert_allclose(volts[:, 0], volts[:, 1], atol=1e-12, rtol=0)
                if np.any(abs(currents[:, 0] - currents[:, 1]) > 1e-5):
                    unequal = True
                self.assertTrue(all(r["current_source"] ==
                                    "coupled_parallel_conductance_solution" for r in block))
                count += len(block)
            self.assertIsNone(next(reader, None))
        self.assertTrue(unequal, "Physical branch currents must not be a renamed pack-I/2 value")
        self.assertEqual(count, len(self.result["observations"]) * 216)
        self.assertTrue((self.output / "private/cell_parameters.json").is_file())
        self.assertTrue((self.output / "private/cell_soc.csv").is_file())
        self.assertFalse((self.output / "team_data/cell_parameters.json").exists())
        self.assertFalse((self.output / "team_data/cell_soc.csv").exists())

    def test_tesla_transferred_park_energy_and_no_free_active_cooling(self):
        rows = self.result["observations"]
        last_drive = [r for r in rows if r["mode"] == "drive"][-1]
        parked = [r for r in rows if r["mode"] == "rest"]
        self.assertTrue(parked)
        self.assertAlmostEqual(parked[-1]["timestamp_s"] - last_drive["timestamp_s"], 1800)
        expected_w = 58 * 1000 * .01 / 24
        ref = parking_reference(self.config)
        self.assertAlmostEqual(ref["equivalent_power_w"], expected_w, places=10)
        net = lambda r: r["cumulative_discharge_kwh"] - r["cumulative_charge_kwh"]
        energy = net(parked[-1]) - net(last_drive)
        expected_energy = expected_w * .5 / 1000
        self.assertLess(abs(energy - expected_energy) / expected_energy, .001)
        self.assertTrue(all(r["speed_kph"] == 0 for r in parked))
        self.assertTrue(all(abs(r["odometer_km"] - 1) < 1e-8 for r in parked))
        # A mode switch must advance the old temperatures, not reinitialise at ambient.
        self.assertLess(abs(parked[0]["battery_temp_max_c"] -
                            last_drive["battery_temp_max_c"]), .5)
        self.assertGreater(abs(parked[0]["battery_temp_max_c"] - 35), .05)
        self.assertAlmostEqual(parked[0]["soc_bms_pct"] - last_drive["soc_bms_pct"],
                               -100 * parked[0]["pack_current_a"] * 30 / 3600 /
                               self.meta["bms_soc_observation_capacity_ah"], places=8)
        with (self.output / "team_data/thermal_energy.csv").open(encoding="utf-8-sig") as f:
            thermal = list(csv.DictReader(f))
        self.assertEqual(len(thermal), len(rows) - 1)
        for r in thermal:
            q = float(r["cooling_heat_rejection_w"])
            p = float(r["cooling_electric_power_w"])
            self.assertAlmostEqual(q, p * float(r["cop"]), places=8)
            if r["mode"] == "rest":
                self.assertEqual(q, 0)
                self.assertEqual(p, 0)
                self.assertAlmostEqual(float(r["parked_baseline_power_w"]), expected_w)
        self.assertTrue(any(float(r["cooling_electric_power_w"]) > 0
                            for r in thermal if r["mode"] == "drive"))

    def test_regen_policy_export_is_reproducible_and_limits_actual_current(self):
        m=self.meta
        self.assertIn("not an identified or validated ID3",m["cold_regen_policy"]["evidence_status"])
        snapshot=self.output/"reproducibility/regen_charge_policy.json"
        self.assertEqual(hashlib.sha256(snapshot.read_bytes()).hexdigest(),m["regen_charge_policy_sha256"])
        self.assertEqual(json.loads(snapshot.read_text(encoding="utf-8")),self.result["regen_charge_policy"])
        with (self.output/"team_data/regen_limits.csv").open(encoding="utf-8-sig") as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),len(self.result["observations"])-1)
        for r,obs in zip(records,self.result["observations"][1:]):
            self.assertEqual(float(r["timestamp_s"]),obs["timestamp_s"])
            self.assertGreaterEqual(obs["pack_current_a"],-float(r["current_limit_a"])-1e-8)
            self.assertEqual(r["mode"],obs["mode"])

    def test_export_identifies_empirical_scatter_synthetic_pack_and_source_hashes(self):
        m = self.meta
        self.assertEqual(m["electrical_cell_states"], 216)
        self.assertEqual(m["independent_pybamm_models"], 1)
        self.assertEqual(m["cell_vit_rows"], 216 * len(self.result["observations"]))
        self.assertEqual(m["cell_variation_provenance"]["method"],
                         "measured_24_cell_cohort_permutation_relative_scatter")
        explanation = " ".join(m["assumptions"]).lower()
        self.assertIn("sampled realization", explanation)
        self.assertIn("tesla", explanation)
        self.assertIn("not measured pack telemetry", explanation)
        hashes = m["realism_calibration_sha256"]
        self.assertTrue({"id3_cell_variation.json", "operating_policies.json",
                         "id3_realistic_thermal.json"} <= set(hashes))
        for name, expected in hashes.items():
            copied = self.output / "reproducibility" / name
            self.assertEqual(hashlib.sha256(copied.read_bytes()).hexdigest(), expected)
        for k, expected in m["driving_event_summary"]["requested"].items():
            self.assertEqual(m["driving_event_summary"]["actual"][k], expected)


if __name__ == "__main__":
    unittest.main()
