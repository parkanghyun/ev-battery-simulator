"""Provenance and boundary tests for actual E78 scenario data, not RUL claims."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from echem.aging_calibration import AgingCalibrationError, E78_SCENARIO_ARTIFACT, evaluate_e78_aging

ROOT = Path(__file__).resolve().parents[1]


class ExposureIntegralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("e78_integrator_test", ROOT / "tools/integrate_e78_exposure.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_zero_crossing_integral_is_not_clipped_trapezoid(self):
        # Half of the four-second ramp is positive: triangle area=2 As.
        actual = self.module.positive_integrals(np.array([0., 4.]), np.array([-2., 2.]))
        self.assertAlmostEqual(actual, 2 / 3600)

    def test_large_source_clock_reversal_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "backwards-time"):
            self.module.positive_integrals(np.array([0., 114472., 54946.]), np.array([0., 4., 3.]))


@unittest.skipUnless(E78_SCENARIO_ARTIFACT.is_file(), "Build actual E78 scenario artifact first")
class MeasuredScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = json.loads(E78_SCENARIO_ARTIFACT.read_text(encoding="utf-8"))

    def test_each_deployable_source_uses_actual_hash_verified_rpts_and_one_cell(self):
        for profile in self.artifact["profiles"].values():
            self.assertEqual(profile["actual_cell_count"], 1)
            self.assertGreaterEqual(profile["measured_rpt_count"], 5)
            for row in profile["records"]:
                self.assertTrue(row["source"]["publisher_sha512_verified"])
                self.assertEqual(len(row["source"]["sha256"]), 64)
            self.assertTrue(profile["validation"]["heldout_checkups"])
            self.assertFalse(set(profile["validation"]["training_checkups"]) & set(profile["validation"]["heldout_checkups"]))

    def test_runtime_matches_measured_capacity_anchors_and_preserves_reference_definition(self):
        for key, source in self.artifact["profiles"].items():
            self.assertAlmostEqual(evaluate_e78_aging(key)["capacity_ratio"], 1)
            for row, fitted in zip(source["records"], source["curve"]["capacity_ratio"]):
                result = evaluate_e78_aging(key, row["age_days"], row["discharge_efc"])
                self.assertAlmostEqual(result["capacity_ratio"], fitted)
                self.assertTrue(result["in_domain"])
                self.assertEqual(len(result["artifact_sha256"]), 64)
                self.assertIn("excluding_diagnostic", result["source_progress_basis"])

    def test_outside_observed_range_cannot_silently_extrapolate_lifetime(self):
        for key, source in self.artifact["profiles"].items():
            maximum = source["curve"]["discharge_efc"][-1]
            result = evaluate_e78_aging(key, source["curve"]["age_days"][-1], maximum + 100)
            self.assertFalse(result["in_domain"])
            self.assertEqual(result["applied_discharge_efc"], maximum)
            self.assertAlmostEqual(result["capacity_ratio"], source["curve"]["capacity_ratio"][-1])
            with self.assertRaises(AgingCalibrationError):
                evaluate_e78_aging(key, 0, maximum + 100, "raise")

    def test_contact_contamination_and_corrupted_commuter_exposure_are_not_physical_aging(self):
        if "commuter" not in self.artifact["profiles"]:
            self.skipTest("Commuter exposure integration has not completed")
        source = self.artifact["profiles"]["commuter"]
        self.assertFalse(evaluate_e78_aging()["resistance_usable_as_cell_aging"])
        self.assertTrue(all(row["checkup_number"] <= 16 for row in source["records"]))
        self.assertTrue(source["excluded_later_diagnostic_records"])
        self.assertNotIn("commuter_scenario/Aging_commuter_cyc_2551-2600.txt", source["exposure_receipt_files"])
        self.assertIn("clock", source["source_quality_restriction"])

    def test_parked_calendar_loss_is_not_invented_from_usage_trajectory(self):
        key = next(iter(self.artifact["profiles"]))
        result = evaluate_e78_aging(key, 100, 0)
        self.assertFalse(result["in_domain"])
        self.assertEqual(result["capacity_ratio"], 1)

    def test_eol_is_observed_interval_and_commuter_has_no_eol(self):
        for key, source in self.artifact["profiles"].items():
            for bracket in source["observed_eol_brackets"].values():
                if bracket is None:
                    continue
                self.assertIn("bracket", bracket["label_type"])
                lo, hi = bracket["discharge_efc_interval"]
                self.assertLess(lo, hi)
            if key == "commuter":
                self.assertTrue(all(value is None for value in source["observed_eol_brackets"].values()))


if __name__ == "__main__":
    unittest.main()
