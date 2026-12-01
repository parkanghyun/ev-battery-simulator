"""Directional and boundary checks for an explicitly approximate regen policy."""
import unittest

from evsim.config import ROOT, ConfigError, read_config
from evsim.operating import regen_charge_limit, regen_charge_policy


class ApproximateRegenerationPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_config(ROOT / "configs/id3_realistic.json")
        cls.policy = regen_charge_policy()

    def limit(self, temperature, soc=60, voltage=3.8, mode="drive"):
        return regen_charge_limit(self.config, temperature, soc, voltage, mode, self.policy)

    def test_colder_battery_reduces_actual_allowed_pack_current(self):
        limits = [self.limit(t)["current_limit_a"] for t in (-10, -5, 0, 10, 20)]
        self.assertTrue(all(a < b for a, b in zip(limits, limits[1:])))
        self.assertGreater(self.limit(-5)["current_limit_a"], 0)
        self.assertEqual(self.limit(20)["current_limit_a"], self.config["battery"]["pack_max_charge_a"])

    def test_same_cold_temperature_and_higher_soc_reduces_acceptance(self):
        self.assertGreater(self.limit(-5, 40)["current_limit_a"],
                           self.limit(-5, 60)["current_limit_a"])
        self.assertGreater(self.limit(-5, 60)["current_limit_a"],
                           self.limit(-5, 80)["current_limit_a"])

    def test_bilinear_interpolation_has_no_zero_degree_jump(self):
        # At SOC50, factors are .15 at-5deg and .30 at0deg.
        expected = self.config["battery"]["pack_max_charge_a"] * .225
        self.assertAlmostEqual(self.limit(-2.5, 50)["current_limit_a"], expected)
        self.assertLess(abs(self.limit(-1e-6)["current_limit_a"] -
                            self.limit(1e-6)["current_limit_a"]), .001)

    def test_existing_soc_and_voltage_guards_can_override_map(self):
        b = self.config["battery"]
        self.assertEqual(self.limit(-5, b["charge_target_soc_pct"])["current_limit_a"], 0)
        self.assertEqual(self.limit(-5, 60, b["voltage_guard_high_v"])["current_limit_a"], 0)
        r = self.limit(25, 60, b["voltage_guard_high_v"] - .015)
        self.assertAlmostEqual(r["current_limit_a"], b["pack_max_charge_a"] * .1)

    def test_external_charge_and_rest_keep_previous_cold_block(self):
        for mode in ("charge", "rest"):
            self.assertEqual(self.limit(-5, mode=mode)["current_limit_a"], 0)
            self.assertEqual(self.limit(0, mode=mode)["current_limit_a"],
                             self.config["battery"]["pack_max_charge_a"])
            self.assertFalse(self.limit(-5, mode=mode)["approximate_map_applied"])

    def test_clamping_preserves_limits_and_provenance_declares_assumption(self):
        self.assertEqual(self.limit(-30)["current_limit_a"], 0)
        self.assertEqual(self.limit(45)["current_limit_a"], self.limit(20)["current_limit_a"])
        self.assertIn("not an identified or validated ID3", self.policy["evidence_status"])
        self.assertIn("Manually selected", self.policy["numeric_origin"])

    def test_nonfinite_invalid_soc_and_unknown_modes_are_rejected(self):
        for args in ((float("nan"), 60, 3.8), (0, float("inf"), 3.8),
                     (0, 60, float("nan")), (0, -1, 3.8), (0, 101, 3.8)):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                regen_charge_limit(self.config, *args, policy=self.policy)
        with self.assertRaises(ConfigError):
            self.limit(0, mode="park")


if __name__ == "__main__":
    unittest.main()
