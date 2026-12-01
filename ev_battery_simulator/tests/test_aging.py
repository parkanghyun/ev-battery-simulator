"""Aging integration checks: exposure, physical direction and full-state resume."""
import json
import unittest
import numpy as np
from evsim.aging import CellAgingModel, power_transition, graphite_potential


class AgingTests(unittest.TestCase):
    def test_exact_power_state_is_step_invariant(self):
        for p in (.357, .778, 1.25, .712):
            one = power_transition(np.zeros(2), 100., np.array([.001, .002]), p)
            split = np.zeros(2)
            for _ in range(100):
                split = power_transition(split, 1., np.array([.001, .002]), p)
            np.testing.assert_allclose(one, split, rtol=1e-12, atol=1e-15)

    def test_reference_equation_at_constant_storage(self):
        m = CellAgingModel([78.])
        m.update(0, [.5], [25.], [0], "park")
        m.update(86400*365, [.5], [25.], [0], "park")
        out = m.flush()
        tn = 298.15/308.15
        q1 = 2.66e7*np.exp(-17.8/tn-5.21*graphite_potential(np.array([.5]))/.123/tn)
        np.testing.assert_allclose(m.states["q_loss_calendar"], q1*365**.357, rtol=1e-12)
        self.assertLess(out["q_retention"][0], 1.)
        self.assertGreater(out["resistance_multiplier"][0], 1.)
        self.assertEqual(m.efc_discharge[0], 0.)
        self.assertEqual(m.states["q_loss_cycle"][0], 0.)

    def test_hot_storage_causes_more_permanent_loss(self):
        values = []
        for t in (25, 45):
            m = CellAgingModel([78.])
            m.update(0, [.8], [t], [0], "park")
            m.update(86400*365, [.8], [t], [0], "park")
            values.append(m.flush())
        self.assertLess(values[1]["q_retention"][0], values[0]["q_retention"][0])
        self.assertGreater(values[1]["resistance_multiplier"][0], values[0]["resistance_multiplier"][0])

    def test_charge_and_discharge_do_not_double_count_public_efc(self):
        m = CellAgingModel([10., 20.])
        m.update(0, [.8, .8], [25., 25.], [0, 0], "drive")
        m.update(1800, [.7, .7], [25., 25.], [2., 4.], "drive")
        np.testing.assert_allclose(m.discharge_ah, [1, 2])
        np.testing.assert_allclose(m.efc_discharge, [.1, .1])
        np.testing.assert_allclose(m.aging_throughput_efc, [.05, .05])
        m.flush()
        m.update(1800, [.7, .7], [25., 25.], [-2., -4.], "charge")
        m.update(3600, [.8, .8], [25., 25.], [-2., -4.], "charge")
        m.flush()
        np.testing.assert_allclose(m.charge_ah, [1, 2])
        np.testing.assert_allclose(m.efc_discharge, [.1, .1])
        np.testing.assert_allclose(m.aging_throughput_efc, [.1, .1])

    def test_resume_preserves_unflushed_phase(self):
        m = CellAgingModel([78., 79.])
        m.update(0, [.8, .8], [25., 25.], [0., 0.], "drive")
        m.update(3600, [.6, .6], [27., 28.], [15.6, 15.8], "drive")
        restored = CellAgingModel.from_state(json.loads(json.dumps(m.state_dict())))
        for obj in (m, restored):
            obj.update(7200, [.4, .4], [29., 30.], [15.6, 15.8], "drive")
            obj.flush()
        for key in m.states:
            np.testing.assert_array_equal(restored.states[key], m.states[key])
        np.testing.assert_array_equal(restored.q_retention, m.q_retention)
        np.testing.assert_array_equal(restored.discharge_ah, m.discharge_ah)

    def test_flush_is_idempotent(self):
        m = CellAgingModel([78.])
        m.update(0, [.8], [25.], [78.], "drive")
        m.update(1800, [.3], [30.], [78.], "drive")
        first = m.flush()
        second = m.flush()
        np.testing.assert_array_equal(first["q_retention"], second["q_retention"])
        np.testing.assert_array_equal(first["resistance_multiplier"], second["resistance_multiplier"])
        self.assertEqual(m.phases_flushed, 1)

    def test_no_invented_cell_aging_randomness(self):
        m = CellAgingModel([78., 78.])
        m.update(0, [.8, .8], [25, 25], [39, 39], "drive")
        m.update(3600, [.3, .3], [30, 30], [39, 39], "drive")
        m.flush()
        self.assertEqual(m.q_retention[0], m.q_retention[1])
        self.assertEqual(m.resistance_multiplier[0], m.resistance_multiplier[1])

    def test_extrapolation_is_visible_and_finite(self):
        m = CellAgingModel([78.])
        m.update(0, [.6], [-5.], [156.], "drive")
        m.update(360, [.4], [-5.], [156.], "drive")
        out = m.flush()
        self.assertTrue(np.isfinite(out["q_retention"]).all())
        self.assertIn("temperature_outside_0_to_55C_clipped_for_aging", out["extrapolation_flags"])
        self.assertIn("current_above_1C_source_test_range", out["extrapolation_flags"])
        self.assertIn("DOD_below_80pct_source_test_range", out["extrapolation_flags"])

    def test_disabled_model_still_records_exposure(self):
        m = CellAgingModel([78.], {"enabled": False})
        m.update(0, [.8], [25.], [78.], "drive")
        m.update(1800, [.3], [30.], [78.], "drive")
        out = m.flush()
        np.testing.assert_array_equal(out["q_retention"], [1.])
        np.testing.assert_array_equal(out["resistance_multiplier"], [1.])
        np.testing.assert_array_equal(out["efc_discharge"], [.5])

    def test_invalid_state_and_clock_rejected(self):
        with self.assertRaises(ValueError):
            CellAgingModel([0.])
        m = CellAgingModel([78.])
        m.update(10, [.6], [25], [0], "park")
        with self.assertRaises(ValueError):
            m.update(9, [.6], [25], [0], "park")
        with self.assertRaises(ValueError):
            m.update(11, [60], [25], [0], "park")


if __name__ == "__main__":
    unittest.main()
