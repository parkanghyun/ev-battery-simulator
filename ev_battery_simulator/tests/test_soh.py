"""Independent synthetic measurement traces exercise capacity observability."""
import json
import math
import unittest

import numpy as np

from evsim.soh import BmsSohEstimator


CALIBRATION = {"soc_nodes": [0.0, 0.25, 0.5, 0.75, 1.0],
               "ocv_v": [3.0, 3.2, 3.4, 3.6, 3.8],
               "physical_soc_low": 0.0, "physical_soc_span": 1.0}


def estimator(**kwargs):
    return BmsSohEstimator(108, 2, initial_soc_bms_pct=80,
                           calibration=CALIBRATION, **kwargs)


class IndependentCellTrace:
    """A hidden 90%-capacity plant supplies only sensor observations to BMS.

    Its true capacity is not passed to the estimator. Independent two-RC
    relaxation, optional increased resistance, and measurement noise ensure the
    test does not compute SOC by calling the estimator's own coulomb counter.
    """
    def __init__(self, capacity_ah=140.4, resistance_factor=1.0, noise_v=0.0):
        self.capacity_ah = capacity_ah
        self.resistance_factor = resistance_factor
        self.noise_v = noise_v
        self.z, self.eta1, self.eta2, self.time = 0.8, 0.0, 0.0, 0.0
        self.rng = np.random.default_rng(84)

    def step(self, bms, current, duration, temp=20.0, interval=30.0):
        last = None
        while duration > 1e-9:
            dt = min(interval, duration)
            self.z -= current * dt / 3600 / self.capacity_ah
            cell_i = current / 2
            # These plant parameters are deliberately independent of BMS code.
            r1, r2 = 0.0006 * self.resistance_factor, 0.001 * self.resistance_factor
            self.eta1 = self.eta1 * math.exp(-dt / 30) + cell_i * r1 * (1 - math.exp(-dt / 30))
            self.eta2 = self.eta2 * math.exp(-dt / 1300) + cell_i * r2 * (1 - math.exp(-dt / 1300))
            voltage = 108 * (3.0 + 0.8 * self.z - cell_i *
                             0.0005 * self.resistance_factor - self.eta1 - self.eta2)
            voltage += self.rng.normal(0, self.noise_v)
            self.time += dt
            last = bms.observe(self.time, dt, voltage, current, temp)
            duration -= dt
        return last


class BmsSohTests(unittest.TestCase):
    def test_capacity_is_learned_from_independent_ocv_anchors(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        result = trace.step(bms, 0, 10800)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertEqual(result["soh_capacity_updates"], 1)
        self.assertAlmostEqual(result["soh_bms_pct"], 90, delta=0.35)
        self.assertAlmostEqual(result["capacity_estimate_ah"], 140.4, delta=0.55)
        self.assertNotEqual(result["capacity_estimate_ah"], 156)
        self.assertAlmostEqual(result["soc_bms_pct"], trace.z * 100, delta=0.02)

    def test_short_trip_retains_unverified_prior(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0, 3600)
        trace.step(bms, 35, 300)
        result = trace.step(bms, 0, 10800)
        self.assertEqual(result["soh_bms_pct"], 100)
        self.assertFalse(result["soh_estimate_valid"])
        self.assertEqual(result["soh_estimation_status"], "waiting_for_soc_span")

    def test_cold_voltage_sag_is_not_capacity_aging(self):
        bms, trace = estimator(), IndependentCellTrace(resistance_factor=3)
        trace.step(bms, 0, 3600, temp=-5)
        trace.step(bms, 70, 1800, temp=-5)
        result = trace.step(bms, 0, 10800, temp=-5)
        self.assertEqual(result["soh_bms_pct"], 100)
        self.assertFalse(result["soh_estimate_valid"])
        self.assertEqual(result["soh_estimation_status"], "outside_reference_temperature")

    def test_resistance_growth_does_not_become_capacity_loss(self):
        bms, trace = estimator(), IndependentCellTrace(capacity_ah=156, resistance_factor=2)
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        result = trace.step(bms, 0, 14400)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertAlmostEqual(result["soh_bms_pct"], 100, delta=0.4)

    def test_signed_charge_handles_regen_and_partial_charge(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        trace.step(bms, -35, 600)
        result = trace.step(bms, 0, 14400)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertAlmostEqual(result["soh_bms_pct"], 90, delta=0.5)

    def test_sensor_noise_can_learn_without_truth_access(self):
        bms, trace = estimator(), IndependentCellTrace(noise_v=0.025)
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        result = trace.step(bms, 0, 14400)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertAlmostEqual(result["soh_bms_pct"], 90, delta=0.6)

    def test_small_parking_current_is_included_between_ocv_anchors(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0.06, 3600)
        trace.step(bms, 70, 1800)
        result = trace.step(bms, 0.06, 14400)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertAlmostEqual(result["soh_bms_pct"], 90, delta=0.5)

    def test_initial_soc_bias_does_not_become_capacity_truth(self):
        bms = BmsSohEstimator(108, 2, initial_soc_bms_pct=60, calibration=CALIBRATION)
        trace = IndependentCellTrace()  # Actual starting SOC is 80%, unknown to BMS.
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        result = trace.step(bms, 0, 14400)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertAlmostEqual(result["soh_bms_pct"], 90, delta=0.35)

    def test_unobserved_gap_invalidates_signed_charge_window(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        trace.time += 300  # No measured interval current is available for this gap.
        result = trace.step(bms, 0, 14400)
        self.assertFalse(result["soh_estimate_valid"])
        self.assertEqual(result["soh_bms_pct"], 100)

    def test_missing_measurement_breaks_capacity_window(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0, 3600)
        trace.step(bms, 70, 1800)
        bms.observe(trace.time, 0, float("nan"), 0, 20)
        result = trace.step(bms, 0, 14400)
        self.assertEqual(result["soh_bms_pct"], 100)
        self.assertFalse(result["soh_estimate_valid"])

    def test_checkpoint_preserves_unfinished_learning_window(self):
        original, trace = estimator(), IndependentCellTrace()
        trace.step(original, 0, 3600)
        trace.step(original, 70, 900)
        restored = estimator().load_state(json.loads(json.dumps(original.state_dict(), allow_nan=False)))
        # Identical subsequent sensor records, with the same hidden plant.
        measurements = []
        class Recorder:
            def observe(self, *args):
                measurements.append(args)
                return original.observe(*args)
        trace.step(Recorder(), 70, 900)
        trace.step(Recorder(), 0, 14400)
        for measurement in measurements:
            restored.observe(*measurement)
        self.assertEqual(original.state_dict(), restored.state_dict())
        self.assertTrue(restored.snapshot()["soh_estimate_valid"])

    def test_checkpoint_rejects_different_pack_or_calibration(self):
        bms = estimator()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            BmsSohEstimator(96, 2, calibration=CALIBRATION).load_state(bms.state_dict())

    def test_real_id3_mapping_preserves_existing_initial_soc_and_capacity_basis(self):
        bms = BmsSohEstimator(108, 2, initial_soc_bms_pct=60)
        result = bms.snapshot()
        self.assertEqual(result["soc_bms_pct"], 60)
        self.assertAlmostEqual(result["usable_capacity_estimate_ah"], 148.53082069872406)
        self.assertFalse(result["soh_estimate_valid"])

    def test_default_twenty_five_degree_ambient_allows_relaxed_anchor(self):
        bms, trace = estimator(), IndependentCellTrace()
        trace.step(bms, 0, 3600, temp=25.00001)
        trace.step(bms, 70, 1800, temp=25.00001)
        result=trace.step(bms,0,14400,temp=25.00001)
        self.assertTrue(result["soh_estimate_valid"])
        self.assertAlmostEqual(result["soh_bms_pct"],90,delta=0.35)


if __name__ == "__main__":
    unittest.main()
