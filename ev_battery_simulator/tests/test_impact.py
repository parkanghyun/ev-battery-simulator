"""Analytic checks for physical-cell exposure; no battery simulation."""
import math
import unittest

import numpy as np

from evsim.impact import battery_impact


def example(capacities=(2., 2.)):
    # Two drive intervals (0.5s and 1.5s), separated by a parked interval.
    rows = []
    for time, mode in ((0., "drive"), (.5, "drive"), (1.5, "rest"), (3., "drive")):
        rows.append(dict(timestamp_s=time, mode=mode, odometer_km=time / 100,
            soc_bms_pct=60. - time, cumulative_discharge_kwh=time / 1000,
            cumulative_charge_kwh=0., battery_temp_max_c=25.,
            cell_voltage_min_v=3.7))
    samples = [np.array([[3.7, i, 25., 60.] for i in currents])
               for currents in ((0., 0.), (1., 3.), (20., 20.), (2., 2.))]
    events = [dict(timestamp_s=t, interval_s=dt, pack_current_a=4.,
                   friction_brake_power_kw=0.) for t, dt in ((.5, .5), (3., 1.5))]
    return dict(config={"battery": {"parallel_cells": 2, "cell_variation_enabled": True}},
        observations=rows, drive_events=events, cell_samples=samples,
        cell_parameters=[{"capacity_ah": q} for q in capacities],
        nominal_cell_capacity_ah=2., nominal_pack_capacity_ah=4.)


class CellExposureTests(unittest.TestCase):
    def test_unequal_currents_and_fractional_intervals_exclude_parking(self):
        impact = battery_impact(example())
        # First interval: mean I²=5; second:4. Parked40A is excluded.
        self.assertAlmostEqual(impact["cell_i2t_a2s"], 8.5)
        self.assertAlmostEqual(impact["cell_rms_c_rate"], math.sqrt(17) / 4)
        self.assertEqual(impact["cell_exposure_source"], "physical_cell_samples")

    def test_c_rate_uses_each_cells_capacity(self):
        result = example(capacities=(1., 4.))
        result["cell_samples"][1][:, 1] = 2.
        impact = battery_impact(result)
        # Both branch currents are2A: C-rates2C and0.5C.
        self.assertAlmostEqual(impact["cell_rms_c_rate"], math.sqrt(2.125))
        self.assertAlmostEqual(impact["cell_i2t_a2s"], 8.)

    def test_opposite_branch_currents_are_not_cancelled(self):
        result = example()
        for event, index in zip(result["drive_events"], (1, 3)):
            event["pack_current_a"] = 0.
            result["cell_samples"][index][:, 1] = (1., -1.)
        impact = battery_impact(result)
        self.assertAlmostEqual(impact["cell_i2t_a2s"], 2.)
        self.assertAlmostEqual(impact["cell_rms_c_rate"], .5)

    def test_physical_mode_rejects_missing_samples_instead_of_equal_share(self):
        result = example()
        result["cell_samples"] = []
        with self.assertRaisesRegex(ValueError, "cannot fall back"):
            battery_impact(result)

    def test_physical_mode_rejects_unaligned_samples(self):
        result = example()
        result["cell_samples"].pop()
        with self.assertRaisesRegex(ValueError, "aligned"):
            battery_impact(result)

    def test_archived_representative_mode_keeps_explicit_equal_share(self):
        result = example()
        result["config"]["battery"]["cell_variation_enabled"] = False
        result["cell_samples"] = []
        impact = battery_impact(result)
        self.assertAlmostEqual(impact["cell_i2t_a2s"], 8.)
        self.assertAlmostEqual(impact["cell_rms_c_rate"], 1.)
        self.assertEqual(impact["cell_exposure_source"], "pack_current_div_Np_equal_share")


if __name__ == "__main__":
    unittest.main()
