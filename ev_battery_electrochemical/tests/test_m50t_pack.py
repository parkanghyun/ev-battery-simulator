"""Small actual-DFN checks of multiplicities, restart and cross-zone rollback.

These verify numerical bookkeeping, not M50T vehicle or lifetime accuracy.
"""
import copy
import unittest

import numpy as np

from echem.engine import StepRejectedError
from echem.m50t_pack import M50TPack


class M50TPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(series=4, parallel=4, modules=1, series_zones=2,
            parallel_representatives=2, initial_soc_pct=60.,
            initial_temperature_c=25., seed=42)
        cls.pack = M50TPack(cls.config, progress=lambda _: None)
        cls.origin = cls.pack.runtime_snapshot()

    def setUp(self):
        self.pack.restore_runtime(self.origin)

    def test_serial_multiplicity_does_not_multiply_kcl_or_terminal_ah(self):
        p = self.pack
        result = p.step_current(2., 4., 25.)
        self.assertEqual(p.nominal_pack_ah, 20.)
        self.assertEqual(p.physical_cell_count, 16)
        self.assertEqual(len(p.engines), 4)
        self.assertEqual(sum(c["represented_physical_cells"] for c in result["cells"]), 16)
        self.assertEqual(len(result["group_voltages_v"]), 4)
        self.assertAlmostEqual(sum(result["group_voltages_v"]), result["pack_voltage_v"], places=10)
        for z in p.zones:
            self.assertEqual(sum(z.weights), 4)
            self.assertLess(abs(z.weights @ np.array([e.state["cell_current_a"] for e in z.engines])-4), 1e-7)
        self.assertAlmostEqual(p.discharge_ah, 4*2/3600, places=12)
        expected_heat = sum(c["represented_physical_cells"]*h for c,h in zip(
            result["cells"], result["mean_heat_to_boundary_w_by_engine"]))
        self.assertAlmostEqual(result["mean_heat_to_boundary_w_total"], expected_heat, places=12)
        self.assertEqual(len({id(e) for e in p.engines}), 4)

    def test_restart_preserves_exact_state_and_next_charge_step(self):
        p = self.pack
        p.step_current(1., 4., 25., capacity_retention=.99, extra_resistance_ohm=.0001)
        saved = p.checkpoint()
        # A new UI request must not reinitialize saved SOC/temperature.
        request = dict(self.config, initial_soc_pct=80., initial_temperature_c=10.)
        restored = M50TPack(request, checkpoint=saved, progress=lambda _: None)
        self.assertEqual(restored.state, p.state)
        a = p.step_current(1., -2., 25.)
        b = restored.step_current(1., -2., 25.)
        self.assertEqual(a, b)
        self.assertEqual(p.capacity_retention.tolist(), [.99]*4)
        self.assertEqual(p.resistance_growth_ohm.tolist(), [.0001]*4)
        with self.assertRaisesRegex(ValueError, "not this M50T"):
            M50TPack(dict(self.config, series=8), checkpoint=saved, progress=lambda _: None)

    def test_later_zone_failure_rolls_back_already_committed_zone(self):
        p = self.pack
        p.step_current(1., 2., 25.)
        before = p.checkpoint()
        original = p.zones[-1].step_current
        def fail(*args, **kwargs):
            raise StepRejectedError("injected final zone failure")
        p.zones[-1].step_current = fail
        try:
            with self.assertRaisesRegex(StepRejectedError, "final zone"):
                p.step_current(2., -2., 10., capacity_retention=.8, extra_resistance_ohm=.001)
        finally:
            p.zones[-1].step_current = original
        self.assertEqual(before, p.checkpoint())
        self.assertEqual(p.step_current(1., 1., 25.)["time_s"], 2.)

    def test_invalid_vectors_and_layout_fail_before_integration(self):
        before = self.pack.checkpoint()
        with self.assertRaises(ValueError):
            self.pack.step_current(1., 2., 25., capacity_retention=[1.])
        self.assertEqual(before, self.pack.checkpoint())
        with self.assertRaises(ValueError):
            M50TPack(dict(self.config, series=5), progress=lambda _: None)


if __name__ == "__main__":
    unittest.main()
