import unittest
from unittest.mock import patch

import numpy as np

from echem.m50t_long_rom import LongROMPack, MaterialBatch, ROMDomainError
from echem.m50t_pack import M50TPack


class LongROMParkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mesh = dict(x_n=4, x_s=4, x_p=4, r_n=6, r_n_prim=6, r_n_sec=6, r_p=6)
        cls.source = M50TPack(dict(series=12, parallel=32, modules=1,
            series_grouping="guarded_module3", parallel_representatives=2,
            mesh=mesh, compile_solver=False), progress=lambda _: None)

    @classmethod
    def tearDownClass(cls):
        cls.source.close()

    def make_rom(self, parked=False):
        return LongROMPack.from_pack(self.source, backend="casadi",
            park_max_step_s=60. if parked else None)

    def test_settled_parking_compares_with_ten_second_baseline(self):
        reference = self.make_rom()
        coarse = self.make_rom(parked=True)
        current = .055
        for model in (reference, coarse):
            model.step_current(10., current, 25.)
        reference_heat = coarse_heat = 0.
        for _ in range(10):
            for _ in range(6):
                fine = reference.step_current(10., current, 25.)
                reference_heat += 10.*fine["mean_heat_to_boundary_w_total"]
            state = coarse.step_park_current(60., current, 25.)
            coarse_heat += 60.*state["mean_heat_to_boundary_w_total"]
            self.assertLessEqual(state["max_kcl_residual_a"], coarse.current_tolerance_a)
            self.assertLessEqual(state["max_common_voltage_residual_v"], coarse.voltage_tolerance_v)
            self.assertAlmostEqual(state["pack_voltage_v"], fine["pack_voltage_v"], delta=.004)
            self.assertAlmostEqual(state["soc_reference_pct"], fine["soc_reference_pct"], delta=1e-6)
            np.testing.assert_allclose(coarse.batch.state["temperature_c"],
                                       reference.batch.state["temperature_c"], rtol=0., atol=.001)
            self.assertLess(np.max(np.abs(coarse.batch.state["fixed_geometry_lithium_residual_mol"])), 1e-12)
        self.assertEqual((coarse.time_s, reference.time_s), (610., 610.))
        self.assertAlmostEqual(coarse.discharge_ah, reference.discharge_ah, delta=1e-12)
        # At almost zero heat, an absolute per-physical-cell budget is usable.
        self.assertAlmostEqual(coarse_heat/self.source.ncells, reference_heat/self.source.ncells,
                               delta=.02)
        self.assertEqual((reference.reanchor_count, coarse.reanchor_count), (5, 1))
        checkpoint = coarse.checkpoint()
        with self.assertRaisesRegex(ValueError, "different long ROM"):
            reference.restore_checkpoint(checkpoint)
        restored = self.make_rom(parked=True)
        restored.restore_checkpoint(checkpoint)
        self.assertEqual(restored.checkpoint(), checkpoint)
        # Leaving a long parking chart must switch back to the driving horizon.
        fine = reference.step_current(1., 20., 25.)
        resumed = restored.step_current(1., 20., 25.)
        self.assertEqual((resumed["time_s"], resumed["pack_current_a"]), (611., 20.))
        self.assertAlmostEqual(resumed["pack_voltage_v"], fine["pack_voltage_v"], delta=.02)
        self.assertAlmostEqual(resumed["soc_reference_pct"], fine["soc_reference_pct"], delta=1e-6)

    def test_ineligible_or_rejected_attempts_leave_checkpoint_exact(self):
        model = self.make_rom(parked=True)
        before = model.checkpoint()
        for current, ambient in ((.055,25.), (-.05,25.), (1.,25.)):
            with self.assertRaisesRegex(ROMDomainError, "settled"):
                model.step_park_current(60., current, ambient)
            self.assertEqual(model.checkpoint(), before)
        model.step_current(10., .055, 25.)
        before = model.checkpoint()
        with self.assertRaisesRegex(ROMDomainError, "Split this interval"):
            model.step_current(60., .055, 25.)
        with self.assertRaisesRegex(ROMDomainError, "settled"):
            model.step_park_current(60., .055, 24.)
        with patch.object(MaterialBatch, "park_scaled_defects", return_value=(1., 1.)):
            with self.assertRaisesRegex(ROMDomainError, "projected DFN"):
                model.step_park_current(60., .055, 25.)
        self.assertEqual(model.checkpoint(), before)
        for _ in range(2):
            model.step_park_current(60., .055, 25.)
        self.assertEqual(model.reanchor_count, 0)
        snapshot = model.runtime_snapshot()
        checkpoint = model.checkpoint()
        model.step_current(1., 1., 25.)
        self.assertEqual(model.reanchor_count, 1)
        with patch.object(MaterialBatch, "_state", side_effect=AssertionError("rollback rebuilt state")):
            model.restore_runtime(snapshot)
        self.assertEqual(model.checkpoint(), checkpoint)


if __name__ == "__main__":
    unittest.main()
