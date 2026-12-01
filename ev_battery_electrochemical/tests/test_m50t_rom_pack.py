"""Circuit, ownership and restart invariants using an analytic local-ROM fixture."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np

from echem.checkpoint import content_hash, seal_checkpoint
from echem.engine import StepRejectedError
from echem.m50t_rom import ROMDomainError
from echem.m50t_rom_batch import BatchedLocalDFNROM
from echem.m50t_rom_pack import BatchedROMPack
from test_m50t_rom_batch import analytic_rom_rows


def analytic_pack():
    rows = analytic_rom_rows(48)
    batch = BatchedLocalDFNROM(rows)
    physical_ids = [[1], [2], list(range(3,13)), [13], [14], list(range(15,25))]
    multiplicities = [len(ids) for ids in physical_ids]
    zones = [SimpleNamespace(weights=np.full(8,4.), voltage_tolerance_v=1e-6,
        current_tolerance_a=1e-7, max_iterations=64, current_bound=12., slope_probe_a=.1)
        for _ in physical_ids]
    mapping = [dict(independent_engine_id=i+1, zone_id=i//8+1, module_id=i//24+1,
        represented_physical_cells=4*multiplicities[i//8]) for i in range(48)]
    source = SimpleNamespace(series=24,parallel=32,nmodules=2,series_zones=6,
        parallel_representatives=8,bus_resistance_ohm=.002,nominal_pack_ah=4.9*32,
        initial_age_days=0.,initial_efc=0.,series_per_module=12,mapping=mapping,
        mapping_sha256=content_hash(mapping),source_cell_ids=[str(i) for i in range(48)],
        zone_series_group_ids=physical_ids,zone_serial_multiplicities=multiplicities,
        series_grouping="guarded_module3",zones=zones,signature="analytic_only",
        base_extra_resistance_ohm=batch._anchor_extra_r.copy(),capacity_retention=batch._anchor_retention.copy(),
        resistance_growth_ohm=np.zeros(48),last_boundary_c=np.full(48,25.),
        time_s=0.,current_a=0.,charge_ah=0.,discharge_ah=0.,_metadata={"analytic_fixture":True})
    return BatchedROMPack(batch,source)


class ROMPackTests(unittest.TestCase):
    def setUp(self):
        self.pack = analytic_pack()

    def test_full_circuit_keeps_each_series_KCL_and_common_voltage(self):
        for current in (40.,-20.,0.,.1):
            state = self.pack.step(1.,current,25.)
            at = np.array([c["current_a"] for c in state["cells"]]).reshape(6,8)
            voltage = np.array([c["voltage_v"] for c in state["cells"]]).reshape(6,8)
            np.testing.assert_allclose(np.sum(self.pack.weights*at,axis=1),current,rtol=0,atol=1e-7)
            self.assertLessEqual(float(np.max(np.ptp(voltage,axis=1))),1e-6)
            self.assertAlmostEqual(state["pack_voltage_v"],sum(state["group_voltages_v"])-current*.002,places=12)
            self.assertEqual(len(state["group_voltages_v"]),24)
            self.assertEqual(self.pack.batch._revision,int(state["time_s"]))
        # At zero terminal current, parallel equalization remains possible.
        self.assertGreater(float(np.max(np.abs(at))),1e-6)
        self.assertGreater(float(np.max(np.ptp(self.pack.batch._z,axis=0))),1e-8)

    def test_scratch_previews_and_rejections_preserve_all_rows_and_pack(self):
        before = content_hash(self.pack.checkpoint())
        self.pack.preview_step_current(1.,40.,25.)
        self.pack.preview_step_current(1.,-20.,25.)
        self.assertEqual(content_hash(self.pack.checkpoint()),before)
        with self.assertRaises(StepRejectedError):self.pack.step(1.,200.,25.)
        with self.assertRaises(ROMDomainError):self.pack.step(1.,1.,25.,capacity_retention=1.)
        self.assertEqual(content_hash(self.pack.checkpoint()),before)

    def test_replacing_inner_receipt_cannot_commit_different_physical_rows(self):
        before = content_hash(self.pack.checkpoint())
        first = self.pack.preview_step_current(1.,40.,25.)
        another = self.pack.preview_step_current(1.,-20.,25.)
        first["batch"] = another["batch"]
        with self.assertRaises(ValueError):self.pack.commit_preview(first)
        self.assertEqual(content_hash(self.pack.checkpoint()),before)

    def test_in_process_rollback_preserves_state_and_invalidates_trials(self):
        before = self.pack.checkpoint()
        saved = self.pack._trusted_runtime_snapshot()
        stale = self.pack.preview_step_current(1., 15., 25.)
        expected = self.pack.step(1., -20., 25.)
        self.pack._restore_trusted_runtime(saved)
        self.assertEqual(self.pack.checkpoint(), before)
        with self.assertRaises(ValueError):
            self.pack.commit_preview(stale)
        with self.assertRaises(ValueError):
            self.pack.batch.commit_preview(stale["batch"])
        self.assertEqual(self.pack.step(1., -20., 25.), expected)

    def test_physical_series_heat_weights_are_applied_once(self):
        trial = self.pack.preview_step_current(2.,40.,25.)
        heat = trial["batch"]["mean_heat_to_boundary_w"]
        expected = sum(m["represented_physical_cells"]*v for m,v in zip(self.pack.mapping,heat))
        self.assertAlmostEqual(trial["diagnostics"]["mean_heat_to_boundary_w_total"],expected,places=12)
        self.assertEqual(sum(m["represented_physical_cells"] for m in self.pack.mapping),24*32)

    def test_power_controller_advances_one_interval_with_same_target_tolerance(self):
        before = self.pack.batch._counters[:,0].copy()
        state = self.pack.step_power(1.,4000.,25.)
        self.assertLessEqual(abs(state["pack_voltage_v"]*state["pack_current_a"]-4000.),4.)
        np.testing.assert_array_equal(self.pack.batch._counters[:,0],before+1)
        self.assertEqual(state["time_s"],1.)

    def test_checkpoint_replay_and_invalid_restore_are_atomic(self):
        self.pack.step(1.,40.,25.)
        saved = self.pack.checkpoint()
        expected = self.pack.step(1.,-20.,25.)
        self.pack.restore_checkpoint(saved)
        actual = self.pack.step(1.,-20.,25.)
        self.assertEqual(actual,expected)
        before = content_hash(self.pack.checkpoint())
        invalid = copy.deepcopy(self.pack.runtime_snapshot())
        invalid["fields"][1] += 1.
        with self.assertRaises(ValueError):self.pack.restore_runtime(invalid)
        self.assertEqual(content_hash(self.pack.checkpoint()),before)
        invalid = copy.deepcopy(self.pack.runtime_snapshot())
        invalid["fields"][3] += .01
        with self.assertRaises(ValueError):self.pack.restore_runtime(invalid)
        self.assertEqual(content_hash(self.pack.checkpoint()),before)
        invalid = copy.deepcopy(self.pack.checkpoint())
        invalid["state"]["batch"]["z"][0][0] += .001
        invalid = seal_checkpoint({k:v for k,v in invalid.items() if k != "checksum"})
        with self.assertRaises(ValueError):self.pack.restore_checkpoint(invalid)
        self.assertEqual(content_hash(self.pack.checkpoint()),before)


if __name__ == "__main__":unittest.main()
