"""No-physics tests of optional ROM seeds at pack/process ownership boundaries.

The independent algebraic fixtures do not assess DFN accuracy or speed. They
verify that execution policy reaches both constructors without changing the
physical identity/checkpoint, and that every worker retry starts from the
parent's accepted prefix rather than a partially advanced scratch result.
"""
from __future__ import annotations

import copy
import os
import types
import unittest
from unittest.mock import patch

from echem.checkpoint import content_hash
from echem.engine import StepRejectedError
from echem.m50t_pack import M50TPack
from echem.m50t_rom_coupling import ROMAssistedParallelPack
from echem.weighted_parallel import WeightedParallelPack
import echem.m50t_parallel_worker as worker

from test_m50t_guarded_pack import MockTemplate


class CapturePool:
    def __init__(self, common, chunks):
        self.common = copy.deepcopy(common)
        self.chunks = copy.deepcopy(chunks)
        self.closed = False

    def close(self, terminate=False):
        self.closed = True


class ROMPackPolicyTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(series=12, parallel=32, modules=1, series_zones=3,
            series_grouping="guarded_module3", parallel_representatives=8,
            initial_soc_pct=60., initial_soc_spread_pct=2., seed=42,
            initial_temperature_c=25., initial_temperature_spread_c=1.,
            compile_solver=False, parallel_workers=1)
        self.parameters = {"Nominal cell capacity [A.h]": 5.}
        self.identity = {"mock": True}
        for item in (
            patch("echem.m50t_pack.SharedDFNTemplate", MockTemplate),
            patch("echem.m50t_pack.verify_template_backend", return_value={}),
            patch("echem.m50t_pack.build_calibrated_candidate",
                  return_value=(self.parameters, self.identity)),
            patch("echem.m50t_pack.M50TProcessPool", CapturePool),
        ):
            item.start()
            self.addCleanup(item.stop)

    def make(self, changes=None, checkpoint=None):
        pack = M50TPack(dict(self.config, **(changes or {})),
                        checkpoint=checkpoint, progress=lambda _: None)
        self.addCleanup(pack.close)
        return pack

    def worker_constructors(self, pack):
        pack._ensure_pool()
        pool = pack._pool
        descriptors = pool.chunks[0]
        # No native runtime is modified by this fixture. Test the actual worker
        # constructor and exact parent descriptor; all source engines are mocks.
        limiter = types.SimpleNamespace(threadpool_limits=lambda **_: object(),
                                        threadpool_info=lambda: [])
        with patch.dict(os.environ, {name: "1" for name in worker.THREAD_ENV}), \
             patch.dict("sys.modules", {"threadpoolctl": limiter}), \
             patch.object(worker, "activate_compile_policy"), \
             patch.object(worker, "build_calibrated_candidate",
                          return_value=(self.parameters, self.identity)), \
             patch.object(worker, "SharedDFNTemplate", MockTemplate), \
             patch.object(worker, "verify_template_backend", return_value={}), \
             patch.object(worker, "_ZONES", {}), \
             patch.object(worker, "_CELL_HASHES", {}), \
             patch.object(worker, "_RECEIPT", None), \
             patch.object(worker, "_THREAD_LIMITER", None):
            worker.initialize_zone_worker(pool.common, descriptors)
            zones = list(worker._ZONES.values())
            for descriptor, zone in zip(descriptors, zones, strict=True):
                self.assertEqual([content_hash(e._fingerprint) for e in zone.engines],
                                 [cell["fingerprint"] for cell in descriptor["cells"]])
                self.assertEqual(zone.voltage_tolerance_v,
                                 descriptor["circuit_options"]["voltage_tolerance_v"])
                self.assertEqual(zone.current_tolerance_a,
                                 descriptor["circuit_options"]["current_tolerance_a"])
            return zones

    def test_default_is_original_solver_in_serial_and_worker_constructors(self):
        pack = self.make(dict(parallel_workers=2))
        self.assertFalse(pack.execution_policy["ROM_current_seed_requested"])
        self.assertFalse(pack._worker_common["rom_current_predictor"])
        for zone in pack.zones + self.worker_constructors(pack):
            self.assertIs(type(zone), WeightedParallelPack)

    def test_opt_in_propagates_but_builds_no_chart_until_prediction(self):
        pack = self.make(dict(parallel_workers=2, rom_current_predictor=True))
        self.assertTrue(pack.execution_policy["ROM_current_seed_requested"])
        self.assertFalse(pack.execution_policy["ROM_physical_state_commits"])
        self.assertTrue(pack._worker_common["rom_current_predictor"])
        for zone in pack.zones + self.worker_constructors(pack):
            self.assertIs(type(zone), ROMAssistedParallelPack)
            self.assertEqual(zone.prediction_policy, "near_zero_expensive")
            self.assertIsNone(zone._rom_current_predictor)

    def test_execution_toggle_resumes_same_physical_checkpoint_and_identity(self):
        baseline = self.make()
        saved = baseline.checkpoint()
        resumed = self.make(dict(parallel_workers=2, rom_current_predictor=True,
                                 initial_soc_pct=83.), checkpoint=saved)
        self.assertEqual(resumed.signature, baseline.signature)
        self.assertEqual(resumed.mapping_sha256, baseline.mapping_sha256)
        self.assertEqual(resumed.state, baseline.state)
        self.assertEqual(resumed.checkpoint(), saved)
        self.assertEqual(resumed.initial_config["initial_soc_pct"], 60.)
        self.assertTrue(resumed.rom_current_predictor)
        self.assertEqual(resumed.parallel_workers, 2)
        # No ROM cache/chart/latent payload is added to accepted cell storage.
        self.assertEqual(set(resumed.checkpoint()), set(saved))

    def test_nonboolean_execution_flag_rejected_before_engine_creation(self):
        with patch("echem.m50t_pack.SharedDFNTemplate") as constructor:
            for value in (None, 0, 1, "false", "true"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    self.make(dict(rom_current_predictor=value))
            constructor.assert_not_called()


class WorkerPrefixTests(unittest.TestCase):
    def test_partial_scratch_failure_is_replaced_by_parent_prefix_on_retry(self):
        trace = []

        class Zone:
            def __init__(self, index):
                self.index = index
                self.value = -99
                self.last_diagnostics = {}

            def step_current(self, dt, current, ambient, **kwargs):
                trace.append(("step", self.index, self.value))
                if self.index == 1 and current == -1:
                    raise StepRejectedError("injected second scratch-zone rejection")
                self.value += 1
                self.last_diagnostics = {"from_parent": self.value - 1}
                return {"mean_heat_to_boundary_w_by_engine": [0.]}

        zones = {0: Zone(0), 1: Zone(1)}

        def prepare(zone, payload, fingerprints):
            trace.append(("prepare", zone.index, payload["value"]))
            return copy.deepcopy(payload)

        def commit(zone, staged):
            trace.append(("replace", zone.index, staged["value"]))
            zone.value = staged["value"]

        def jobs(current):
            return [dict(zone_id=index, accepted={"value": 5}, dt=1.,
                current_a=current, ambient_c=25., capacity_retention=[1.],
                extra_resistance_ohm=[0.], boundary_temperatures_c=[25.])
                for index in zones]

        with patch.object(worker, "_ZONES", zones), \
             patch.object(worker, "_CELL_HASHES", {0: [], 1: []}), \
             patch.object(worker, "prepare_zone", side_effect=prepare), \
             patch.object(worker, "commit_zone", side_effect=commit), \
             patch.object(worker, "export_zone",
                          side_effect=lambda zone, _: {"value": zone.value}):
            failed = worker.execute_zone_chunk(1, jobs(-1.))
            self.assertEqual(failed["status"], "rejected")
            self.assertEqual((zones[0].value, zones[1].value), (6, 5))
            trace.clear()
            success = worker.execute_zone_chunk(2, jobs(1.))
            self.assertEqual(success["status"], "completed")
            self.assertEqual([z["accepted"]["value"] for z in success["zones"]], [6, 6])
            self.assertEqual(trace[:4], [("prepare", 0, 5), ("prepare", 1, 5),
                                         ("replace", 0, 5), ("replace", 1, 5)])
            self.assertEqual([t for t in trace if t[0] == "step"],
                             [("step", 0, 5), ("step", 1, 5)])


if __name__ == "__main__":
    unittest.main()
