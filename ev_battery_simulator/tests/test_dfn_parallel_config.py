"""Execution-policy validation and adapter forwarding without DFN integration."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsim.config import ROOT, ConfigError, validate_config
from evsim.dfn_pack import LegacyDFNPack
from evsim.web_config import from_web


def config(name="id3_dfn.json"):
    value = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8-sig"))
    # Tests choose their own execution policy, independently of host defaults.
    value["battery"].pop("dfn_parallel_workers", None)
    value["phases"] = [{"name": "rest", "mode": "rest", "duration_s": 1,
                        "ambient_temperature_c": 20}]
    if value["battery"]["model"] == "DFN":
        value["battery"].update(series_groups=1, parallel_cells=2, modules=1)
    return value


class FakeDFNPack:
    """Only the initialization attributes read by LegacyDFNPack are supplied."""
    def __init__(self, requested, checkpoint=None, progress=None):
        self.config = deepcopy(requested)
        self.received_checkpoint = deepcopy(checkpoint)
        self.close_calls = 0
        count=requested['series']*requested['parallel']
        self.source_cell_ids = list(range(1,count+1))
        self.engines = [SimpleNamespace(nominal_capacity_ah=78.0) for _ in range(count)]
        self._metadata = {"variation": "test", "variation_source_sha256": "test"}
        self._area_resistance = None
        self.aging = {"capacity_ratio": 1.0, "in_domain": True,
                      "resistance_usable_as_cell_aging": False}
        self.state = {"pack_voltage_v": 3.7*requested['series'], "cells": [{
            "cell_id": i+1, "series_group": i//requested['parallel']+1,
            "parallel_branch": i%requested['parallel']+1, "module_id": 1,
            "independent_engine_id": i+1, "soc_pct": requested["initial_soc_pct"],
            "voltage_v": 3.7} for i in range(count)]}

    def checkpoint(self):
        return {"saved_electrochemical_state": "preserved"}

    def close(self):
        self.close_calls += 1


class ParallelConfigTests(unittest.TestCase):
    def test_parallel_process_policy_rejects_single_branch(self):
        value=config()
        value['battery'].update(parallel_cells=1,dfn_parallel_workers=2)
        with self.assertRaises(ConfigError):
            validate_config(value)

    def test_omitted_policy_preserves_existing_config_shape(self):
        value = config()
        self.assertEqual(validate_config(value), value)
        self.assertNotIn("dfn_parallel_workers", value["battery"])

    def test_full_dfn_accepts_integer_worker_bounds_and_implicit_full(self):
        for workers in (1, 2, 32):
            for resolution in (None, "full"):
                value = config()
                value["battery"]["dfn_parallel_workers"] = workers
                if resolution is not None:
                    value["battery"]["dfn_resolution"] = resolution
                with self.subTest(workers=workers, resolution=resolution):
                    self.assertEqual(validate_config(value)["battery"]["dfn_parallel_workers"], workers)

    def test_non_integer_boolean_and_out_of_range_workers_are_rejected(self):
        for workers in (True, False, 0, -1, 33, 1.0, 2.0, "2", None):
            value = config()
            value["battery"]["dfn_parallel_workers"] = workers
            with self.subTest(workers=workers), self.assertRaises(ConfigError):
                validate_config(value)

    def test_multiple_workers_require_full_dfn(self):
        for resolution in ("modules", "representative"):
            value = config()
            value["battery"].update(dfn_resolution=resolution, dfn_parallel_workers=2)
            with self.subTest(resolution=resolution), self.assertRaises(ConfigError):
                validate_config(value)
        for name in ("default.json", "id3_realistic.json"):
            value = config(name)
            value["battery"]["dfn_parallel_workers"] = 2
            with self.subTest(model=value["battery"]["model"]), self.assertRaises(ConfigError):
                validate_config(value)

    def test_serial_setting_does_not_restrict_existing_model_resolutions(self):
        for resolution in ("modules", "representative"):
            value = config()
            value["battery"].update(dfn_resolution=resolution, dfn_parallel_workers=1)
            self.assertEqual(validate_config(value)["battery"]["dfn_resolution"], resolution)
        for name in ("default.json", "id3_realistic.json"):
            value = config(name)
            value["battery"]["dfn_parallel_workers"] = 1
            self.assertEqual(validate_config(value)["battery"]["dfn_parallel_workers"], 1)


class ParallelWebConfigTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        (self.root / "configs").mkdir()
        for name in ("id3_calibrated.json", "id3_dfn.json"):
            (self.root / "configs" / name).write_bytes((ROOT / "configs" / name).read_bytes())
        self.defaults = json.loads((self.root / "configs/id3_dfn.json").read_text(encoding="utf-8-sig"))
        self.defaults["battery"].pop("dfn_parallel_workers", None)
        self.save_defaults()
        patch("evsim.web_config.ROOT", self.root).start()
        self.addCleanup(patch.stopall)
        self.payload = dict(interface_version=3, driving_mode="general", distance_km=.05,
            speed_kph=20, park_time=0, park_unit="minutes", temperature_c=20,
            initial_soc_pct=60, hard_acceleration_count=0, hard_braking_count=0, seed=42)

    def save_defaults(self):
        (self.root / "configs/id3_dfn.json").write_text(json.dumps(self.defaults), encoding="utf-8")

    def test_ui_preserves_omitted_execution_policy(self):
        result = from_web(self.payload)
        self.assertEqual(result["battery"]["model"], "DFN")
        self.assertNotIn("dfn_parallel_workers", result["battery"])

    def test_ui_forwards_only_validated_worker_policy(self):
        baseline = from_web(self.payload)
        self.defaults["battery"].update(dfn_parallel_workers=4, initial_soc_pct=80,
                                        initial_temperature_c=-5)
        self.defaults["vehicle"]["mass_kg"] = 4000
        self.save_defaults()
        result = from_web(self.payload)
        self.assertEqual(result["battery"].pop("dfn_parallel_workers"), 4)
        self.assertEqual(result, baseline)

    def test_ui_rejects_invalid_default_worker_policy(self):
        for workers in (True, 0, 33, "4"):
            self.defaults["battery"]["dfn_parallel_workers"] = workers
            self.save_defaults()
            with self.subTest(workers=workers), self.assertRaises(ConfigError):
                from_web(self.payload)


class ParallelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.factory = patch("evsim.dfn_pack.DFNPack", side_effect=FakeDFNPack).start()
        self.addCleanup(patch.stopall)
        patch("evsim.dfn_pack.cooling_power", return_value={"test_command": True}).start()

    def make_pack(self, workers=None, checkpoint=None, initial_soc=None):
        value = config()
        if workers is not None:
            value["battery"]["dfn_parallel_workers"] = workers
        if initial_soc is not None:
            value["battery"]["initial_soc_pct"] = initial_soc
        pack = LegacyDFNPack(validate_config(value), progress=lambda _: None,
                             checkpoint=checkpoint)
        self.addCleanup(pack.close)
        return pack

    def test_default_and_explicit_serial_keep_legacy_inner_configuration(self):
        for workers in (None, 1):
            pack = self.make_pack(workers)
            with self.subTest(workers=workers):
                self.assertNotIn("parallel_workers", pack.initial_dfn_config)
                self.assertNotIn("parallel_workers", pack.inner.config)
                self.assertNotIn("dfn_parallel_workers", pack.identity)

    def test_parallel_forwarding_does_not_change_physical_identity(self):
        serial = self.make_pack()
        parallel = self.make_pack(4)
        self.assertEqual(parallel.inner.config["parallel_workers"], 4)
        self.assertEqual(serial.identity, parallel.identity)
        serial_request = deepcopy(serial.initial_dfn_config)
        parallel_request = deepcopy(parallel.initial_dfn_config)
        parallel_request.pop("parallel_workers")
        self.assertEqual(serial_request, parallel_request)

    def test_resume_serial_to_parallel_preserves_original_physical_initialization(self):
        saved = self.make_pack().checkpoint()
        saved_copy = deepcopy(saved)
        resumed = self.make_pack(3, saved, initial_soc=80)
        self.assertEqual(resumed.inner.config["parallel_workers"], 3)
        self.assertEqual(resumed.inner.config["initial_soc_pct"], saved["initial_dfn_config"]["initial_soc_pct"])
        self.assertEqual(resumed.inner.received_checkpoint, saved["dfn"])
        self.assertEqual(resumed.identity, saved["identity"])
        self.assertEqual(saved, saved_copy)

    def test_resume_uses_current_policy_instead_of_saved_worker_count(self):
        saved = self.make_pack(4).checkpoint()
        saved_copy = deepcopy(saved)
        for workers in (None, 1, 2):
            resumed = self.make_pack(workers, saved)
            with self.subTest(workers=workers):
                if workers in (None, 1):
                    self.assertNotIn("parallel_workers", resumed.initial_dfn_config)
                    self.assertNotIn("parallel_workers", resumed.inner.config)
                else:
                    self.assertEqual(resumed.inner.config["parallel_workers"], 2)
                self.assertEqual(resumed.inner.received_checkpoint, saved["dfn"])
                self.assertEqual(resumed.identity, saved["identity"])
        self.assertEqual(saved, saved_copy)

    def test_close_forwards_to_inner_pack_without_changing_state(self):
        pack = self.make_pack(2)
        saved = pack.checkpoint()
        pack.close()
        self.assertEqual(pack.inner.close_calls, 1)
        self.assertEqual(pack.checkpoint(), saved)


if __name__ == "__main__":
    unittest.main()
