"""Short numerical/transactional tests; never run an aging or 100-cycle study."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import numpy as np
import pybamm

from echem.checkpoint import load_checkpoint, seal_checkpoint, write_checkpoint
from echem.engine import DFNCellEngine, StepRejectedError
from echem.parameters import (FIXTURE_CELL_NAME, bind_identity, load_parameter_manifest,
                              parameter_hash, validation_fixture_parameters)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "outputs" / "test_artifacts"
MESH = {"x_n": 5, "x_s": 4, "x_p": 5, "r_n": 6, "r_p": 6}


class DFNEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    def fixture(self, **kwargs):
        parameters, identity = validation_fixture_parameters()
        return DFNCellEngine(parameters, identity=identity, mesh=MESH, **kwargs)

    def test_real_dfn_charge_sign_thermal_and_electrolyte(self):
        discharge = self.fixture()
        charge = self.fixture()
        initial = discharge.state
        down = discharge.step(20.0, 2.0, 25.0)
        up = charge.step(20.0, -2.0, 25.0)
        self.assertLess(down["voltage_v"], initial["voltage_v"])
        self.assertGreater(up["voltage_v"], initial["voltage_v"])
        self.assertAlmostEqual(down["reference_soc"], 0.6 - 40 / (3600 * 5))
        self.assertAlmostEqual(up["reference_soc"], 0.6 + 40 / (3600 * 5))
        self.assertGreater(down["temperature_c"], 25.0)
        self.assertGreater(down["electrolyte_concentration_max_mol_m3"],
                           down["electrolyte_concentration_min_mol_m3"] + 1)
        self.assertIsNone(down["capacity_soh"])
        self.assertEqual(discharge.checkpoint()["fingerprint"]["model"], "PyBaMM lithium_ion.DFN")

    def test_full_dae_checkpoint_restart_with_plating(self):
        options = {"lithium plating": "partially reversible"}
        original = self.fixture(options=options)
        original.step(13.0, 1.0, 24.0)
        checkpoint = original.checkpoint()
        self.assertGreater(len(checkpoint["y"]), 100)
        self.assertEqual(len(checkpoint["y"]), len(checkpoint["yp"]))
        with tempfile.TemporaryDirectory(dir=ARTIFACT_ROOT) as folder:
            path = write_checkpoint(Path(folder) / "state.json", checkpoint)
            saved = load_checkpoint(path)
        restarted = self.fixture(options=options, checkpoint=saved)
        self.assertEqual(restarted.state, original.state)
        expected = original.step(17.0, -0.75, 27.0)
        actual = restarted.step(17.0, -0.75, 27.0)
        self.assertAlmostEqual(actual["voltage_v"], expected["voltage_v"], places=10)
        self.assertAlmostEqual(actual["temperature_c"], expected["temperature_c"], places=10)
        np.testing.assert_allclose(restarted.checkpoint()["y"], original.checkpoint()["y"],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(restarted.checkpoint()["yp"], original.checkpoint()["yp"],
                                   rtol=1e-9, atol=1e-10)
        self.assertEqual(actual["time_s"], 30.0)
        self.assertEqual(actual["counters"], expected["counters"])

    def test_e78_candidate_actual_cli_mesh_initialization_and_restart(self):
        # The target candidate's stiff plating initialization at r_n/r_p=12
        # exposed a failure that the smaller M50 numerical fixture cannot catch.
        # This is a construction/restart regression, not empirical validation.
        from echem.e78_parameters import build_e78_candidate

        parameters, identity, _ = build_e78_candidate(ROOT.parent / "ev_battery_simulator")
        settings = {"identity": identity, "initial_soc": 0.6, "initial_temperature_c": 20.0,
                    "options": {"lithium plating": "partially reversible"},
                    "mesh": {"x_n": 10, "x_s": 8, "x_p": 10, "r_n": 12, "r_p": 12},
                    "solver_settings": {"options": {"num_threads": 1}}}
        original = DFNCellEngine(parameters, **settings)
        initial = original.checkpoint()
        self.assertEqual(initial["time_s"], 0.0)
        self.assertEqual(initial["counters"]["accepted_steps"], 0)
        self.assertEqual(initial["state"]["reference_soc"], 0.6)
        self.assertEqual(initial["state"]["nominal_capacity_ah"], 78.0)
        self.assertEqual(len(initial["y"]), len(initial["yp"]))
        resting = DFNCellEngine(parameters, **settings)
        rest = resting.step(1.0, 0.0, 20.0)
        self.assertEqual(rest["time_s"], 1.0)
        self.assertEqual(rest["counters"]["throughput_ah"], 0.0)
        self.assertAlmostEqual(rest["reference_soc"], 0.6)
        original.step(5.0, 39.0, 20.0)
        restarted = DFNCellEngine(parameters, checkpoint=original.checkpoint(), **settings)
        for duration, current in ((25.0, 39.0), (10.0, 0.0), (20.0, -39.0)):
            expected = original.step(duration, current, 20.0)
            actual = restarted.step(duration, current, 20.0)
            self.assertAlmostEqual(actual["voltage_v"], expected["voltage_v"], places=9)
            np.testing.assert_allclose(restarted.checkpoint()["y"], original.checkpoint()["y"],
                                       rtol=1e-9, atol=1e-10)
        self.assertEqual(actual["time_s"], 60.0)
        self.assertEqual(actual["counters"], expected["counters"])
        self.assertIsNone(actual["capacity_soh"])

    def test_event_shortened_interval_never_commits_and_retry_uses_accepted_state(self):
        parameters, _ = validation_fixture_parameters()
        parameters.update({"Lower voltage cut-off [V]": 3.8})
        identity = {"cell_name": "cutoff_test_fixture", "provenance": "M50 numerical test only"}
        engine = DFNCellEngine(parameters, identity=identity, mesh=MESH)
        before = engine.checkpoint()
        with self.assertRaises(StepRejectedError):
            engine.step(1000, 1.0, 25.0)
        self.assertEqual(engine.checkpoint(), before)
        # Simulation.step has now cached a cutoff solution internally. The retry
        # must explicitly start from the engine's own t=0 accepted state.
        fresh = DFNCellEngine(parameters, identity=identity, mesh=MESH, checkpoint=before)
        actual = engine.step(2.0, 0.0, 25.0)
        expected = fresh.step(2.0, 0.0, 25.0)
        self.assertEqual(actual["time_s"], 2.0)
        np.testing.assert_allclose(engine.checkpoint()["y"], fresh.checkpoint()["y"],
                                   rtol=1e-10, atol=1e-10)
        self.assertEqual(actual["counters"], expected["counters"])

    def test_custom_parameter_object_is_used_and_unchanged(self):
        parameters, _ = validation_fixture_parameters()
        parameters.update({"Nominal cell capacity [A.h]": 7.3})
        before = parameter_hash(parameters)
        engine = DFNCellEngine(parameters, identity={"cell_name": "custom_numerical_fixture",
                               "provenance": {"purpose": "parameter propagation test"}}, mesh=MESH)
        result = engine.step(3.0, 0.5, 25.0)
        self.assertEqual(result["nominal_capacity_ah"], 7.3)
        self.assertAlmostEqual(result["reference_soc"], 0.6 - 1.5 / (3600 * 7.3))
        self.assertEqual(parameter_hash(parameters), before)
        self.assertEqual(engine.identity["parameter_sha256"], before)

    def test_checkpoint_rejects_wrong_parameters_mesh_and_tampering(self):
        original = self.fixture()
        checkpoint = original.checkpoint()
        parameters, identity = validation_fixture_parameters()
        parameters.update({"Nominal cell capacity [A.h]": 6.0})
        with self.assertRaisesRegex(ValueError, "does not match"):
            DFNCellEngine(parameters, identity=identity, mesh=MESH, checkpoint=checkpoint)
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.fixture(checkpoint=checkpoint, solver_settings={"rtol": 1e-6})
        changed = copy.deepcopy(checkpoint)
        changed["y"][0] += 1
        with self.assertRaisesRegex(ValueError, "digest"):
            self.fixture(checkpoint=changed)
        nonfinite = copy.deepcopy(checkpoint)
        nonfinite["yp"][0] = math.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            seal_checkpoint(nonfinite)

    def test_cycle_balanced_charge_cancellation_on_restore(self):
        # Observed ledger from cycle 75 of a native charge-balanced waveform.
        original = self.fixture()
        payload = original.checkpoint()
        payload["counters"].update(accepted_steps=7200, net_discharge_ah=0.0,
                                   charge_ah=187.79845638020777, discharge_ah=187.79845638021172,
                                   throughput_ah=375.5969127604186)
        restored = self.fixture(checkpoint=seal_checkpoint(payload))
        self.assertEqual(restored.state["counters"], payload["counters"])
        for name, change, expected in (("net_discharge_ah", 1e-7, "net charge"),
                                       ("throughput_ah", 1e-3, "throughput")):
            changed = copy.deepcopy(payload)
            changed["counters"][name] += change
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, expected):
                self.fixture(checkpoint=seal_checkpoint(changed))

    def test_function_content_is_bound_to_identity(self):
        def first(sto):
            return sto + 1

        def second(sto):
            return sto + 2

        parameters, _ = validation_fixture_parameters()
        parameters.update({"Negative electrode OCP [V]": first})
        identity = bind_identity(parameters, {"cell_name": "function_test", "provenance": "unit test"})
        parameters.update({"Negative electrode OCP [V]": second})
        with self.assertRaisesRegex(ValueError, "does not match"):
            bind_identity(parameters, identity)

    def test_manifest_cannot_relabel_m50_baseline_as_target(self):
        bad = {"schema_version": 1, "base_parameter_set": "OKane2022", "parameters": {},
               "identity": {"cell_name": "LG_E78", "validation_fixture": False,
                            "provenance": "not an E78 parameter set"}}
        good = copy.deepcopy(bad)
        good["identity"] = {"cell_name": FIXTURE_CELL_NAME, "validation_fixture": True,
                            "provenance": "PyBaMM OKane2022 numerical fixture"}
        with tempfile.TemporaryDirectory(dir=ARTIFACT_ROOT) as folder:
            path = Path(folder) / "manifest.json"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "explicit LG M50 fixture"):
                load_parameter_manifest(path)
            path.write_text(json.dumps(good), encoding="utf-8")
            parameters, identity = load_parameter_manifest(path)
        self.assertEqual(identity["cell_name"], FIXTURE_CELL_NAME)
        self.assertEqual(parameters["Nominal cell capacity [A.h]"], 5.0)

    def test_nonfinite_or_invalid_requests_leave_state_unchanged(self):
        engine = self.fixture()
        before = engine.checkpoint()
        for request in ((0, 1, 25), (1, math.nan, 25), (1, 1, -274)):
            with self.assertRaises(ValueError):
                engine.step(*request)
            self.assertEqual(engine.checkpoint(), before)


if __name__ == "__main__":
    unittest.main()
