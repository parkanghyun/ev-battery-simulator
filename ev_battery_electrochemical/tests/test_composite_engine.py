"""Short composite DFN state/restart regression; no lifetime experiment."""
import os
import unittest

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import numpy as np

from echem.engine import DFNCellEngine
from echem.m50t_candidate import MESH, OPTIONS, build_candidate
from echem.shared_engine import SharedDFNTemplate


class CompositeEngineTests(unittest.TestCase):
    def test_composite_dfn_shared_state_and_checkpoint_restart(self):
        parameters, identity = build_candidate()
        common = dict(options=OPTIONS, mesh=MESH, empirical_aging=True,
                      initial_soc=.6, initial_temperature_c=25.,
                      solver_settings={"options": {"num_threads": 1}})
        template = SharedDFNTemplate(parameters, identity=identity, **common)
        a, b = template.create_cell(), template.create_cell(capacity_scale=.98)
        before = b.checkpoint()
        a.step(2., 2.5, 25.)
        self.assertEqual(b.checkpoint(), before)
        self.assertGreater(len(a.checkpoint()["y"]), 300)
        saved = a.checkpoint()
        restored = template.create_cell(checkpoint=saved)
        independent = DFNCellEngine(parameters, identity=identity, **common)
        independent.step(2., 2.5, 25.)
        expected = a.step(3., -1., 25.)
        for engine in (restored, independent):
            actual = engine.step(3., -1., 25.)
            self.assertAlmostEqual(actual["voltage_v"], expected["voltage_v"], delta=2e-6)
            self.assertAlmostEqual(actual["temperature_c"], expected["temperature_c"], delta=2e-6)
            np.testing.assert_allclose(engine.checkpoint()["y"], a.checkpoint()["y"], rtol=1e-6, atol=1e-7)
        self.assertIsNone(expected["capacity_soh"])
        self.assertEqual(identity["calibration_status"], "not_calibrated_to_M50T_pack_or_lifetime")
        self.assertEqual(expected["_diagnostics"]["side_reaction_capacity_loss_ah"], 0.)


if __name__ == "__main__":
    unittest.main()
