import os
from pathlib import Path
import unittest

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import casadi
import numpy as np
from scipy.sparse.linalg import spsolve

from echem.m50t_calibrated import build_calibrated_candidate
from echem.m50t_candidate import OPTIONS
from echem.m50t_conservative_electrolyte import (
    ConservativeM50TDFN, ELECTROLYTE_DOMAINS, ELECTROLYTE_FLUX, ORIGINAL_FLUX,
    conservative_electrolyte_identity, conservative_template_from,
)
from echem.shared_engine import SharedDFNTemplate


class CollectorFluxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        calibration = Path(__file__).resolve().parents[1] / "calibration/m50t_initial_state.json"
        parameters, identity = build_calibrated_candidate(calibration)
        mesh = {"x_n": 4, "x_s": 4, "x_p": 4, "r_n": 6,
                "r_n_prim": 6, "r_n_sec": 6, "r_p": 6}
        cls.original = SharedDFNTemplate(
            parameters, identity=identity, options=OPTIONS, mesh=mesh, empirical_aging=True,
            solver_settings={"options": {"num_threads": 1, "compile": False}},
        )
        cls.conservative = conservative_template_from(cls.original)

    def _evaluate(self, engine, model, variable):
        solution = engine._accepted_solution
        expression = model.get_processed_variable_or_event(variable)
        return np.asarray(expression.evaluate(solution.t[-1], y=solution.all_ys[-1][:, -1:],
                                              inputs=engine._inputs)).reshape(-1)

    def _inventory_rate(self, model, engine):
        t = float(engine._accepted_solution.t[-1])
        y = engine._accepted_solution.all_ys[-1][:, -1:]
        inputs = engine._inputs
        symbol = casadi.MX.sym("y", model.len_rhs_and_alg)
        lithium = model.get_processed_variable_or_event("Total lithium [mol]")
        grad = casadi.jacobian(lithium.to_casadi(t=t, y=symbol, inputs=inputs), symbol)
        derivative = np.asarray(casadi.Function("inventory_gradient", [symbol], [grad])(y)).ravel()
        rhs = model.concatenated_rhs.evaluate(t, y=y, inputs=inputs).ravel()
        mass = model.mass_matrix.entries[:model.len_rhs, :model.len_rhs]
        return float(derivative[:model.len_rhs] @ spsolve(mass, rhs))

    def test_removes_only_collector_flux_and_its_two_rhs_entries(self):
        cell = self.original.create_cell(capacity_scale=0.97)
        cell.step(1.0, 1.9, 25.0)
        old = cell.simulation.built_model
        new = self.conservative.prototype.simulation.built_model
        before = self._evaluate(cell, old, ELECTROLYTE_FLUX)
        after = self._evaluate(cell, new, ELECTROLYTE_FLUX)
        np.testing.assert_array_equal(self._evaluate(cell, new, ORIGINAL_FLUX), before)
        np.testing.assert_array_equal(after[1:-1], before[1:-1])
        np.testing.assert_array_equal(after[[0, -1]], [0.0, 0.0])
        self.assertGreater(np.max(np.abs(before[[0, -1]])), 1e-10)

        solution = cell._accepted_solution
        inputs = cell._inputs
        y = solution.all_ys[-1][:, -1:]
        t = solution.t[-1]
        before_rhs = old.concatenated_rhs.evaluate(t, y=y, inputs=inputs).ravel()
        after_rhs = new.concatenated_rhs.evaluate(t, y=y, inputs=inputs).ravel()
        electrolyte_state = next(
            key for key in old.y_slices if key.domain == ELECTROLYTE_DOMAINS
            and "Porosity times concentration" in key.name
        )
        position = old.y_slices[electrolyte_state][0]
        widths = cell.simulation.mesh[ELECTROLYTE_DOMAINS].d_edges
        scale = electrolyte_state.scale.evaluate(inputs=inputs)
        expected_change = np.zeros_like(before_rhs)
        expected_change[position.start] = -before[0] / (widths[0] * scale)
        expected_change[position.stop - 1] = before[-1] / (widths[-1] * scale)
        np.testing.assert_allclose(after_rhs - before_rhs, expected_change, atol=2e-13, rtol=0)
        np.testing.assert_array_equal(
            old.concatenated_algebraic.evaluate(t, y=y, inputs=inputs),
            new.concatenated_algebraic.evaluate(t, y=y, inputs=inputs),
        )
        self.assertGreater(abs(self._inventory_rate(old, cell)), 1e-10)
        self.assertLess(abs(self._inventory_rate(new, cell)), 1e-13)

    def test_short_signed_pulses_and_checkpoint_identity(self):
        original = self.original.create_cell()
        conservative = self.conservative.create_cell()
        old_checkpoint = original.checkpoint()
        self.assertIsNot(original.simulation, conservative.simulation)
        self.assertIsNot(self.original.lock, self.conservative.lock)
        self.assertEqual(original.identity, conservative.identity)
        self.assertEqual(conservative._fingerprint["conservative_electrolyte"],
                         conservative_electrolyte_identity())
        self.assertNotEqual(self.original.graph_signature, self.conservative.graph_signature)
        old = original.simulation.built_model
        new = conservative.simulation.built_model
        self.assertEqual([(event.name, event.event_type) for event in old.events],
                         [(event.name, event.event_type) for event in new.events])
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.conservative.create_cell(checkpoint=old_checkpoint)
        initial_inventory = self._evaluate(conservative, new, "Total lithium [mol]")[0]
        for current in (1.9, -1.1, 0.0):
            conservative.step(1.0, current, 25.0)
            self.assertAlmostEqual(self._evaluate(conservative, new, "Total lithium [mol]")[0],
                                   initial_inventory, delta=2e-13)
            np.testing.assert_array_equal(
                self._evaluate(conservative, new, ELECTROLYTE_FLUX)[[0, -1]], [0.0, 0.0]
            )
        self.assertEqual(original.checkpoint(), old_checkpoint)
        saved = conservative.checkpoint()
        self.assertEqual(self.conservative.create_cell(checkpoint=saved).checkpoint(), saved)

    def test_rejects_other_model_options(self):
        with self.assertRaisesRegex(ValueError, "M50T composite"):
            ConservativeM50TDFN()


if __name__ == "__main__":
    unittest.main()
