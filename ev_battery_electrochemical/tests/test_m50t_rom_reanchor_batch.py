"""Reanchor continuity, input conventions and restart using analytic rows."""
import copy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

import numpy as np
import pybamm

from echem.checkpoint import content_hash, seal_checkpoint
from echem.engine import AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT
from echem.m50t_rom import ROMDomain, ROMDomainError
from echem.m50t_rom_batch import COUNTER_NAMES, _array_digest
from echem.m50t_rom_reanchor_batch import build_reanchored_batch, restore_reanchored_batch


NAMES = (CURRENT_INPUT, AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT)
DOMAIN = ROMDomain(current_min_a=-12., current_max_a=12., temperature_radius_c=8.)


class AnalyticLocal:
    """Use a source-shaped carrier while giving every row its own memory."""
    @classmethod
    def from_cell(cls, carrier, *, order, domain, forcing_currents_a, anchor_current_a, compile_online):
        return cls(carrier, order, domain, anchor_current_a)

    def __init__(self, carrier, order, domain, anchor_current):
        self.carrier = carrier
        self._anchor_x = np.asarray(carrier._accepted_solution.all_ys[-1])[:3, -1].copy()
        self.order = order
        self.domain = domain
        self.linearization_current = anchor_current
        self.identity = content_hash(dict(carrier=carrier._fingerprint, x=self._anchor_x.tolist(),
            order=order, domain=asdict(domain), anchor_current=anchor_current))


class AnalyticBatch:
    def __init__(self, locals_, backend=None):
        self.array_backend = backend
        self.locals = locals_
        sources = [local.carrier for local in locals_]
        self.count = len(sources)
        self._nd, self._na = 3, 1
        self._input_names = NAMES
        self.order = locals_[0].order
        self._anchor_x = np.stack([local._anchor_x for local in locals_])
        self._full_x = self._anchor_x.copy()
        self._u = np.array([[source._inputs[name] for name in NAMES] for source in sources])
        self._counters = np.array([[source._counters[name] for name in COUNTER_NAMES] for source in sources])
        self._times = np.array([source._accepted_solution.t[-1] for source in sources])
        self._revision = 0
        for name in ("nominal_capacity_ah", "initial_soc", "base_interfaces", "base_contact_ohm"):
            setattr(self, name, np.array([getattr(source, name) for source in sources]))
        for name in asdict(DOMAIN):
            setattr(self, "_domain_" + name, np.array([getattr(local.domain, name) for local in locals_]))
        self.identity = dict(source_graph_sha256="analytic_area_dependent_inventory")
        self._fingerprint = content_hash([local.identity for local in locals_])

    def runtime_snapshot(self):
        return dict(z=self._full_x.copy(), inputs=self._u.copy(), counters=self._counters.copy(),
                    times=self._times.copy(), revision=self._revision)

    def reconstruct_full_states(self):
        z = self._consistent(self._full_x, self._u, np.zeros((self.count, 1)))
        return np.column_stack((self._full_x, z))

    def _consistent(self, x, inputs, guess):
        current, boundary, area, _ = inputs.T
        return (current / area + .01 * (boundary - x[:, 1]))[:, None]

    def _mapped(self, name, y, inputs):
        current, _, area, resistance = inputs.T
        if name == "_observer":
            values = np.zeros((self.count, 10))
            values[:, 0] = 3.6 + .001 * y[:, 0] - .03 * y[:, 3] - resistance * current
            values[:, 1] = y[:, 1]
            return values
        if name == "_inventory":
            negative = area * y[:, 0] * .001
            positive = area * y[:, 2] * .001
            electrolyte = np.ones(self.count) * .02
            return np.column_stack((negative + positive + electrolyte, negative, positive, electrolyte))
        raise KeyError(name)

    @property
    def state(self):
        observations = self._mapped("_observer", self.reconstruct_full_states(), self._u)
        return dict(voltage_v=observations[:, 0], temperature_c=observations[:, 1] - 273.15,
                    reference_soc=self.initial_soc - self._counters[:, 1] / self.nominal_capacity_ah)


def fixture():
    model = pybamm.BaseModel()
    model.len_rhs, model.len_alg = 3, 1
    sources = []
    for row in range(2):
        initial = np.array([80. + row, 298.15, 12., 0.])
        inputs = dict(zip(NAMES, [0., 298.15, 1.1 + .1 * row, .001 + .001 * row], strict=True))
        counters = dict.fromkeys(COUNTER_NAMES, 0.)
        source = SimpleNamespace(template=SimpleNamespace(input_names=NAMES),
            simulation=SimpleNamespace(built_model=model), nominal_capacity_ah=5. + .02 * row,
            initial_soc=.7, base_interfaces=inputs[AREA_INPUT], base_contact_ohm=inputs[CONTACT_INPUT],
            _fingerprint=dict(row=row, graph="analytic"), _inputs=inputs, _counters=counters,
            _accepted_solution=pybamm.Solution([np.array([0.])], [initial[:, None]], model, inputs))
        sources.append(source)
    batch = AnalyticBatch([AnalyticLocal(source, 2, DOMAIN, 0.) for source in sources], object())
    batch._full_x += np.array([[3., 1., 1.], [-2., .5, 3.]])
    batch._u[:, 0] = [2., -1.]
    batch._times[:] = 325.5
    counter_rows = [dict(accepted_steps=25., net_discharge_ah=.4, charge_ah=.1, discharge_ah=.5, throughput_ah=.6),
                    dict(accepted_steps=25., net_discharge_ah=-.25, charge_ah=.5, discharge_ah=.25, throughput_ah=.75)]
    batch._counters[:] = [[row[name] for name in COUNTER_NAMES] for row in counter_rows]
    batch._revision = 25
    return batch, sources


class BatchReanchorTests(unittest.TestCase):
    def test_material_and_ambient_change_preserves_every_differential_state_and_counter(self):
        old, sources = fixture()
        before = old.runtime_snapshot()
        new, receipt, payload = build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
            capacity_retention=[.96, .98], extra_resistance_ohm=[.002, .003],
            boundary_temperatures_c=[28., 27.], anchor_current_a=[1.5, -2.], forcing_currents_a=(-8., 0., 8.))
        self.assertEqual(_array_digest(old.runtime_snapshot()), _array_digest(before))
        np.testing.assert_array_equal(new._anchor_x, old._full_x)
        np.testing.assert_array_equal(new._counters, before["counters"])
        np.testing.assert_array_equal(new._counters[:, COUNTER_NAMES.index("net_discharge_ah")], [.4, -.25])
        np.testing.assert_array_equal(new._times, before["times"])
        np.testing.assert_array_equal(new.state["reference_soc"], old.state["reference_soc"])
        np.testing.assert_array_equal(new.state["temperature_c"], old.state["temperature_c"])
        np.testing.assert_array_equal(new._u[:, 0], old._u[:, 0])
        np.testing.assert_array_equal(new._u[:, 2], old.base_interfaces * [.96, .98])
        np.testing.assert_array_equal(new._u[:, 3], old.base_contact_ohm + [.002, .003])
        self.assertEqual(new._revision, 25)
        self.assertIs(new.array_backend, old.array_backend)
        self.assertTrue(receipt["compiled_backend_reused"])
        self.assertTrue(np.all(np.asarray(receipt["input_definition_inventory_change_mol"])[:, 0] < 0))
        np.testing.assert_array_equal(receipt["reconstruction_inventory_residual_mol"], np.zeros((2, 4)))
        self.assertEqual(payload["linearization_current_a"], [1.5, -2.])
        self.assertEqual(payload["forcing_currents_a"], [-8., 0., 8.])

    def test_horizon_reanchor_keeps_voltage_and_inventory_at_identical_inputs(self):
        old, sources = fixture()
        new, receipt, _ = build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
            capacity_retention=1., extra_resistance_ohm=0.)
        np.testing.assert_array_equal(new.reconstruct_full_states(), old.reconstruct_full_states())
        np.testing.assert_array_equal(receipt["voltage_change_under_requested_inputs_v"], [0., 0.])
        np.testing.assert_array_equal(receipt["input_definition_inventory_change_mol"], np.zeros((2, 4)))
        self.assertEqual([row.linearization_current for row in new.locals], [2., -1.])

    def test_durable_restart_rebuilds_exact_anchor_after_original_source_moves(self):
        old, sources = fixture()
        new, _, payload = build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
            capacity_retention=.97, extra_resistance_ohm=.002)
        # Carrier construction must read only the payload, even if the source
        # teacher changes its live accepted state after the anchor was saved.
        sources[0]._accepted_solution = pybamm.Solution([np.array([999.])],
            [np.full((4, 1), 77.)], sources[0].simulation.built_model, sources[0]._inputs)
        restored = restore_reanchored_batch(payload, sources, local_factory=AnalyticLocal,
            batch_factory=lambda locals_: AnalyticBatch(locals_, old.array_backend))
        self.assertEqual(restored._fingerprint, new._fingerprint)
        self.assertEqual(_array_digest(restored.runtime_snapshot()), _array_digest(new.runtime_snapshot()))
        self.assertIs(restored.array_backend, old.array_backend)
        with self.assertRaisesRegex(ValueError, "identity or order"):
            restore_reanchored_batch(payload, sources[::-1], local_factory=AnalyticLocal,
                batch_factory=AnalyticBatch)

    def test_corruption_and_changed_rebuild_are_rejected(self):
        old, sources = fixture()
        _, _, payload = build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
            capacity_retention=.97, extra_resistance_ohm=.002)
        changed = copy.deepcopy(payload)
        changed["full_y"][0][0] += 1.
        with self.assertRaisesRegex(ValueError, "digest"):
            restore_reanchored_batch(changed, sources, local_factory=AnalyticLocal, batch_factory=AnalyticBatch)
        with self.assertRaisesRegex(ValueError, "operators differ"):
            restore_reanchored_batch(seal_checkpoint(changed), sources,
                local_factory=AnalyticLocal, batch_factory=AnalyticBatch)

    def test_rejected_inputs_or_hidden_memory_reset_leave_old_prefix_intact(self):
        old, sources = fixture()
        before = _array_digest(old.runtime_snapshot())

        class ResettingFactory(AnalyticLocal):
            @classmethod
            def from_cell(cls, carrier, **kwargs):
                local = super().from_cell(carrier, **kwargs)
                local._anchor_x[-1] = 0.
                return local

        with self.assertRaisesRegex(ROMDomainError, "concentrations or thermal"):
            build_reanchored_batch(old, sources, local_factory=ResettingFactory,
                capacity_retention=.98, extra_resistance_ohm=.001)
        with self.assertRaisesRegex(ValueError, "material bounds"):
            build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
                capacity_retention=.02, extra_resistance_ohm=.001)
        with self.assertRaisesRegex(ROMDomainError, "current leaves"):
            build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
                capacity_retention=.98, extra_resistance_ohm=.001, anchor_current_a=13.)
        self.assertEqual(_array_digest(old.runtime_snapshot()), before)

    def test_long_counter_rounding_is_validated_at_throughput_scale_without_rewriting(self):
        old, sources = fixture()
        row = dict(accepted_steps=100000., net_discharge_ah=.0000010001, charge_ah=900.,
                   discharge_ah=900.000001, throughput_ah=1800.0000010001)
        old._counters[0] = [row[name] for name in COUNTER_NAMES]
        new, _, _ = build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
            capacity_retention=.98, extra_resistance_ohm=.001)
        np.testing.assert_array_equal(new._counters[0], old._counters[0])
        old._counters[0, COUNTER_NAMES.index("net_discharge_ah")] += .01
        with self.assertRaisesRegex(ValueError, "invalid Ah counters"):
            build_reanchored_batch(old, sources, local_factory=AnalyticLocal,
                capacity_retention=.98, extra_resistance_ohm=.001)


if __name__ == "__main__":
    unittest.main()
