"""Circuit, charge, thermal-policy and native-PyBaMM equivalence checks."""
import copy
import unittest
import numpy as np
import pybamm

from evsim.config import ROOT, read_config
from evsim.cell_pack import CellResolvedPack
from evsim import id3
from evsim.operating import cooling_power


def config(variation=True, temperature=25):
    c = read_config(ROOT / "configs/id3_calibrated.json")
    c["battery"]["cell_variation_enabled"] = variation
    c["battery"]["initial_temperature_c"] = temperature
    return c


class CellResolvedPackTests(unittest.TestCase):
    def test_real_cells_parallel_kcl_common_voltage_and_charge_conservation(self):
        p = CellResolvedPack(config(), progress=lambda *_: None)
        before = np.array([c["soc_pct"] for c in p.state["cells"]])
        for _ in range(10):
            p.step(1, 120, 25, mode="drive")
        cells = p.state["cells"]
        self.assertEqual(len(cells), 216)
        currents = np.array([c["current_a"] for c in cells]).reshape(108, 2)
        volts = np.array([c["voltage_v"] for c in cells]).reshape(108, 2)
        np.testing.assert_allclose(currents.sum(axis=1), 120, atol=2e-9, rtol=0)
        np.testing.assert_allclose(volts[:, 0], volts[:, 1], atol=1e-12, rtol=0)
        self.assertGreater(float(np.ptp(currents[:, 0])), .01)
        self.assertGreater(float(np.ptp(p.capacities_ah)), .1)
        self.assertAlmostEqual(p.state["pack_voltage_v"],
                               sum(p.state["group_voltages_v"]), places=9)
        after = np.array([c["soc_pct"] for c in cells])
        total_extracted_ah = np.sum((before - after) / 100 * p.capacities_ah)
        self.assertAlmostEqual(total_extracted_ah, 108 * 120 * 10 / 3600, places=7)
        self.assertGreater(p.state["physical_cell_temperature_max_c"] -
                           p.state["physical_cell_temperature_min_c"], 1e-5)
        np.testing.assert_allclose(p._latest("Group voltage [V]"),
                                   p.state["group_voltages_v"], atol=2e-11, rtol=0)

    def test_seeded_measured_cohort_preserves_mean_and_pairs(self):
        a = CellResolvedPack(config(), progress=lambda *_: None)
        b = CellResolvedPack(config(), progress=lambda *_: None)
        self.assertEqual(a.cell_parameters, b.cell_parameters)
        self.assertAlmostEqual(float(np.mean(a.capacities_ah)), 78, places=10)
        for j in range(9):
            ids = a.source_cell_ids[j * 24:(j + 1) * 24]
            self.assertEqual(len(set(ids)), 24)
        self.assertEqual(a.variation_provenance["method"],
                         "measured_24_cell_cohort_permutation_relative_scatter")

    def test_rest_never_commands_active_heat_rejection_or_cooling_electricity(self):
        p = CellResolvedPack(config(temperature=35), progress=lambda *_: None)
        initial = p.state["physical_cell_temperature_max_c"]
        p.step(30, .06, 25, mode="rest")
        command = p.last_cooling_command
        self.assertEqual(command["pack_heat_rejection_w"], 0)
        self.assertEqual(command["cooling_electric_power_w"], 0)
        self.assertTrue(all(q == 0 for q in command["heat_rejection_per_node_w"]))
        self.assertLess(p.state["physical_cell_temperature_max_c"], initial)

    def test_cooling_held_per_node_matches_electrical_policy(self):
        c = config(temperature=35)
        c["battery"]["initial_module_temperature_offsets_c"] = list(np.linspace(-2, 2, 9))
        p = CellResolvedPack(c, progress=lambda *_: None)
        expected = cooling_power("drive", p.state, c)
        p.step(1, 30, 25, mode="drive")
        actual = p.last_cooling_command
        self.assertEqual(actual["heat_rejection_per_node_w"],
                         expected["heat_rejection_per_node_w"])
        self.assertAlmostEqual(actual["cooling_electric_power_w"] * actual["cop"],
                               actual["pack_heat_rejection_w"], places=9)
        self.assertGreater(actual["pack_heat_rejection_w"], 0)

    def test_homogeneous_limit_matches_native_pybamm_thevenin(self):
        c = config(variation=False, temperature=15)
        pack = CellResolvedPack(c, progress=lambda *_: None)
        bms = id3.bms_data()
        z = bms["physical_soc_low"] + bms["physical_soc_span"] * .6
        params = id3.parameters(z, 15, 10, pack.thermal_parameters)
        native = pybamm.Simulation(
            id3.make_model(), parameter_values=params,
            solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-7,
                                     options={"num_threads": 1}))
        native.solve([0, 1e-6], inputs={"Current function [A]": 0, "Ambient temperature [K]": 288.15})
        for _ in range(15):
            pack.step(1, 60, 15, mode="drive")
            result = native.step(1, save=False, inputs={
                "Current function [A]": 30, "Ambient temperature [K]": 288.15})
        native_v = float(np.asarray(result["Voltage [V]"].entries).reshape(-1)[-1])
        native_t = float(np.asarray(result["Cell temperature [degC]"].entries).reshape(-1)[-1])
        self.assertAlmostEqual(pack.state["pack_voltage_v"] / 108, native_v, places=5)
        self.assertAlmostEqual(pack.state["modules"][0]["temperature_c"], native_t, places=4)


if __name__ == "__main__":
    unittest.main()
