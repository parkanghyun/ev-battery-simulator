"""Physical pack conservation and transactional DFN integration checks."""
import copy
import unittest
import numpy as np

from echem.bms import BmsSohEstimator
from echem.engine import DFNCellEngine, StepRejectedError
from echem.e78_parameters import build_e78_candidate
from echem.pack import DFNPack, ROOT

MESH = {"x_n": 5, "x_s": 4, "x_p": 5, "r_n": 6, "r_p": 6}


class PackTests(unittest.TestCase):
    def config(self, **kw):
        return dict(series=2, parallel=2, modules=1, resolution="full", initial_soc_pct=60,
                    initial_temperature_c=20, aging_enabled=False, dynamic_fit=False, mesh=MESH, **kw)

    def test_parallel_conservation_actual_dfn_and_full_restart(self):
        config = self.config()
        p = DFNPack(config, progress=lambda _: None)
        s = p.step_power(5, 400, 20, -100, 100)
        self.assertEqual(s["_metadata"]["independently_solved_cells"], 4)
        for group in (1, 2):
            cells = [x for x in s["cells"] if x["series_group"] == group]
            self.assertAlmostEqual(sum(x["current_a"] for x in cells), s["pack_current_a"], places=10)
            self.assertLess(abs(cells[0]["voltage_v"]-cells[1]["voltage_v"]), 1e-6)
        self.assertAlmostEqual(sum(s["group_voltages_v"]), s["pack_voltage_v"], places=10)
        self.assertAlmostEqual(s["actual_power_w"], 400, delta=0.1)
        self.assertIsNone(s["bms_soh_pct"])
        self.assertNotEqual(s["cells"][0]["current_a"], s["cells"][1]["current_a"])
        r = DFNPack(config, checkpoint=p.checkpoint(), progress=lambda _: None)
        self.assertEqual(r.state, p.state)
        a, b = p.step_power(5, -200, 20, -100, 100), r.step_power(5, -200, 20, -100, 100)
        self.assertEqual(a, b)
        self.assertLess(a["pack_current_a"], 0)
        self.assertGreater(a["soc_reference_pct"], s["soc_reference_pct"])

    def test_pack_failure_preserves_all_cell_and_bms_states(self):
        p = DFNPack(self.config(), progress=lambda _: None)
        before = p.checkpoint()
        original = p.engines[-1].preview_step
        def fail(*a, **kw):
            raise StepRejectedError("injected final cell failure")
        p.engines[-1].preview_step = fail
        with self.assertRaises(StepRejectedError):
            p.step_power(5, 400, 20, -100, 100)
        self.assertEqual(before, p.checkpoint())
        p.engines[-1].preview_step = original
        self.assertEqual(p.step_power(5, 200, 20)["time_s"], 5)

    def test_representative_metadata_and_current_limit(self):
        c = self.config()
        c.update(series=108, modules=9, resolution="representative")
        p = DFNPack(c, progress=lambda _: None)
        s = p.step_power(2, 10000, 20, -10, 10)
        self.assertEqual(len(s["cells"]), 216)
        self.assertEqual(s["_metadata"]["independently_solved_cells"], 1)
        self.assertTrue(s["power_limited"])
        self.assertAlmostEqual(s["pack_current_a"], 10)

    def test_empirical_area_input_matches_soc_charge_and_sorted_input_restart(self):
        p, identity, _ = build_e78_candidate(ROOT.parent / "ev_battery_simulator")
        kwargs = dict(identity=identity, options={"SEI":"none", "lithium plating":"none"},
                      empirical_aging=True, initial_capacity_retention=0.9, mesh=MESH)
        e = DFNCellEngine(p, **kwargs)
        initial = e.state  # Exercise initial processed-variable cache before stepping.
        trial = e.preview_step(5, 39, 25, capacity_retention=0.9)
        self.assertEqual(e.state, initial)
        result = e.commit_preview(trial)
        self.assertGreater(result["voltage_v"], 2.5)
        self.assertLess(result["voltage_v"], initial["voltage_v"])
        dz = initial["soc_electrode_reference"] - result["soc_electrode_reference"]
        self.assertAlmostEqual(dz, 39*5/(3600*78*.9), places=8)
        r = DFNCellEngine(p, checkpoint=e.checkpoint(), **kwargs)
        self.assertEqual(e.state, r.state)
        a, b = e.step(5, 20, 25, capacity_retention=.9), r.step(5, 20, 25, capacity_retention=.9)
        self.assertEqual(a, b)
        with self.assertRaisesRegex(ValueError, "Stale"):
            e.commit_preview(trial)

    def test_zero_elapsed_bms_boundary_is_idempotent(self):
        b = BmsSohEstimator(108, 2)
        voltage = float(np.interp(.6, b.soc_nodes, b.ocv_v)) * 108
        b.observe(0, 0, voltage, 0., 25.)
        for t in range(300, 3601, 300):
            b.observe(t, 300, voltage, 0., 25.)
        before = copy.deepcopy(b.state_dict())
        b.observe(3600, 0, voltage, 0., 25.)
        self.assertEqual(before, b.state_dict())


if __name__ == "__main__":
    unittest.main()
