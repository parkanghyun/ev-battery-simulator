"""Scientific bookkeeping and candidate identity tests; no predictive-fit claim."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pybamm

from echem.e78_parameters import build_e78_candidate, CELL_NAME, STATUS, FARADAY
from echem.parameters import parameter_hash


LEGACY = Path(__file__).resolve().parents[2] / "ev_battery_simulator"


class E78CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parameters, cls.identity, cls.manifest = build_e78_candidate(LEGACY)

    def test_identity_does_not_claim_fit_or_m50(self):
        self.assertEqual(self.identity["cell_name"], CELL_NAME)
        self.assertEqual(self.identity["calibration_status"], STATUS)
        self.assertFalse(self.identity["validation_fixture"])
        self.assertFalse(self.manifest["calibration_plan"]["aging_fitted"])
        self.assertFalse(self.manifest["calibration_plan"]["heldout_validated"])
        self.assertEqual(self.identity["parameter_sha256"], parameter_hash(self.parameters))

    def test_measured_geometry_and_non_cosmetic_electrode_capacity(self):
        p = self.parameters
        self.assertAlmostEqual(p["Negative electrode thickness [m]"], 115.3e-6)
        self.assertAlmostEqual(p["Positive electrode thickness [m]"], 87.25e-6)
        self.assertEqual(p["Number of electrodes connected in parallel to make a cell"], 36)
        area = p["Electrode height [m]"] * p["Electrode width [m]"] * 36
        self.assertAlmostEqual(area, 1.7442)
        inv = self.manifest["inventory"]
        for name, sto0, sto100 in (("Negative", inv["negative_stoichiometry_0_soc"], inv["negative_stoichiometry_100_soc"]),
                                  ("Positive", inv["positive_stoichiometry_0_soc"], inv["positive_stoichiometry_100_soc"])):
            capacity = (area * p[f"{name} electrode thickness [m]"]
                        * p[f"{name} electrode active material volume fraction"]
                        * p[f"Maximum concentration in {name.lower()} electrode [mol.m-3]"]
                        * FARADAY / 3600 * abs(sto100 - sto0))
            self.assertAlmostEqual(capacity, 78.0, places=10)
            self.assertLess(p[f"{name} electrode active material volume fraction"] + p[f"{name} electrode porosity"], 1)
        # PyBaMM's own eSOH initialization must recover the intended window.
        for soc in (0, 0.6, 1):
            x, y = pybamm.lithium_ion.get_initial_stoichiometries(soc, p)
            self.assertAlmostEqual(x, inv["negative_stoichiometry_0_soc"] + soc * (inv["negative_stoichiometry_100_soc"] - inv["negative_stoichiometry_0_soc"]), places=8)
            self.assertAlmostEqual(y, inv["positive_stoichiometry_0_soc"] + soc * (inv["positive_stoichiometry_100_soc"] - inv["positive_stoichiometry_0_soc"]), places=8)

    def test_all_parameters_have_explicit_provenance(self):
        entries = self.manifest["parameter_provenance"]
        self.assertEqual(set(entries), set(self.parameters.keys()))
        self.assertTrue(all(e.get("status") and e.get("source") for e in entries.values()))
        self.assertEqual(entries["Negative electrode OCP [V]"]["status"], "transferred_graphite_only_literature_prior")
        self.assertEqual(entries["Positive electrode OCP [V]"]["status"], "inverse_fullcell_effective_OCP")
        self.assertIn("unvalidated", entries["SEI solvent diffusivity [m2.s-1]"]["status"])

    def test_ocv_is_effective_reconstruction_with_declared_residual(self):
        p, inv = self.parameters, self.manifest["inventory"]
        z = np.linspace(0, 1, 1001)
        x = inv["negative_stoichiometry_0_soc"] + z * (inv["negative_stoichiometry_100_soc"] - inv["negative_stoichiometry_0_soc"])
        y = inv["positive_stoichiometry_0_soc"] + z * (inv["positive_stoichiometry_100_soc"] - inv["positive_stoichiometry_0_soc"])
        up = p["Positive electrode OCP [V]"](pybamm.Vector(y)).evaluate().ravel()
        un = np.asarray(p["Negative electrode OCP [V]"](x))
        c = self.manifest["ocp_reconstruction"]
        reference = np.interp(z, c["fullcell_soc_nodes"], c["fullcell_ocv_v"])
        self.assertTrue(c["non_unique"])
        self.assertFalse(c["direct_E78_halfcell_measurement"])
        self.assertAlmostEqual(float(np.max(np.abs(up - un - reference))), c["max_fullcell_construction_residual_v"], places=10)
        self.assertLess(c["max_fullcell_construction_residual_v"], 0.015)
        self.assertTrue(np.all(np.diff(up) >= -1e-12))

    def test_thermal_storage_matches_anchor(self):
        p = self.parameters
        layers = ("Negative current collector", "Negative electrode", "Separator", "Positive electrode", "Positive current collector")
        heat = sum(p[f"{a} thickness [m]"] * p[f"{a} density [kg.m-3]"] * p[f"{a} specific heat capacity [J.kg-1.K-1]"] for a in layers)
        thickness = sum(p[f"{a} thickness [m]"] for a in layers)
        self.assertAlmostEqual(heat / thickness * p["Cell volume [m3]"], 1150.545, places=8)

    def test_physically_inconsistent_assumptions_rejected(self):
        for overrides in ({"negative_active_mass_fraction": 0.96},
                          {"positive_stoichiometry_at_100_soc": 0.9},
                          {"negative_active_mass_fraction": 0.1},
                          {"nominal_capacity_ah": 78}, {"negative_particle_radius_m": float("nan")}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                build_e78_candidate(LEGACY, overrides)

    def test_raw_ocv_checksum_failure_stops_candidate(self):
        with patch("echem.e78_parameters._sha", return_value="0" * 64), self.assertRaisesRegex(ValueError, "checksum"):
            build_e78_candidate(LEGACY)


if __name__ == "__main__":
    unittest.main()
