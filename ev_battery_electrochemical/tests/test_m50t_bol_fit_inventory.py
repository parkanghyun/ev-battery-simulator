"""C self-screen failure must not consume held-out measurement curves."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import m50t_bol_fit_inventory as study


class InventoryFitTests(unittest.TestCase):
    def test_failed_C_screen_preserves_both_holdout_curves(self):
        observed={"q":np.array([0.,1.,2.]),"v":np.array([4.2,3.6,2.5]),
                  "current":np.ones(3),"t":np.array([0.,3600.,7200.])}
        declaration={"source_C_sha256":"C_source_hash","code_sha256":"fit_code_hash",
            "provisional_screen_not_standard":{"C_capacity_error_pct":1.,
                "other_cell_capacity_error_pct":2.,"voltage_rmse_v_on_covered_native_points":.04,
                "native_point_coverage":.99}}
        reads=[]
        def measured(path):
            reads.append(path.name)
            if path.name!="cell_C_RPT0_C10_discharge.csv":
                raise AssertionError("A held-out curve was consumed despite C failure")
            return observed
        def evaluate(x,out,number):
            return ({"call":number,"status":"evaluated","area_scale":float(x[0]),
                     "positive_initial_stoichiometry_shift":float(x[1])},
                    observed["q"],observed["v"]+.1)
        def optimizer(fun,x,jac,**kwargs):
            fun(x)
            return SimpleNamespace(success=False,status=0,message="maximum evaluations reached")
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/"run"
            with patch.object(sys,"argv",["study","--output",str(output)]),\
                 patch.object(study,"declaration",return_value=declaration),\
                 patch.object(study,"measured",side_effect=measured),\
                 patch.object(study,"evaluate",side_effect=evaluate),\
                 patch.object(study,"least_squares",side_effect=optimizer):
                self.assertEqual(study.main(),2)
            report=json.loads((output/"report.json").read_text(encoding="utf-8"))
            frozen=json.loads((output/"frozen_fit.json").read_text(encoding="utf-8"))
        self.assertEqual(reads,["cell_C_RPT0_C10_discharge.csv"])
        self.assertEqual(report["status"],"C_screen_failed_holdouts_preserved")
        self.assertFalse(report["BOL_screen_passed"])
        self.assertFalse(report["D_numeric_values_read"])
        self.assertFalse(report["new_holdout_numeric_values_read"])
        self.assertTrue(frozen["C_only_candidate_frozen"])
        self.assertFalse(frozen["optimizer_success"])
        self.assertTrue(frozen["budget_reached"])
        self.assertNotIn("fit_complete",frozen)


if __name__=="__main__":unittest.main()
