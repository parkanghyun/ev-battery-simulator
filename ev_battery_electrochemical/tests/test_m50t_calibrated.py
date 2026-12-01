"""Frozen initial-state integrity and identity checks; no new DFN fit."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from echem.m50t_calibrated import build_calibrated_candidate
from echem.parameters import parameter_hash


ROOT = Path(__file__).resolve().parents[1]


class FrozenCandidateTests(unittest.TestCase):
    def setUp(self):
        self.path = ROOT/"calibration/m50t_initial_state.json"
        self.document = json.loads(self.path.read_text(encoding="utf-8"))

    def test_actual_frozen_parameters_and_original_missed_screen_remain_explicit(self):
        p, identity = build_calibrated_candidate(self.path)
        self.assertEqual(parameter_hash(p), self.document["selected_parameter_sha256"])
        self.assertEqual(p["Nominal cell capacity [A.h]"], 5.)
        self.assertIs(identity["original_BOL_screen_passed"], False)
        self.assertIn("not_lifetime_validated", identity["calibration_status"])

    def test_changed_prior_or_fit_or_unsupported_nominal_capacity_is_rejected(self):
        variants=[]
        prior=copy.deepcopy(self.document);prior["base_parameter_sha256"]="0"*64;variants.append(prior)
        selected=copy.deepcopy(self.document);selected["parameter_updates"]["Initial concentration in positive electrode [mol.m-3]"]+=1;variants.append(selected)
        nominal=copy.deepcopy(self.document);nominal["parameter_updates"]["Nominal cell capacity [A.h]"]=4.83;variants.append(nominal)
        for document in variants:
            with self.subTest(document=document):
                with tempfile.TemporaryDirectory() as folder:
                    path=Path(folder)/"changed.json"
                    path.write_text(json.dumps(document),encoding="utf-8")
                    with self.assertRaises(ValueError):build_calibrated_candidate(path)


if __name__=="__main__":unittest.main()
