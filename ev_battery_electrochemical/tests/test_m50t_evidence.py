"""Evidence lookup domain, source-integrity and scientific-semantics checks."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

from echem.m50t_evidence import M50TEvidence, EvidenceError
from echem.m50t_study_evidence import bind_cycling_curve


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EvidenceLookupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.calendar, self.cycling = root / "calendar", root / "cycling"
        self.calendar.mkdir()
        self.cycling.mkdir()
        source = self.calendar / "source"
        source.mkdir()
        for name in ("RPT_analysis_data.mat", "RPTx_analysis_data.mat"):
            (source / name).write_bytes(b"synthetic test source only; not a real MAT file")
        self.ctable = {"schema_version": 1, "cell_model": "synthetic test fixture",
            "source": {"source_capacity_mat_sha256": sha(source / "RPT_analysis_data.mat"),
                       "source_lam_mat_sha256": sha(source / "RPTx_analysis_data.mat")},
            "curves": [{"condition_id": "T25_SOC50", "storage_temperature_c": 25,
                "storage_soc_pct": 50, "replicate_count_at_condition_start": 3,
                "time_days": [0, 100, 200], "capacity_mean_ah": [5, 4.5, 4.6],
                "capacity_std_ah": [.01, .02, .03], "baseline_capacity_ah": 5,
                "author_capacity_fit_included": [True, True, False]}]}
        (self.cycling / "source").mkdir()
        raw = self.cycling / "source" / "test.csv"
        raw.write_text("synthetic test source only", encoding="utf-8")
        self.ytable = {"schema_version": 1, "dataset_id": "kirkaldy2024_m50t_cycling",
            "source": {"role": "synthetic test fixture"},
            "units": {"days": "days", "cycles": "partial-window cycles"},
            "efc_definition": "synthetic EFC axis only",
            "curves": [{"cell_id": "fixture", "bol_capacity_ah": 5,
                "source_file": "source/test.csv", "source_sha256": sha(raw),
                "resistance_basis": "fixture pulse resistance", "points": [
                    {"days": 0, "cycles": 0, "efc": 0, "capacity_ah": 5, "resistance_ohm": .03},
                    {"days": 10, "cycles": 100, "efc": 20, "capacity_ah": 4.5, "resistance_ohm": None},
                    {"days": 20, "cycles": 200, "efc": 40, "capacity_ah": 4.6, "resistance_ohm": .04}]}]}
        self.store(self.calendar, "calendar_loss_table.json", self.ctable)
        self.store(self.cycling, "cycling_loss_table.json", self.ytable)
        self.e = M50TEvidence(self.calendar, self.cycling)

    def store(self, root, name, value):
        write_json(root / name, value)
        write_json(root / "extraction_report.json", {"outputs": [{"name": name, "sha256": sha(root / name)}]})

    def test_calendar_linear_interpolation_and_native_baseline(self):
        out = self.e.calendar_state(25, 50, 50)
        self.assertEqual(out["capacity_ah"], 4.75)
        self.assertEqual(out["capacity_retention_fraction"], .95)
        self.assertEqual(out["bracketing_days"], [0, 100])
        self.assertFalse(out["exact_measured_sample"])

    def test_measured_recovery_is_preserved(self):
        a = self.e.calendar_state(25, 50, 100)
        b = self.e.calendar_state(25, 50, 200)
        self.assertGreater(b["capacity_ah"], a["capacity_ah"])
        self.assertEqual(b["author_fit_included_at_brackets"], [False, False])

    def test_endpoints_exact_no_model_extrapolation(self):
        for days, expected in ((0, 5), (200, 4.6)):
            out = self.e.calendar_state(25, 50, days)
            self.assertEqual(out["capacity_ah"], expected)
            self.assertTrue(out["exact_measured_sample"])
            self.assertFalse(out["extrapolated"])
        for days in (-.01, 200.001):
            with self.assertRaises(EvidenceError):
                self.e.calendar_state(25, 50, days)

    def test_no_automatic_temperature_soc_mixing(self):
        for t, soc in ((24, 50), (25, 49), (-10, 50), (25, 101)):
            with self.assertRaises(EvidenceError):
                self.e.calendar_state(t, soc, 50)

    def test_finite_numeric_input_required(self):
        for value in (float("nan"), float("inf"), True, "50"):
            with self.assertRaises(EvidenceError):
                self.e.calendar_state(25, 50, value)

    def test_table_tamper_detected(self):
        self.ctable["curves"][0]["capacity_mean_ah"][1] = 5
        write_json(self.calendar / "calendar_loss_table.json", self.ctable)
        with self.assertRaisesRegex(EvidenceError, "checksum"):
            self.e.calendar_state(25, 50, 50)

    def test_raw_source_tamper_detected(self):
        (self.calendar / "source" / "RPT_analysis_data.mat").write_bytes(b"changed")
        with self.assertRaisesRegex(EvidenceError, "checksum"):
            self.e.calendar_state(25, 50, 50)

    def test_normalization_cannot_silently_use_nominal_capacity(self):
        self.ctable["curves"][0]["baseline_capacity_ah"] = 4.85
        self.store(self.calendar, "calendar_loss_table.json", self.ctable)
        with self.assertRaisesRegex(EvidenceError, "normalization"):
            self.e.calendar_state(25, 50, 50)

    def test_cycling_selects_one_native_axis_and_source_identity(self):
        by_efc = self.e.cycling_state("kirkaldy2024", "fixture", efc=10)
        by_cycle = self.e.cycling_state("kirkaldy2024_m50t_cycling", "fixture", cycles=50)
        self.assertEqual(by_efc["capacity_ah"], 4.75)
        self.assertEqual(by_cycle["capacity_ah"], 4.75)
        self.assertIsNone(by_efc["resistance_ohm"])
        for kwargs in ({}, {"efc": 10, "days": 5}, {"efc": 41}):
            with self.assertRaises(EvidenceError):
                self.e.cycling_state("kirkaldy2024", "fixture", **kwargs)
        with self.assertRaises(EvidenceError):
            self.e.cycling_state("Stanford", "fixture", efc=10)

    def test_cycling_keeps_recovery_and_missing_resistance(self):
        out = self.e.cycling_state("kirkaldy2024", "fixture", days=15)
        self.assertAlmostEqual(out["capacity_ah"], 4.55)
        self.assertIsNone(out["resistance_ohm"])
        endpoint = self.e.cycling_state("kirkaldy2024", "fixture", days=20)
        self.assertEqual(endpoint["resistance_ohm"], .04)

    def test_cycling_raw_source_tamper_detected(self):
        (self.cycling / "source" / "test.csv").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(EvidenceError, "checksum"):
            self.e.cycling_state("kirkaldy2024", "fixture", efc=0)

    def test_bound_curve_reuses_verified_evidence_with_identical_projections(self):
        source, cell = "kirkaldy2024", "fixture"
        queries = [{"efc": 0}, {"efc": 10}, {"efc": 40}, {"days": 15}, {"cycles": 50}]
        expected = [self.e.cycling_state(source, cell, **query) for query in queries]
        curve = bind_cycling_curve(self.e, source, cell)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected evidence read")):
            self.assertEqual([curve.state(**query) for query in queries], expected)
            result = curve.state(efc=10)
            result["source"]["role"] = "changed"
            result["artifact"]["sha256"] = "changed"
            self.assertEqual(curve.state(efc=10), expected[1])
            with self.assertRaisesRegex(EvidenceError, "extrapolation disabled"):
                curve.state(efc=41)

    def test_new_binding_rejects_changed_files_after_snapshot(self):
        source, cell = "kirkaldy2024", "fixture"
        curve = bind_cycling_curve(self.e, source, cell)
        table = self.cycling / "cycling_loss_table.json"
        original = table.read_bytes()
        table.write_bytes(original + b" ")
        with self.assertRaisesRegex(EvidenceError, "Measured table checksum"):
            bind_cycling_curve(self.e, source, cell)
        table.write_bytes(original)
        (self.cycling / "source" / "test.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(EvidenceError, "raw-source checksum"):
            bind_cycling_curve(self.e, source, cell)
        self.assertEqual(curve.state(efc=10)["capacity_ah"], 4.75)

    def test_projection_not_an_additive_loss_or_rul_truth(self):
        outputs = [self.e.calendar_state(25, 50, 0), self.e.cycling_state("kirkaldy2024", "fixture", efc=0)]
        for output in outputs:
            self.assertFalse(output["additive_with_other_total_losses"])
            self.assertTrue(output["not_real_world_rul_ground_truth"])
            self.assertFalse(output["mechanistic_sei_or_plating_inference"])
            self.assertFalse(output["is_bms_soh_estimate"])
            self.assertFalse(output["export_as_raw_or_training_truth_label"])
        self.assertFalse(hasattr(self.e, "combined_loss"))

    def test_actual_calendar_endpoint_matches_source_derived_value(self):
        # An actual authorMAT condition endpoint, independently recorded during
        # extraction; this is a data-binding check, not a predictive accuracy test.
        out = M50TEvidence().calendar_state(0, 0, 746)
        self.assertAlmostEqual(out["capacity_ah"], 4.71277, places=10)
        self.assertAlmostEqual(out["reference_capacity_ah"], 4.88411, places=10)
        self.assertAlmostEqual(out["capacity_retention_fraction"], .9649188900331893, places=12)


if __name__ == "__main__":
    unittest.main()
