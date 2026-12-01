"""Synthetic arithmetic fixtures only: these tests are not aging calibration evidence."""

from __future__ import annotations

import copy
import csv
from datetime import datetime, timedelta
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from echem.aging_calibration import (
    AgingCalibrationError, _coerce_records, _group_and_normalize, _ordered_split, _solve_nonnegative,
    aging_readiness_report, fit_effective_aging, ingest_e78_exposure_csv,
)


ROOT = Path(__file__).resolve().parents[1]


def synthetic_math_records() -> list[dict]:
    """Labeled synthetic fixtures for validation logic, never fit as measured data."""
    start = datetime(2020, 1, 1)
    rows = []
    for index, (days, efc) in enumerate(zip([0, 10, 40, 100, 180, 300], [0, 4, 30, 80, 110, 250])):
        q = 1 - 0.001 * np.sqrt(days) - 0.0001 * efc
        resistance = np.exp(0.002 * np.sqrt(days) + 0.0003 * efc)
        rows.append({
            "cell_id": "SYNTHETIC_MATH_FIXTURE_NOT_A_REAL_CELL", "rpt_id": f"math_{index}",
            "measurement_kind": "synthetic_math_unit_test", "timestamp": (start + timedelta(days=days)).isoformat(),
            "time_s": days * 86400, "discharge_ah": efc * 78,
            "capacity_ah": float(78 * q), "dc_resistance_10s_ohm": float(0.002 * resistance),
            "nominal_capacity_ah": 78, "temperature_range_c": [24, 26], "soc_range_pct": [10, 90],
            "rpt_temperature_range_c": [24, 26], "rpt_protocol_id": "SYNTHETIC_MATH_ONLY",
            "exposure_provenance": "synthetic mathematical fixture, not calibration evidence",
            "measurement_provenance": "synthetic mathematical fixture, not an actual RPT",
        })
    return rows


def validation_only_records() -> list[dict]:
    """Internal structural-validation input, not passed through the measured-data fitter."""
    rows = synthetic_math_records()
    for row in rows:
        row["measurement_kind"] = "measured_rpt"
    return rows


class AgingMathTests(unittest.TestCase):
    def test_nonnegative_arithmetic_recovers_known_synthetic_coefficients(self) -> None:
        # Only the pure linear-algebra helper is exercised; no measured fit artifact is produced.
        design = np.array([[np.sqrt(t), efc] for t, efc in zip([10, 40, 100, 180, 300], [4, 30, 80, 110, 250])])
        coefficients = np.array([0.001, 0.0001])
        recovered, diagnostics = _solve_nonnegative(design, design @ coefficients)
        np.testing.assert_allclose(recovered, coefficients, rtol=1e-10, atol=1e-12)
        r_coeff = np.array([0.002, 0.0003])
        recovered_r, _ = _solve_nonnegative(design, design @ r_coeff)
        np.testing.assert_allclose(recovered_r, r_coeff, rtol=1e-10, atol=1e-12)
        self.assertEqual(diagnostics["rank"], 2)

    def test_collinear_and_missing_exposures_are_rejected_before_nnls(self) -> None:
        for design in (np.array([[1, 2], [2, 4], [3, 6]]), np.array([[1, 0], [2, 0]])):
            with self.subTest(design=design), self.assertRaises(AgingCalibrationError) as error:
                _solve_nonnegative(design, np.ones(len(design)))
            self.assertEqual(error.exception.code, "unidentifiable_exposures")

    def test_synthetic_records_cannot_be_presented_as_measured_calibration(self) -> None:
        with self.assertRaises(AgingCalibrationError) as error:
            fit_effective_aging(synthetic_math_records())
        self.assertEqual(error.exception.code, "nonmeasured_input")

    def test_forward_split_never_randomizes_or_leaks_later_rpts(self) -> None:
        rows = synthetic_math_records()
        training, heldout, kind, _ = _ordered_split({rows[0]["cell_id"]: rows})
        self.assertEqual([row["rpt_id"] for row in training], ["math_0", "math_1", "math_2", "math_3"])
        self.assertEqual([row["rpt_id"] for row in heldout], ["math_4", "math_5"])
        self.assertEqual(kind, "within_cell_forward_time_holdout")

    def test_multicell_split_holds_out_whole_cells(self) -> None:
        groups = {}
        for cell, offset in (("synthetic_cell_early", 0), ("synthetic_cell_late", 1000)):
            rows = synthetic_math_records()
            for row in rows:
                row["cell_id"] = cell
                row["_timestamp"] = datetime.fromisoformat(row["timestamp"]) + timedelta(days=offset)
            groups[cell] = rows
        training, heldout, kind, _ = _ordered_split(groups)
        self.assertEqual({row["cell_id"] for row in training}, {"synthetic_cell_early"})
        self.assertEqual({row["cell_id"] for row in heldout}, {"synthetic_cell_late"})
        self.assertEqual(kind, "whole_cell_holdout_ordered_by_baseline_time")


class AgingEvidenceValidationTests(unittest.TestCase):
    def test_bad_timestamp_order_and_wrong_elapsed_time_are_rejected(self) -> None:
        records = _coerce_records(validation_only_records())
        records[2]["_timestamp"] = records[1]["_timestamp"]
        with self.assertRaises(AgingCalibrationError) as error:
            _group_and_normalize(records)
        self.assertEqual(error.exception.code, "unordered_or_duplicate_timestamps")
        records = _coerce_records(validation_only_records())
        records[2]["time_s"] += 3
        with self.assertRaises(AgingCalibrationError) as error:
            _group_and_normalize(records)
        self.assertEqual(error.exception.code, "timestamp_exposure_mismatch")

    def test_actual_conditions_cannot_be_implicitly_normalized(self) -> None:
        for key, value in (("temperature_range_c", [25, 27]), ("soc_range_pct", [20, 90]), ("rpt_temperature_range_c", [20, 22])):
            records = validation_only_records()
            records[-1][key] = value
            with self.subTest(key=key), self.assertRaises(AgingCalibrationError) as error:
                _coerce_records(records)
            self.assertEqual(error.exception.code, "unmatched_controlled_conditions")

    def test_baseline_and_cumulative_ah_are_checked(self) -> None:
        records = _coerce_records(validation_only_records())
        records[0]["discharge_ah"] = 1
        with self.assertRaises(AgingCalibrationError) as error:
            _group_and_normalize(records)
        self.assertEqual(error.exception.code, "missing_zero_exposure_baseline")
        records = _coerce_records(validation_only_records())
        records[-1]["discharge_ah"] = 1
        with self.assertRaises(AgingCalibrationError) as error:
            _group_and_normalize(records)
        self.assertEqual(error.exception.code, "nonmonotonic_exposure")

    def test_cli_output_guard_rejects_legacy_writes(self) -> None:
        spec = importlib.util.spec_from_file_location("fit_e78_cli", ROOT / "tools/fit_e78_aging.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with self.assertRaises(ValueError):
            cli._output_path(ROOT.parent / "ev_battery_simulator/datasets/forbidden.json")
        self.assertEqual(cli._output_path(ROOT / "datasets/report.json"), ROOT / "datasets/report.json")

    @unittest.skipUnless((ROOT / "datasets/e78_diagnostics.json").is_file(), "Build actual E78 diagnostics first")
    def test_real_two_checkup_summary_is_blocked_and_never_fitted(self) -> None:
        actual = json.loads((ROOT / "datasets/e78_diagnostics.json").read_text(encoding="utf-8"))
        original = copy.deepcopy(actual)
        report = aging_readiness_report(actual)
        self.assertEqual(report["status"], "blocked_not_an_aging_fit")
        self.assertEqual(report["reason_code"], "diagnostic_anchors_only")
        self.assertIn("2 measured diagnostic checkups", report["reason"])
        self.assertNotIn("model", report)
        self.assertFalse(report["dfn_coupling"]["automatic_application_allowed"])
        self.assertEqual(actual, original)

    @unittest.skipUnless((ROOT / "datasets/e78_diagnostics.json").is_file(), "Build actual E78 diagnostics first")
    def test_exposure_join_cannot_invent_missing_checkups(self) -> None:
        actual = json.loads((ROOT / "datasets/e78_diagnostics.json").read_text(encoding="utf-8"))
        fields = ["cell_id", "rpt_id", "checkup_number", "timestamp", "time_s", "discharge_ah", "temperature_min_c", "temperature_max_c", "soc_min_pct", "soc_max_pct", "rpt_temperature_min_c", "rpt_temperature_max_c", "exposure_provenance"]
        with tempfile.TemporaryDirectory(prefix="aging_math_test_", dir=ROOT) as directory:
            path = Path(directory) / "empty_exposure.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=fields).writeheader()
            with self.assertRaises(AgingCalibrationError) as error:
                ingest_e78_exposure_csv(actual, path)
            self.assertEqual(error.exception.code, "invalid_exposure_join")

    def test_simulated_diagnostics_are_rejected_by_exposure_adapter(self) -> None:
        with self.assertRaises(AgingCalibrationError) as error:
            ingest_e78_exposure_csv({"status": "simulated"}, ROOT / "unused.csv")
        self.assertEqual(error.exception.code, "invalid_diagnostic_input")


if __name__ == "__main__":
    unittest.main()
