"""Arithmetic, provenance and actual-file regression checks for E78 extraction."""

from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from echem.data_e78 import EXPECTED_RAW_FILES, STATUS, build_e78_summary, parse_e78_checkup


ROOT = Path(__file__).resolve().parents[1]
RAW_SOURCE = ROOT.parent / "ev_battery_simulator/datasets/id3_aging/e78_checkups/m1748915"
HEADERS = ["Time[s]", "t-Step[s]", "Line", "Command", "U[V]", "I[A]", "Ah[Ah]", "Ah-Step", "Wh[Wh]", "T1[°C]", "T2[°C]", "Cyc-Count"]


def _fixture(path: Path, *, nonzero_pulse_baseline: bool = False) -> None:
    lines = ["~Battery: LG_VW_78Ah", "~Start of Test: 20.09.2021 16:32:43", "~End of Test: 20.09.2021 17:32:43", "~" + "\t".join(HEADERS)]
    source_offset = 0.0
    for line in (5, 11, 59, 61):
        pulse = line in (59, 61)
        command = "Charge" if line == 61 else "discharge"
        if pulse:
            # No sample at 10 s: the expected 10 s voltage/current require interpolation.
            samples = [(0.0, 3.7, 30.0 if nonzero_pulse_baseline else 0.25), (0.02, 3.62, -78.0), (9.0, 3.6, -76.0), (11.0, 3.58, -80.0), (20.0, 3.56, -78.0)]
            if line == 61:
                samples = [(t, 7.4 - voltage, -current) for t, voltage, current in samples]
        else:
            # A 60 s trace omits the current peak at 30 s. Full-row integration is 0.375 Ah.
            samples = [(0.0, 4.2, 0.0), (30.0, 3.8, -30.0), (60.0, 3.4, 0.0), (90.0, 2.5, -30.0)]
        for t, voltage, current in samples:
            ah_step = -0.125 - t / 100.0
            values = [source_offset + t, t, line, command, voltage, current, -10, ah_step, -35, 20.0 + t / 100, 21.0, 1]
            lines.append("\t".join(map(str, values)))
        source_offset += 1000
    path.write_bytes(("\n".join(lines) + "\n").encode("cp1252"))


class E78ParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="e78_test_", dir=ROOT)
        self.addCleanup(self.scratch.cleanup)
        self.path = Path(self.scratch.name) / "checkup.txt"
        _fixture(self.path)

    def test_full_row_capacity_is_independent_of_trace_sampling(self) -> None:
        a = parse_e78_checkup(self.path, qv_sample_period_s=60)
        b = parse_e78_checkup(self.path, qv_sample_period_s=10)
        capacity = a["capacities"][0]
        self.assertAlmostEqual(capacity["capacity_ah"], 0.375, places=12)
        self.assertEqual(capacity["capacity_ah"], b["capacities"][0]["capacity_ah"])
        self.assertEqual(capacity["trace"]["time_s"], [0.0, 60.0, 90.0])
        self.assertAlmostEqual(capacity["trace"]["discharged_ah"][1], 0.25)
        self.assertEqual(capacity["trace"]["discharged_ah"][-1], capacity["capacity_ah"])
        self.assertAlmostEqual(capacity["instrument_ah_step"]["first_raw_ah"], -0.125)
        self.assertAlmostEqual(capacity["instrument_ah_step"]["last_raw_ah"], -1.025)
        self.assertAlmostEqual(capacity["instrument_ah_step"]["discharge_positive_difference_ah"], 0.9)
        self.assertEqual(a["timestamp_timezone"], None)
        self.assertEqual(a["start_time_local_iso"], "2021-09-20T16:32:43")

    def test_pulse_baseline_interpolation_and_sign(self) -> None:
        checkup = parse_e78_checkup(self.path, pulse_sample_period_s=0.1)
        discharge, charge = checkup["hppc_pulses"]
        for pulse in (discharge, charge):
            self.assertAlmostEqual(pulse["dc_resistance_10s_ohm"], 0.11 / 78.25, places=12)
            self.assertEqual(pulse["trace"]["time_s"][0], 0)
            self.assertEqual(pulse["trace"]["time_s"][-1], 20)
            self.assertLessEqual(len(pulse["trace"]["time_s"]), 202)
            self.assertTrue(pulse["baseline_current_is_near_zero_verified"])
        self.assertAlmostEqual(discharge["pulse_current_10s_a"], 78)
        self.assertAlmostEqual(charge["pulse_current_10s_a"], -78)
        self.assertAlmostEqual(discharge["baseline_current_a"], -0.25)
        self.assertAlmostEqual(charge["baseline_current_a"], 0.25)

    def test_checksum_rejects_changed_source(self) -> None:
        expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
        record = parse_e78_checkup(self.path, expected_sha256=expected)
        self.assertTrue(record["provenance"]["sha256_verified"])
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            parse_e78_checkup(self.path, expected_sha256=expected)

    def test_baseline_and_sampling_validation(self) -> None:
        for period in (0, -1, math.inf, math.nan):
            with self.subTest(period=period), self.assertRaisesRegex(ValueError, "finite and positive"):
                parse_e78_checkup(self.path, qv_sample_period_s=period)
        _fixture(self.path, nonzero_pulse_baseline=True)
        with self.assertRaisesRegex(ValueError, "pre-current pulse baseline"):
            parse_e78_checkup(self.path)

    def test_output_guard_refuses_legacy_and_parent_paths(self) -> None:
        spec = importlib.util.spec_from_file_location("e78_builder", ROOT / "tools/build_e78_diagnostics.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for target in (ROOT.parent / "forbidden.json", RAW_SOURCE / "forbidden.json", ROOT):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "inside the new"):
                module._new_project_output(target)
        self.assertEqual(module._new_project_output(ROOT / "datasets/check.json"), ROOT / "datasets/check.json")


@unittest.skipUnless((RAW_SOURCE / "highway_scenario/Aging_highway_CU_0.txt").is_file() and (RAW_SOURCE / "highway_scenario/Aging_highway_CU_17.txt").is_file(), "Pinned E78 raw source files are unavailable")
class E78ActualDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = build_e78_summary(RAW_SOURCE)

    def test_actual_integrals_and_instrument_endpoint_differences(self) -> None:
        expected = {
            0: {5: (79.4770573, 79.4780257), 11: (79.3680169, 79.3669985)},
            17: {5: (69.7162551, 69.7170938), 11: (69.2941066, 69.2916221)},
        }
        self.assertEqual(self.summary["status"], STATUS)
        for record in self.summary["measurements"]:
            checkup = record["checkup_number"]
            self.assertEqual(record["provenance"]["sha256"], EXPECTED_RAW_FILES[checkup]["sha256"])
            self.assertTrue(record["provenance"]["publisher_manifest_sha512_verified"])
            for capacity in record["capacities"]:
                integral, instrument_diff = expected[checkup][capacity["protocol_line"]]
                self.assertAlmostEqual(capacity["capacity_ah"], integral, delta=6e-7)
                self.assertAlmostEqual(capacity["instrument_ah_step"]["discharge_positive_difference_ah"], instrument_diff, delta=6e-7)
                self.assertNotEqual(capacity["instrument_ah_step"]["first_raw_ah"], 0.0)
                self.assertAlmostEqual(capacity["trace"]["discharged_ah"][-1], integral, delta=6e-7)
                self.assertGreater(capacity["conditions"]["voltage_v"]["first"], 4.18)
                self.assertAlmostEqual(capacity["conditions"]["voltage_v"]["last"], 2.5, delta=0.003)
                self.assertGreater(capacity["conditions"]["temperature_c"]["mean_time_weighted"], 19)
                self.assertLess(capacity["conditions"]["temperature_c"]["mean_time_weighted"], 22)

    def test_actual_10s_resistance_against_independent_extraction(self) -> None:
        expected = {
            0: {59: 0.0016878257558094896, 61: 0.0017229520172699813},
            17: {59: 0.0018874781538860436, 61: 0.00193914593037707},
        }
        for record in self.summary["measurements"]:
            for pulse in record["hppc_pulses"]:
                self.assertAlmostEqual(pulse["dc_resistance_10s_ohm"], expected[record["checkup_number"]][pulse["protocol_line"]], delta=1e-12)
                self.assertLess(abs(pulse["baseline_current_a"]), 0.4)
                self.assertGreater(abs(pulse["pulse_current_10s_a"]), 77)
                self.assertLessEqual(len(pulse["trace"]["time_s"]), 203)
        comparison = self.summary["comparison"]
        self.assertAlmostEqual(comparison["elapsed_calendar_days_local_clock"], 400.838125, places=6)
        self.assertAlmostEqual(comparison["dc_resistance_10s_ratio_by_protocol_line"]["59"], 1.118289697493566, places=10)
        self.assertAlmostEqual(comparison["dc_resistance_10s_ratio_by_protocol_line"]["61"], 1.1254787776676731, places=10)


if __name__ == "__main__":
    unittest.main()
