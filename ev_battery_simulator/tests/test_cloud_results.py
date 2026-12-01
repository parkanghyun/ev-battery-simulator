"""The cloud results facade links finalized output without rewriting it."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.index_cloud_results import IndexConflict, RAW_FIELDS, index_results


class CloudResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.simulator = self.base / "simulator"
        self.simulator.mkdir()
        self.results = self.base / "simple-results"
        probe = self.base / "probe"
        try:
            probe.symlink_to(self.simulator, target_is_directory=True)
            probe.unlink()
        except OSError as exc:
            self.skipTest(f"Symbolic links are unavailable: {exc}")

    def published(self, run="run_001", status="completed", *, path=None, fleet=False):
        result = path or self.simulator / "runs" / run / "result"
        team = result / "team_data"
        team.mkdir(parents=True)
        manifest = {"status": status, "columns": 6, "public_export": {"columns": list(RAW_FIELDS)}}
        if fleet:
            manifest["kind"] = "fleet_result"
        (result / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        name = "fleet_manifest.json" if fleet else "metadata.json"
        (team / name).write_text(json.dumps(manifest), encoding="utf-8")
        with (team / "raw_input.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(RAW_FIELDS)
            writer.writerow(("EV-001", 1, 0, 400, 5, 25))
        (result / "report.html").write_text('<a href="team_data/raw_input.csv">CSV</a>', encoding="utf-8")
        return result

    def test_idempotent_links_preserve_every_original_byte(self):
        result = self.published()
        before = {str(p.relative_to(self.simulator)): p.read_bytes() for p in self.simulator.rglob("*") if p.is_file()}
        first = index_results(self.simulator, self.results)
        self.assertGreater(first["created_links"], 0)
        self.assertEqual(first["indexed"][0]["status"], "completed")
        self.assertEqual((self.results / "run_001/raw_input.csv").resolve(), result / "team_data/raw_input.csv")
        self.assertEqual((self.results / "run_001/details").resolve(), result)
        second = index_results(self.simulator, self.results)
        self.assertEqual(second["created_links"], 0)
        after = {str(p.relative_to(self.simulator)): p.read_bytes() for p in self.simulator.rglob("*") if p.is_file()}
        self.assertEqual(after, before)

    def test_running_missing_and_wrong_header_are_not_indexed(self):
        self.published("running", "running")
        missing = self.published("missing")
        (missing / "team_data/raw_input.csv").unlink()
        wrong = self.published("wrong")
        (wrong / "team_data/raw_input.csv").write_text("vehicle_id,voltage_v\n", encoding="utf-8")
        report = index_results(self.simulator, self.results)
        self.assertEqual(report["indexed"], [])
        self.assertEqual(len(report["skipped"]), 3)
        self.assertFalse(self.results.exists())

    def test_partial_fleet_keeps_status_and_indexes_vehicle_metadata(self):
        result = self.published("fleet_001", "partial", fleet=True)
        first = self.published(path=result / "vehicles/EV-001")
        self.published(status="stopped_at_limit", path=result / "vehicles/EV-002")
        self.published(status="running", path=result / "vehicles/EV-003")
        report = index_results(self.simulator, self.results)
        entry = report["indexed"][0]
        self.assertEqual(entry["status"], "partial")
        target = self.results / "fleet_001"
        self.assertEqual((target / "metadata.json").resolve(), result / "team_data/fleet_manifest.json")
        self.assertEqual((target / "vehicles/EV-001/raw_input.csv").resolve(), first / "team_data/raw_input.csv")
        self.assertTrue((target / "vehicles/EV-002/metadata.json").is_symlink())
        self.assertFalse((target / "vehicles/EV-003").exists())
        self.assertEqual(entry["vehicles"][1]["status"], "stopped_at_limit")

    def test_existing_file_or_different_link_is_never_overwritten(self):
        self.published()
        run_target = self.results / "run_001"
        run_target.mkdir(parents=True)
        target = run_target / "raw_input.csv"
        target.write_bytes(b"user-owned")
        with self.assertRaises(IndexConflict):
            index_results(self.simulator, self.results)
        self.assertEqual(target.read_bytes(), b"user-owned")
        self.assertFalse((run_target / "manifest.json").exists())
        target.unlink()
        other = self.base / "other.csv"
        other.write_bytes(b"other")
        target.symlink_to(other)
        with self.assertRaises(IndexConflict):
            index_results(self.simulator, self.results)
        self.assertEqual(target.resolve(), other)
        self.assertEqual(other.read_bytes(), b"other")

    def test_destination_directory_link_and_internal_destination_are_rejected(self):
        self.published()
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        self.results.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaises(IndexConflict):
            index_results(self.simulator, self.results)
        self.assertEqual(list(elsewhere.iterdir()), [])
        with self.assertRaises(ValueError):
            index_results(self.simulator, self.simulator / "new-results")

    def test_linked_source_cannot_escape_the_workspace(self):
        outside = self.published(path=self.base / "outside")
        runs = self.simulator / "runs"
        runs.mkdir()
        (runs / "escaped").symlink_to(outside.parent, target_is_directory=True)
        report = index_results(self.simulator, self.results)
        self.assertEqual(report["indexed"], [])
        self.assertFalse(self.results.exists())

    def test_unsafe_vehicle_name_and_malformed_contract_are_skipped(self):
        fleet = self.published("unsafe_fleet", fleet=True)
        self.published(path=fleet / "vehicles" / "not.a.vehicle")
        malformed = self.published("malformed")
        (malformed / "manifest.json").write_text(
            json.dumps({"status": ["completed"], "columns": 6}), encoding="utf-8")
        report = index_results(self.simulator, self.results)
        self.assertEqual(report["indexed"], [])
        self.assertEqual(len(report["skipped"]), 2)
        self.assertFalse(self.results.exists())


if __name__ == "__main__":
    unittest.main()
