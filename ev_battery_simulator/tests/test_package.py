"""Portable exports exclude local state and raw measurements."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from tools.package_calibrated import ARCHIVE_ROOT, build_package, package_files


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)/"project"
        self.root.mkdir()

    def write(self, name, contents="example"):
        target = self.root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")
        return target

    def test_sources_profiles_maps_and_licenses_are_included(self):
        names = {
            "control_panel.py", "06_FLEET.cmd", "07_CLEANUP.cmd", "requirements.txt", "README.md",
            "evsim/cell_pack.py", "configs/cycles_demo.json",
            "calibration/drive_catalog.json", "calibration/id3_aging.json",
            "profiles/id1_real.csv", "ui/pretendard.woff2", "ui/fonts/OFL.txt",
            "docs/FLEET_GUIDE.md", "tests/test_fleet.py", "tools/fetch_tum_id1.py",
            "tools/cleanup_workspace.ps1",
            "datasets/id3_aging/BLAST_LICENSE.txt", "datasets/id3_aging/kokam_model.py",
            "datasets/id3_reference/sample.csv.source.json", "datasets/tum_uds/LICENSE",
        }
        for name in names:
            self.write(name)
        self.assertEqual({path.as_posix() for path in package_files(self.root)}, names)

    def test_histories_private_caches_and_raw_measurements_are_excluded(self):
        names = {
            "history/batteries.sqlite3", "history/fleet_profiles.json",
            ".test_tmp/a.json", ".tmp/log.txt", ".venv/lib/secret.py",
            "runs/a/result/team_data/obd_timeseries.csv", "outputs/report.html",
            "sample_output/config_snapshot.json", "evsim/__pycache__/a.pyc",
            "tests/private/truth.py", "datasets/id3_aging/raw/cell.csv",
            "datasets/id3_reference/sample.csv", "datasets/id3_reference/sample.mat",
            "datasets/tum_uds/prepared/data.parquet", "datasets/id3_variation/derived_cell_features.json",
            "calibration/Highway_15deg_1s.csv", "misc/unreviewed.py",
            "calibration/raw/secret.json", "README.md.bak", "old.zip",
        }
        for name in names:
            self.write(name)
        self.assertEqual(package_files(self.root), [])

    def test_archive_is_new_only_and_does_not_mutate_dependency_lock(self):
        lock = self.write("requirements-tested-lock.txt", "pinned==1\n")
        self.write("evsim/cell_pack.py", "pass\n")
        self.write("history/batteries.sqlite3", "local-state")
        target = self.root.parent/"portable.zip"
        manifest = build_package(target, self.root)
        with zipfile.ZipFile(target) as archive:
            self.assertIsNone(archive.testzip())
            self.assertFalse(any("history" in name for name in archive.namelist()))
            saved = json.loads(archive.read(ARCHIVE_ROOT+"/PACKAGE_CONTENTS.json"))
            self.assertEqual(saved, manifest)
            self.assertEqual(archive.read(ARCHIVE_ROOT+"/requirements-tested-lock.txt"), lock.read_bytes())
        before = target.read_bytes()
        with self.assertRaises(FileExistsError):
            build_package(target, self.root)
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(lock.read_text(encoding="utf-8"), "pinned==1\n")


if __name__ == "__main__":
    unittest.main()

