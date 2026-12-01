import json
import tempfile
import unittest
from pathlib import Path

from echem.runstore import ROOT, RunStore, confined


class RunStoreTests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / "outputs" / "tests"
        self.base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.base)
        self.path = Path(self.temp.name).resolve()
        self.assertTrue(self.path.is_relative_to(ROOT))
        self.store = RunStore(self.path / "run.sqlite3")
        self.store.open({"model": "test"}, {"t": 0}, {"time_s": 0, "voltage": 4})

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_atomic_checkpoint_and_row_survive_reopen(self):
        self.store.commit(0, {"t": 1, "full_state": [1, 2]}, {"time_s": 1, "voltage": 3.9})
        self.store.close()
        self.store = RunStore(self.path / "run.sqlite3")
        latest = self.store.latest()
        self.assertEqual(latest["seq"], 1)
        self.assertEqual(latest["checkpoint"]["full_state"], [1, 2])
        self.assertEqual(latest["observation"]["time_s"], 1)

    def test_stale_writer_and_nonfinite_state_leave_journal_unchanged(self):
        self.store.commit(0, {"t": 1}, {"time_s": 1, "voltage": 3.9})
        with self.assertRaises(ValueError):
            self.store.commit(0, {"t": 2}, {"time_s": 2, "voltage": 3.8})
        with self.assertRaises(ValueError):
            self.store.commit(1, {"t": float("nan")}, {"time_s": 2, "voltage": 3.8})
        self.assertEqual(self.store.latest()["seq"], 1)

    def test_changed_protocol_rejected_and_output_is_ordered(self):
        self.store.commit(0, {"t": 1}, {"time_s": 1, "voltage": 3.9})
        with self.assertRaises(ValueError):
            self.store.open({"model": "different"}, {"t": 0}, {"time_s": 0})
        out = self.path / "observations.csv"
        self.assertEqual(self.store.export_csv(out), 2)
        self.assertIn("0,4", out.read_text(encoding="utf-8-sig"))
        self.assertIn("1,3.9", out.read_text(encoding="utf-8-sig"))

    def test_legacy_output_path_rejected(self):
        with self.assertRaises(ValueError):
            confined(ROOT.parent / "ev_battery_simulator" / "outputs" / "wrong.sqlite3")


if __name__ == "__main__":
    unittest.main()
