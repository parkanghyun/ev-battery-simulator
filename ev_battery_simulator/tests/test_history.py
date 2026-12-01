"""Transactional history, compatible resumes and observation-only public exports."""
import csv
from pathlib import Path
import tempfile
import unittest

from evsim.history import HistoryStore, HistoryError, HistoryConflict


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.test_root = Path(__file__).resolve().parents[1] / "outputs"
        self.test_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="history_test_", dir=self.test_root)
        self.path = Path(self.temp.name) / "history.sqlite3"
        self.store = HistoryStore(self.path)
        self.compat = {"chemistry": "NMC-graphite", "series": 108, "parallel": 2, "seed": 42}

    def tearDown(self):
        assert Path(self.temp.name).resolve().is_relative_to(self.test_root.resolve())
        self.temp.cleanup()

    def new(self, battery_id="pack_01"):
        return self.store.open_session(battery_id, self.compat, {"soc": [0.6], "elapsed_s": 0})

    def test_restart_restores_exact_checkpoint_and_identity(self):
        opened = self.new()
        state = {"soc": [0.53], "aging": {"q": [0.97]}, "rng": {"state": 123456789012345678901234}}
        self.assertEqual(self.store.commit_session("pack_01", 0, state,
            {"cumulative_discharge_ah": 7}, "completed", session_id=opened["session_id"]), 1)
        reopened = HistoryStore(self.path).open_session("pack_01", self.compat)
        self.assertEqual(reopened["snapshot"], state)
        self.assertEqual(reopened["revision"], 1)
        self.assertEqual(reopened["origin_pack_id"], opened["origin_pack_id"])
        self.assertNotIn("snapshot", self.store.list_batteries()[0])

    def test_incompatible_resume_does_not_replace_state(self):
        original = self.new()
        for key, value in (("series", 96), ("chemistry", "LFP"), ("seed", 43)):
            altered = dict(self.compat, **{key: value})
            with self.assertRaises(HistoryError):
                self.store.open_session("pack_01", altered, {"soc": [0.1]})
        self.assertEqual(self.store.get_battery("pack_01")["snapshot"], original["snapshot"])

    def test_stale_concurrent_writer_cannot_double_count(self):
        first = self.new()
        second = self.store.open_session("pack_01", self.compat)
        self.store.commit_session("pack_01", 0, {"elapsed_s": 10}, {}, "completed", session_id=first["session_id"])
        with self.assertRaises(HistoryConflict):
            self.store.commit_session("pack_01", second["revision"], {"elapsed_s": 20}, {},
                                      "completed", session_id=second["session_id"])
        self.assertEqual(self.store.get_battery("pack_01")["snapshot"], {"elapsed_s": 10})
        self.assertEqual(len(self.store.sessions("pack_01")), 1)

    def test_invalid_checkpoint_is_atomic(self):
        opened = self.new()
        for bad in ({"q": float("nan")}, {"q": float("inf")}, {"q": object()}):
            with self.assertRaises(HistoryError):
                self.store.commit_session("pack_01", 0, bad, {}, "completed")
        with self.assertRaises(HistoryError):
            self.store.commit_session("pack_01", 0, {}, {"x": float("nan")}, "completed")
        self.assertEqual(self.store.get_battery("pack_01")["revision"], 0)
        self.assertEqual(self.store.sessions("pack_01"), [])
        self.assertEqual(self.store.get_battery("pack_01")["snapshot"], opened["snapshot"])

    def test_running_checkpoint_can_finish_and_terminal_retry_is_idempotent(self):
        opened = self.new()
        sid = opened["session_id"]
        self.assertEqual(self.store.commit_session("pack_01", 0, {"t": 3}, {}, "running", session_id=sid), 1)
        self.assertEqual(self.store.commit_session("pack_01", 1, {"t": 7}, {}, "interrupted", session_id=sid), 2)
        self.assertEqual(self.store.commit_session("pack_01", 1, {"t": 7}, {}, "interrupted", session_id=sid), 2)
        ledger = self.store.sessions("pack_01")
        self.assertEqual(len(ledger), 1)
        self.assertEqual((ledger[0]["revision_from"], ledger[0]["revision_to"]), (0, 2))
        with self.assertRaises(HistoryConflict):
            self.store.commit_session("pack_01", 2, {"t": 8}, {}, "completed", session_id=sid)

    def test_forks_share_origin_but_have_independent_checkpoints(self):
        parent = self.new()
        fork = self.store.open_session("candidate_A", self.compat, parent_battery_id="pack_01")
        self.assertEqual(fork["origin_pack_id"], parent["origin_pack_id"])
        self.store.commit_session("candidate_A", 0, {"soc": [0.2]}, {}, "completed")
        self.assertEqual(self.store.get_battery("pack_01")["snapshot"], parent["snapshot"])
        same_source = self.new("another_alias")
        self.assertEqual(same_source["origin_pack_id"], parent["origin_pack_id"])

    def test_public_csv_never_exports_private_state_or_unknown_summary_fields(self):
        self.new()
        self.store.commit_session("pack_01", 0, {"private_capacity": 72},
            {"soh_bms_pct": 98.1, "cumulative_discharge_ah": 5,
             "capacity_true_ah": 72, "private_aging": {"a": 1}}, "completed")
        path = self.store.export_history_csv("pack_01", Path(self.temp.name) / "team" / "history.csv")
        text = path.read_text(encoding="utf-8-sig")
        self.assertNotIn("capacity", text)
        self.assertNotIn("private", text)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["soh_bms_pct"], "98.1")

    def test_unsafe_ids_and_missing_initial_state_are_rejected(self):
        for value in ("../bad", "a/b", "a" + chr(92) + "b", "", "a" * 65, "배터리", "a b", None):
            with self.subTest(value=value), self.assertRaises(HistoryError):
                self.store.open_session(value, self.compat, {})
        with self.assertRaises(HistoryError):
            self.store.open_session("missing", self.compat)
        self.assertEqual(self.store.list_batteries(), [])


if __name__ == "__main__":
    unittest.main()

