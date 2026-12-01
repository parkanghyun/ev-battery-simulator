"""Private journal atomicity, process death, integrity, and exact retry checks."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from evsim.durable_journal import (DurableJournal, JournalConflict,
                                   JournalCorruption, JournalError)

ROOT = Path(__file__).resolve().parents[1]


class DurableJournalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent,
                                            prefix=".durable_journal_")
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "runtime.sqlite3"
        self.journal = DurableJournal(self.path)
        self.journal.open_run("cycle_2", "config-v1", metadata={"origin": "same_pack"})

    def commit(self, sequence, *, status="running"):
        return self.journal.commit("cycle_2", sequence,
            {"status": status, "physics": {"t": sequence+1, "soc": .8-(sequence+1)*.01},
             "runtime": {"phase_index": 0, "phase_elapsed_s": sequence+1},
             "history_mirror": {"expected_revision": sequence, "session_id": "same_session"}},
            {"observations": [{"t": sequence+1}], "cell_samples": [[[3.8, 1.0, 25.0, .79]]]})

    @contextmanager
    def database(self):
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def test_reopen_reconstructs_ordered_observations_and_full_runtime(self):
        self.commit(0)
        self.commit(1)
        reopened = DurableJournal(self.path)
        run = reopened.open_run("cycle_2", "config-v1", initial_checkpoint={"reset": True})
        self.assertEqual(run["last_seq"], 2)
        self.assertEqual(run["seq"], 2)
        self.assertEqual(run["checkpoint"]["runtime"], {"phase_index": 0, "phase_elapsed_s": 2})
        self.assertEqual(run["checkpoint"]["history_mirror"]["session_id"], "same_session")
        self.assertEqual(run["metadata"], {"origin": "same_pack"})
        chunks = list(reopened.iter_deltas("cycle_2"))
        self.assertEqual([x["seq"] for x in chunks], [1, 2])
        self.assertEqual([x["delta"]["observations"][0]["t"] for x in chunks], [1, 2])

    def test_identical_retry_does_not_duplicate_or_advance(self):
        self.assertEqual(self.commit(0), 1)
        self.assertEqual(self.commit(0), 1)
        self.assertEqual(self.journal.load("cycle_2")["last_seq"], 1)
        self.assertEqual(len(list(self.journal.iter_deltas("cycle_2"))), 1)

    def test_stale_writer_with_changed_payload_fails_without_reset(self):
        self.commit(0)
        with self.assertRaises(JournalConflict):
            self.journal.commit("cycle_2", 0, {"status": "running", "t": 999}, {"rows": []})
        self.assertEqual(self.journal.load("cycle_2")["checkpoint"]["physics"]["t"], 1)
        with self.assertRaises(JournalConflict):
            self.journal.commit("cycle_2", 8, {"status": "running"}, {})
        self.assertEqual(self.journal.load("cycle_2")["last_seq"], 1)

    def test_config_mismatch_refuses_reuse_and_keeps_original(self):
        self.commit(0)
        with self.assertRaises(JournalError):
            self.journal.open_run("cycle_2", "different-chemistry")
        with self.assertRaises(JournalError):
            self.journal.load("cycle_2", signature="wrong-grid")
        self.assertEqual(self.journal.load("cycle_2", signature="config-v1")["last_seq"], 1)

    def test_nonfinite_or_nonjson_input_never_advances_state(self):
        for bad in (float("nan"), float("inf"), object()):
            with self.assertRaises(JournalError):
                self.journal.commit("cycle_2", 0, {"t": bad}, {"rows": []})
        self.assertEqual(self.journal.load("cycle_2")["last_seq"], 0)
        self.assertIsNone(self.journal.load("cycle_2")["checkpoint"])

    def test_initial_checkpoint_is_preserved_without_observation_chunk(self):
        cp = {"physics": {"t": 0}, "runtime": {"phase_index": 0}}
        self.journal.open_run("initial", "same", initial_checkpoint=cp)
        result = self.journal.load("initial")
        self.assertEqual(result["checkpoint"], cp)
        self.assertEqual(result["last_seq"], 0)
        self.assertEqual(list(self.journal.iter_deltas("initial")), [])

    def test_corrupt_delta_is_detected_before_use(self):
        self.commit(0)
        with self.database() as db:
            blob = db.execute("SELECT delta_blob FROM durable_chunks").fetchone()[0]
            corrupted = bytearray(blob)
            corrupted[len(corrupted)//2] ^= 1
            db.execute("UPDATE durable_chunks SET delta_blob=?", (bytes(corrupted),))
        with self.assertRaises(JournalCorruption):
            list(self.journal.iter_deltas("cycle_2"))

    def test_corrupt_checkpoint_is_detected(self):
        self.commit(0)
        with self.database() as db:
            db.execute("UPDATE durable_runs SET checkpoint_sha256='incorrect'")
        with self.assertRaises(JournalCorruption):
            self.journal.load("cycle_2")

    def test_missing_interior_chunk_is_detected(self):
        self.commit(0)
        self.commit(1)
        self.commit(2)
        with self.database() as db:
            db.execute("DELETE FROM durable_chunks WHERE seq=2")
        with self.assertRaises(JournalCorruption):
            list(self.journal.iter_deltas("cycle_2"))

    def test_snapshot_limited_iteration_does_not_include_later_commit(self):
        self.commit(0)
        saved = self.journal.load("cycle_2")
        self.commit(1)
        chunks = list(self.journal.iter_deltas("cycle_2", through_seq=saved["last_seq"]))
        self.assertEqual([chunk["seq"] for chunk in chunks], [1])

    def test_finalize_requires_complete_and_keeps_terminal_anchor(self):
        self.commit(0)
        with self.assertRaises(JournalError):
            self.journal.finalize("cycle_2", {"csv_sha256": "verified"})
        self.commit(1, status="completed")
        before = self.journal.load("cycle_2")
        self.journal.finalize("cycle_2", {"csv_sha256": "verified"})
        after = DurableJournal(self.path).load("cycle_2")
        self.assertEqual(after["status"], "archived")
        self.assertFalse(after["payloads_retained"])
        self.assertEqual(after["checkpoint"], before["checkpoint"])
        self.assertEqual(after["chain_sha256"], before["chain_sha256"])
        self.assertEqual(after["last_seq"], 2)
        self.assertEqual(after["archive_fingerprint"], {"csv_sha256": "verified"})
        with self.assertRaises(JournalError):
            list(self.journal.iter_deltas("cycle_2"))
        with self.assertRaises(JournalConflict):
            self.commit(2)
        self.journal.finalize("cycle_2", {"csv_sha256": "verified"})
        with self.assertRaises(JournalConflict):
            self.journal.finalize("cycle_2", {"csv_sha256": "changed"})

    def test_finalized_run_can_retain_chunks_for_audit(self):
        self.commit(0, status="completed")
        self.journal.finalize("cycle_2", "sha256", purge_chunks=False)
        self.assertEqual(len(list(self.journal.iter_deltas("cycle_2"))), 1)

    def test_explicit_later_compaction_preserves_terminal_anchor_and_chain(self):
        self.commit(0)
        self.commit(1, status="completed")
        fingerprint = {"csv_sha256": "durably-verified"}
        self.journal.finalize("cycle_2", fingerprint, purge_chunks=False)
        before = self.journal.load("cycle_2")
        self.assertEqual(len(list(self.journal.iter_deltas("cycle_2"))), 2)
        self.journal.finalize("cycle_2", fingerprint, purge_chunks=True)
        after = self.journal.load("cycle_2")
        self.assertFalse(after["payloads_retained"])
        for key in ("checkpoint", "last_seq", "chain_sha256", "archive_fingerprint", "status"):
            self.assertEqual(after[key], before[key])
        with self.database() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM durable_chunks").fetchone()[0], 0)
        self.journal.purge_archived("cycle_2", fingerprint)  # exact retry
        self.assertEqual(self.journal.load("cycle_2")["last_seq"], 2)

    def test_later_compaction_refuses_foreign_archive_fingerprint(self):
        self.commit(0, status="completed")
        self.journal.finalize("cycle_2", "original-fingerprint", purge_chunks=False)
        before = self.journal.load("cycle_2")
        with self.assertRaises(JournalConflict):
            self.journal.purge_archived("cycle_2", "foreign-fingerprint")
        with self.assertRaises(JournalConflict):
            self.journal.finalize("cycle_2", "foreign-fingerprint", purge_chunks=True)
        after = self.journal.load("cycle_2")
        self.assertTrue(after["payloads_retained"])
        self.assertEqual(after["archive_fingerprint"], before["archive_fingerprint"])
        self.assertEqual(len(list(self.journal.iter_deltas("cycle_2"))), 1)

    def test_purge_archived_never_finalizes_an_active_run(self):
        self.commit(0, status="completed")
        with self.assertRaises(JournalError):
            self.journal.purge_archived("cycle_2", "fingerprint")
        self.assertEqual(self.journal.load("cycle_2")["status"], "active")
        self.assertEqual(len(list(self.journal.iter_deltas("cycle_2"))), 1)

    def child(self, code):
        environment = dict(os.environ, PYTHONUTF8="1")
        return subprocess.run([sys.executable, "-c", code, str(self.path)], cwd=ROOT,
                              env=environment, capture_output=True, text=True, timeout=30)

    def test_hard_process_exit_mid_transaction_recovers_previous_complete_save(self):
        self.commit(0)
        with self.database() as db:
            db.execute("""CREATE TRIGGER crash_after_chunk AFTER INSERT ON durable_chunks
                WHEN NEW.seq=2 BEGIN SELECT hard_exit(); END""")
        code = '''
import os, sys
from contextlib import contextmanager
from evsim.durable_journal import DurableJournal
class CrashJournal(DurableJournal):
    @contextmanager
    def _connect(self):
        with super()._connect() as db:
            db.create_function('hard_exit', 0, lambda: os._exit(23))
            yield db
j=CrashJournal(sys.argv[1])
j.commit('cycle_2',1,{'status':'running','physics':{'t':2}}, {'observations':[{'t':2}]})
'''
        child = self.child(code)
        self.assertEqual(child.returncode, 23, child.stderr)
        restored = DurableJournal(self.path)
        self.assertEqual(restored.load("cycle_2")["last_seq"], 1)
        self.assertEqual(restored.load("cycle_2")["checkpoint"]["physics"]["t"], 1)
        self.assertEqual(len(list(restored.iter_deltas("cycle_2"))), 1)
        with self.database() as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_hard_exit_after_committed_save_keeps_new_checkpoint_and_rows(self):
        self.commit(0)
        code = '''
import os, sys
from evsim.durable_journal import DurableJournal
j=DurableJournal(sys.argv[1])
j.commit('cycle_2',1,{'status':'running','physics':{'t':2}}, {'observations':[{'t':2}]})
os._exit(24)
'''
        child = self.child(code)
        self.assertEqual(child.returncode, 24, child.stderr)
        restored = DurableJournal(self.path)
        self.assertEqual(restored.load("cycle_2")["last_seq"], 2)
        self.assertEqual(restored.load("cycle_2")["checkpoint"]["physics"]["t"], 2)
        chunks = list(restored.iter_deltas("cycle_2"))
        self.assertEqual([chunk["seq"] for chunk in chunks], [1, 2])
        self.assertEqual(chunks[-1]["delta"]["observations"], [{"t": 2}])


if __name__ == "__main__":
    unittest.main()
