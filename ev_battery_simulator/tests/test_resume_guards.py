"""Process locks and export crash-window guards; no battery simulation runs."""
from __future__ import annotations

import gzip
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from tools import run_saved_study as runner


class ResumeGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory(prefix=".resume_guard_",dir=Path(__file__).resolve().parent)
        self.path=Path(self.temporary.name).resolve()
        assert self.path.is_relative_to(runner.ROOT/"tests")
        self.addCleanup(self.temporary.cleanup)

    def archive(self,physical=2,index=1,legacy=False):
        folder=self.path/"segments"/f"cycle_{physical:06d}"
        (folder/"team_data").mkdir(parents=True)
        (folder/"private").mkdir()
        for name in ("obd_timeseries.csv.gz","cell_vit.csv.gz"):
            (folder/"team_data"/name).write_bytes(gzip.compress(b"time,current\n0,0\n"))
        runner.write_json(folder/"private/checkpoint.json",dict(elapsed_s=10.,completed_cycles=index))
        record=dict(cycle_id=physical,experiment_cycle_index=index,status="completed",
                    study_archive_finalized=True,end_timestamp_s=10.,baseline_efc=.7)
        if not legacy:
            record["archive_identity"]=dict(cycle_id=physical,experiment_cycle_index=index)
            record["archive_files"]=runner.archive_files(folder)
            record["archive_fingerprint"]=runner.digest(dict(identity=record["archive_identity"],files=record["archive_files"]))
        runner.write_json(folder/"segment.json",record)
        return folder

    def test_kernel_lock_blocks_second_process_and_releases(self):
        ready=self.path/"ready"
        release=self.path/"release"
        script=("import sys,time;from pathlib import Path;from tools.run_saved_study import StudyLock;"
                "p=Path(sys.argv[1]);l=StudyLock(p);l.__enter__();(p/'ready').write_text('ready');"
                "\nwhile not (p/'release').exists():time.sleep(.02)\nl.__exit__(None,None,None)")
        child=subprocess.Popen([sys.executable,"-c",script,str(self.path)],cwd=runner.ROOT)
        try:
            deadline=time.monotonic()+10
            while not ready.exists() and time.monotonic()<deadline:
                time.sleep(.02)
            self.assertTrue(ready.exists())
            with self.assertRaises(runner.StudyBusy):
                with runner.StudyLock(self.path):
                    self.fail("Second writer acquired the lock")
            release.write_text("release")
            self.assertEqual(child.wait(timeout=10),0)
            with runner.StudyLock(self.path):
                pass
        finally:
            if child.poll() is None:
                child.kill();child.wait(timeout=10)

    def test_abrupt_process_exit_releases_stale_lock_file(self):
        script=("import os,sys;from tools.run_saved_study import StudyLock;"
                "l=StudyLock(sys.argv[1]);l.__enter__();os._exit(73)")
        child=subprocess.run([sys.executable,"-c",script,str(self.path)],cwd=runner.ROOT)
        self.assertEqual(child.returncode,73)
        self.assertTrue((self.path/"private/study_worker.lock").exists())
        with runner.StudyLock(self.path):
            pass

    def test_archive_hash_detects_changed_csv_and_preserves_it(self):
        folder=self.archive()
        self.assertEqual(runner.validate_archive(folder,2,1)["cycle_id"],2)
        changed=folder/"team_data/cell_vit.csv.gz"
        changed.write_bytes(gzip.compress(b"time,current\n0,99\n"))
        payload=changed.read_bytes()
        with self.assertRaisesRegex(ValueError,"SHA256"):
            runner.validate_archive(folder,2,1)
        self.assertEqual(changed.read_bytes(),payload)

    def test_early_export_marker_is_not_an_accepted_cycle(self):
        folder=self.archive()
        record=runner.read_json(folder/"segment.json")
        record.pop("study_archive_finalized")
        runner.write_json(folder/"segment.json",record)
        with self.assertRaises(ValueError):
            runner.validate_archive(folder,2,1)
        self.assertTrue((folder/"team_data/cell_vit.csv.gz").exists())

    def test_foreign_identity_and_noncontiguous_cycles_are_rejected(self):
        folder=self.archive()
        with self.assertRaisesRegex(ValueError,"번호"):
            runner.validate_archive(folder,3,1)
        self.archive(physical=4,index=3)
        with self.assertRaisesRegex(ValueError,"누락"):
            runner.accepted_segments(self.path,2)

    def test_owned_partial_export_is_quarantined_unknown_is_untouched(self):
        work=self.path/"private/working/cycle_000003"
        work.mkdir(parents=True)
        payload=work/"partial.csv"
        payload.write_text("saved partial evidence",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"소유권"):
            runner.quarantine_owned_work(self.path,work,"physical_000003")
        self.assertTrue(payload.exists())
        runner.write_json(self.path/"private/durable_staging.json",dict(run_id="physical_000003",path=str(work.resolve())))
        preserved=runner.quarantine_owned_work(self.path,work,"physical_000003")
        self.assertFalse(work.exists())
        self.assertEqual((preserved/"partial.csv").read_text(encoding="utf-8"),"saved partial evidence")

    def test_final_archive_reconstructs_stale_progress_without_physics(self):
        self.archive(legacy=True)
        runner.write_json(self.path/"experiment_config.json",dict(config={},drive_policy={},signature="old"))
        runner.write_json(self.path/"manifest.json",dict(target_cycles=1,completed_cycles=0,status="running"))
        runner.write_json(self.path/"recovery.json",dict(first_full_cycle_id=2,battery_id="guard_test"))
        captured=[]
        def progress(output,records,recovery,experiment,signature,target,status,reason=""):
            value=dict(status=status,completed_cycles=sum(r["experiment_cycle_index"]>0 for r in records))
            captured.append(value)
            return value
        with patch.object(runner,"execution_policy",return_value="new"), \
             patch("tools.resume_100_cycle_study.progress_write",side_effect=progress), \
             patch("tools.durable_cycle_simulator.run_simulation") as physics, \
             patch.object(runner.subprocess,"run") as assessor:
            self.assertEqual(runner.run_worker(self.path,10),0)
        physics.assert_not_called()
        assessor.assert_called_once()
        self.assertEqual(captured[-1]["status"],"completed")
        self.assertEqual(captured[-1]["completed_cycles"],1)

    def test_checkpoint_callback_keeps_status_and_graceful_pause(self):
        folder=self.archive(legacy=True)
        snapshot=runner.read_json(folder/"private/checkpoint.json")
        runner.write_json(self.path/"experiment_config.json",dict(config={"phases":[]},
            drive_policy=dict(steady_step_max_s=10,transition_window_s=1),signature="old"))
        runner.write_json(self.path/"manifest.json",dict(target_cycles=2,completed_cycles=1,status="running"))
        runner.write_json(self.path/"recovery.json",dict(first_full_cycle_id=2,battery_id="guard_test",origin_pack_id="origin"))
        seen=[]
        def progress(output,records,recovery,experiment,signature,target,status,reason=""):
            return dict(status=status,completed_cycles=sum(r["experiment_cycle_index"]>0 for r in records))
        def physics(*args,**kwargs):
            from tools.durable_cycle_simulator import DurablePause
            kwargs["checkpoint_hook"](dict(position="after_history_mirror",run_id="physical_000003",
                seq=1,status="running",absolute_time_s=10.,elapsed_s=0.,phase_index=0,cycle_stage="discharge"))
            seen.append(runner.read_json(self.path/"worker_status.json"))
            raise DurablePause("saved")
        with patch.object(runner,"execution_policy",return_value="new"), \
             patch("tools.resume_100_cycle_study.progress_write",side_effect=progress), \
             patch("evsim.history.HistoryStore") as history, \
             patch("tools.durable_cycle_simulator.run_simulation",side_effect=physics):
            history.return_value.get_battery.return_value=dict(snapshot=snapshot,origin_pack_id="origin")
            self.assertEqual(runner.run_worker(self.path,10),0)
        self.assertEqual(seen[0]["status"],"running")
        self.assertEqual(seen[0]["checkpoint_status"],"running")
        self.assertEqual(seen[0]["experiment_cycle_index"],2)
        self.assertEqual(runner.read_json(self.path/"worker_status.json")["status"],"paused")
        self.assertFalse((self.path/"segments/cycle_000003").exists())

    def test_real_short_cycle_archives_then_reopen_does_not_repeat(self):
        from tests.test_durable_simulator import short_config
        from tools.experimental_cruise_simulator import run_simulation
        from tools.validate_100_cycles import archive_segment
        from tools.resume_100_cycle_study import calibration_hashes
        from evsim.durable_journal import DurableJournal
        from evsim.history import HistoryStore
        c=short_config()
        c["sensors"]["enabled"]=False
        prepared=deepcopy(c)
        prepared["cycle_context"]=dict(cycle_id=0,cycle_stage="conditioning",complete_cycle_on_success=False)
        prepared["phases"]=[dict(name="prepare_rest",mode="rest",duration_s=1,
            ambient_temperature_c=25,park_power_w=24.1667,sample_period_s=1,cycle_stage="conditioning")]
        db=self.path/"private/validation_history.sqlite3"
        result=run_simulation(prepared,lambda *_:None,history_db=db,
                              steady_drive_step_s=10,steady_transition_window_s=1)
        (self.path/"segments").mkdir()
        folder=self.path/"segments/cycle_000000"
        record=archive_segment(result,folder,0,complete=True,wall_s=1.)
        record.update(experiment_cycle_index=0,study_archive_finalized=True,baseline_efc=0.)
        runner.write_json(folder/"segment.json",record)
        policy=dict(steady_step_max_s=10,transition_window_s=1,ramps_max_s=1)
        experiment=dict(signature="short-test",config=c,drive_policy=policy,
            compression=dict(level=6),source_sha256={
                "tools/experimental_cruise_simulator.py":runner.file_sha(runner.ROOT/"tools/experimental_cruise_simulator.py")},
            calibration_sha256=calibration_hashes())
        recovery=dict(first_full_cycle_id=1,battery_id=c["lifetime"]["battery_id"],
            origin_pack_id=result["lifetime"]["origin_pack_id"],source_total_efc=0.,source_elapsed_s=0.)
        runner.write_json(self.path/"experiment_config.json",experiment)
        runner.write_json(self.path/"recovery.json",recovery)
        runner.write_json(self.path/"manifest.json",dict(target_cycles=2,completed_cycles=0,status="running"))
        with patch.object(runner.subprocess,"run"):
            self.assertEqual(runner.run_worker(self.path,10),0)
        accepted=runner.validate_archive(self.path/"segments/cycle_000001",1,1)
        self.assertGreater(accepted["wall_compute_s"],0)
        self.assertEqual(accepted["public_quality"]["physical_cells"],216)
        self.assertEqual(DurableJournal(self.path/"private/runtime.sqlite3").load("physical_000001")["status"],"archived")
        self.assertEqual(DurableJournal(self.path/"private/runtime.sqlite3").load("physical_000002")["status"],"archived")
        self.assertFalse(DurableJournal(self.path/"private/runtime.sqlite3").load("physical_000001")["payloads_retained"])
        self.assertTrue(DurableJournal(self.path/"private/runtime.sqlite3").load("physical_000002")["payloads_retained"])
        saved=HistoryStore(db).get_battery(c["lifetime"]["battery_id"])
        with patch("tools.durable_cycle_simulator.run_simulation") as physics, \
             patch.object(runner.subprocess,"run"):
            self.assertEqual(runner.run_worker(self.path,10),0)
        physics.assert_not_called()
        self.assertEqual(HistoryStore(db).get_battery(c["lifetime"]["battery_id"])["revision"],saved["revision"])
        self.assertEqual(len(runner.accepted_segments(self.path,1)),3)

    def test_fsync_failure_keeps_actual_journal_payloads(self):
        from evsim.durable_journal import DurableJournal
        folder=self.archive()
        record=runner.read_json(folder/"segment.json")
        journal=DurableJournal(self.path/"private/runtime.sqlite3")
        journal.open_run("run1","signature")
        journal.commit("run1",0,dict(status="completed"),dict(rows=["saved evidence"]))
        with patch.object(runner.os,"fsync",side_effect=OSError("simulated flush failure")), \
             patch.object(journal,"finalize",wraps=journal.finalize) as finalizer:
            with self.assertRaisesRegex(OSError,"flush failure"):
                runner.finalize_verified(journal,"run1",folder,record["archive_fingerprint"])
            finalizer.assert_not_called()
        self.assertEqual(journal.load("run1")["status"],"active")
        self.assertEqual(list(journal.iter_deltas("run1"))[0]["delta"]["rows"],["saved evidence"])

    def test_finalization_flushes_files_and_retains_latest_payload(self):
        from evsim.durable_journal import DurableJournal
        folder=self.archive()
        record=runner.read_json(folder/"segment.json")
        journal=DurableJournal(self.path/"private/runtime.sqlite3")
        journal.open_run("run1","signature")
        journal.commit("run1",0,dict(status="completed"),dict(rows=[1]))
        events=[]
        real_fsync=runner.os.fsync
        real_finalize=journal.finalize
        def fsync(fd):
            real_fsync(fd);events.append("flushed")
        def finalize(*args,**kwargs):
            self.assertGreater(len(events),0)
            self.assertFalse(kwargs["purge_chunks"])
            events.append("finalize")
            return real_finalize(*args,**kwargs)
        with patch.object(runner.os,"fsync",side_effect=fsync),patch.object(journal,"finalize",side_effect=finalize):
            runner.finalize_verified(journal,"run1",folder,record["archive_fingerprint"])
        self.assertEqual(events[-1],"finalize")
        self.assertTrue(journal.load("run1")["payloads_retained"])

    def test_json_flush_failure_leaves_previous_accepted_file(self):
        path=self.path/"state.json"
        runner.write_json(path,dict(version=1))
        with patch.object(runner.os,"fsync",side_effect=OSError("simulated flush failure")):
            with self.assertRaises(OSError):
                runner.write_json(path,dict(version=2))
        self.assertEqual(runner.read_json(path),dict(version=1))


if __name__=="__main__":
    unittest.main()
