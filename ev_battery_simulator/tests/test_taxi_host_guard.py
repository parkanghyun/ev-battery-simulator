"""Host shutdown is mocked in every test; no system service or SSH is used."""
import hashlib
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from tools.guard_taxi_host import arm, tick, checkpoint_evidence


class HostGuardTests(unittest.TestCase):
    def setUp(self):
        self.folder=TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.study=Path(self.folder.name).resolve()
        self.calls=[]
        self.arm_clock=(1000.,100.,'boot-A')

    def arm(self,**kw):
        return arm(self.study,clock=self.arm_clock,execute=True,verified_stop=True,**kw)

    def write_status(self,status='running',**extra):
        record=dict(pid=1234,status=status,completed_cycles=0,target_cycles=100)
        record.update(extra)
        (self.study/'worker_status.json').write_text(json.dumps(record),encoding='utf-8')

    def tick(self,uptime=101.,boot='boot-A',alive=True,**extra):
        return tick(self.study,execute=True,clock=(1000+uptime-100,uptime,boot),
            alive=lambda *_:alive,poweroff=lambda:self.calls.append('poweroff'),**extra)

    def checkpoint(self,corrupt=False):
        path=self.study/'private/runtime/cycle_001/operation.sqlite3'
        path.parent.mkdir(parents=True)
        data=b'compressed-state-example-never-deserialized'
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE runtime(singleton INTEGER,revision INTEGER,state BLOB,state_sha TEXT,updated_utc TEXT)')
            db.execute('INSERT INTO runtime VALUES(1,7,?,?,?)',(data,'bad' if corrupt else hashlib.sha256(data).hexdigest(),'2026-11-04T00:00:00Z'))
            db.commit()
        return path

    def test_default_arm_and_tick_are_read_only(self):
        proposed=arm(self.study,verified_stop=True,clock=self.arm_clock)
        self.assertEqual(proposed['action'],'would_arm')
        self.assertFalse((self.study/'host_guard.json').exists())
        self.arm(budget=.0001)
        before=(self.study/'host_guard.json').read_bytes()
        result=tick(self.study,clock=(1002,102,'boot-A'),alive=lambda *_:False)
        self.assertEqual(result['action'],'would_poweroff')
        self.assertEqual((self.study/'host_guard.json').read_bytes(),before)
        self.assertFalse((self.study/'control').exists())
        self.assertEqual(self.calls,[])

    def test_executable_arm_and_shutdown_require_verified_stop(self):
        with self.assertRaises(ValueError):
            arm(self.study,execute=True,clock=self.arm_clock)
        self.arm()
        path=self.study/'host_guard.json'
        record=json.loads(path.read_text(encoding='utf-8'));record['shutdown_behavior_verified_stop']=False
        path.write_text(json.dumps(record),encoding='utf-8')
        with self.assertRaises(ValueError):
            self.tick()
        self.assertEqual(self.calls,[])

    def test_no_budget_reset_and_restart_counts_active_uptime_not_offline_wall(self):
        self.arm()
        with self.assertRaises(ValueError):
            self.arm()
        self.tick(uptime=130)
        self.tick(uptime=10,boot='boot-B')
        value=json.loads((self.study/'host_guard.json').read_text(encoding='utf-8'))
        self.assertEqual(value['accounted_active_host_s'],70)  #30+new10+conservative old-tail30
        self.assertAlmostEqual(value['estimated_host_compute_usd'],70/3600*.30)

    def test_budget_requests_pause_then_valid_checkpoint_before_poweroff(self):
        self.arm(budget=.01)
        self.write_status()
        first=self.tick(uptime=101)
        self.assertEqual(first['action'],'pause_requested')
        self.assertTrue((self.study/'control/budget_stop.json').exists())
        self.assertEqual(self.calls,[])
        self.checkpoint()
        result=self.tick(uptime=221)
        self.assertEqual(result['action'],'poweroff_requested')
        self.assertEqual(self.calls,['poweroff'])
        self.assertFalse(json.loads((self.study/'host_guard.json').read_text(encoding='utf-8'))['armed'])
        self.assertEqual(self.tick(uptime=251)['action'],'disarmed')
        self.assertEqual(self.calls,['poweroff'])

    def test_unknown_or_corrupt_checkpoint_never_powers_off(self):
        self.arm()
        self.write_status(status='failed')
        self.assertEqual(self.tick(alive=False)['action'],'checkpoint_unverified')
        self.checkpoint(corrupt=True)
        self.assertEqual(self.tick(uptime=250,alive=False)['action'],'checkpoint_unverified')
        self.assertEqual(self.calls,[])
        self.assertIsNone(checkpoint_evidence(self.study,{}))

    def test_budget_grace_expiry_caps_cost_even_when_checkpoint_is_unverified(self):
        self.arm(budget=.0001)
        self.write_status()
        self.assertEqual(self.tick(uptime=101,alive=True)['action'],'pause_requested')
        self.assertEqual(self.tick(uptime=220,alive=False)['action'],'checkpoint_unverified')
        result=self.tick(uptime=221,alive=False)
        self.assertEqual(result['reason'],'budget_limit_checkpoint_unverified')
        self.assertEqual(self.calls,['poweroff'])
        intent=json.loads((self.study/'host_shutdown_intent.json').read_text(encoding='utf-8'))
        self.assertFalse(intent['checkpoint_verified'])
        self.assertTrue(intent['existing_files_preserved'])
        self.assertIn('resumability is unverified',intent['critical_error'])

    def test_empty_active_completion_finds_private_runtime_checkpoint(self):
        self.arm()
        expected=self.checkpoint()
        self.write_status(status='completed',completed_cycles=100,active={})
        result=self.tick(alive=False)
        self.assertEqual(result['action'],'poweroff_requested')
        self.assertEqual(result['checkpoint']['path'],str(expected))

    def test_completed_archive_is_fallback_when_runtime_was_retired(self):
        self.arm()
        folder=self.study/'segments/cycle_000100'
        names=('private/final_checkpoint.json.gz','team_data/raw_input.csv','team_data/metadata.json')
        files={}
        for name in names:
            path=folder/name
            path.parent.mkdir(parents=True,exist_ok=True)
            data=('saved-'+name).encode()
            path.write_bytes(data)
            files[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        (folder/'segment.json').write_text(json.dumps(dict(finalized=True,status='completed',cycle_id=100,files=files)),encoding='utf-8')
        self.write_status(status='completed',completed_cycles=100,active={})
        result=self.tick(alive=False)
        self.assertEqual(result['checkpoint']['kind'],'verified_completed_archive')
        self.assertEqual(result['checkpoint']['cycle_id'],100)

    def test_inactive_crash_stops_only_after_timeout_with_saved_state(self):
        self.arm()
        self.write_status()
        self.checkpoint()
        self.assertEqual(self.tick(uptime=101,alive=False)['action'],'monitoring')
        self.assertEqual(self.tick(uptime=220,alive=False)['action'],'monitoring')
        result=self.tick(uptime=221,alive=False)
        self.assertEqual(result['reason'],'worker_inactive')
        self.assertEqual(result['action'],'poweroff_requested')
        self.assertFalse((self.study/'control/budget_stop.json').exists())

    def test_completed_target_requires_all_100_and_saved_state(self):
        self.arm()
        self.checkpoint()
        self.write_status(status='completed',completed_cycles=99)
        self.assertEqual(self.tick(alive=False)['action'],'monitoring')
        self.write_status(status='completed',completed_cycles=100)
        self.assertEqual(self.tick(uptime=102,alive=False)['reason'],'completed_target')
        intent=json.loads((self.study/'host_shutdown_intent.json').read_text(encoding='utf-8'))
        self.assertEqual(intent['worker_status']['completed_cycles'],100)
        self.assertEqual(intent['checkpoint']['revision'],7)

    def test_live_final_export_gets_grace_even_if_completed_status_is_written(self):
        self.arm()
        self.checkpoint()
        self.write_status(status='completed',completed_cycles=100)
        self.assertEqual(self.tick(alive=True)['action'],'pause_requested')
        self.assertEqual(self.calls,[])
        self.assertEqual(self.tick(uptime=102,alive=False)['action'],'poweroff_requested')

    def test_failed_shutdown_retries_same_boot_but_does_not_loop_on_next_boot(self):
        self.arm()
        self.checkpoint()
        self.write_status(status='completed',completed_cycles=100)
        def fail():
            raise RuntimeError('mock refusal')
        with self.assertRaises(RuntimeError):
            tick(self.study,execute=True,clock=(1001,101,'boot-A'),alive=lambda *_:False,poweroff=fail)
        record=json.loads((self.study/'host_guard.json').read_text(encoding='utf-8'))
        self.assertTrue(record['armed'])
        self.assertEqual(record['shutdown_retry_boot_id'],'boot-A')
        result=self.tick(uptime=10,boot='boot-B',alive=False)
        self.assertEqual(result['action'],'disarmed')
        self.assertEqual(self.calls,[])


if __name__=='__main__':
    unittest.main()
