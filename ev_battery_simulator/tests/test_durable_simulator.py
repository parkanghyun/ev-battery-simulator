"""Real216-cell interruption/restart checks against an uninterrupted cycle."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
import numpy as np

from evsim.config import ROOT, read_config
from evsim.data_drive import DataDriveProfile
from evsim.durable_journal import DurableJournal
from evsim.history import HistoryStore
from tools.durable_cycle_simulator import DurablePause, run_simulation
from tools.experimental_cruise_simulator import run_simulation as frozen_simulation


def short_config():
    c=read_config(ROOT/"configs/id3_realistic.json")
    c["battery"].update(cell_variation_enabled=True,initial_soc_pct=60,
                        initial_temperature_c=25,charge_target_soc_pct=60)
    c["sensors"]["enabled"]=True
    c["lifetime"]=dict(enabled=True,battery_id="durable_test",repeat_days=1)
    c["cycling"]=dict(cycle_count=1,discharge_stop_mode="distance",upper_soc_pct=60,
                      lower_soc_pct=20,post_charge_rest_s=12,max_stage_duration_s=3000)
    c["cycle_context"]=dict(cycle_id=1,cycle_stage="discharge",complete_cycle_on_success=True)
    spec=dict(mode="general",distance_km=.25,max_speed_kph=40,
              hard_acceleration_count=1,hard_braking_count=1)
    profile=DataDriveProfile(spec,c["vehicle"],c["seed"])
    c["phases"]=[dict(name="drive",mode="drive",duration_s=profile.duration_s,
        ambient_temperature_c=25,data_drive=spec,sample_period_s=1,cycle_stage="discharge"),
        dict(name="rest_low",mode="rest",duration_s=12,ambient_temperature_c=25,
             park_power_w=24.1667,sample_period_s=1,cycle_stage="rest_after_discharge"),
        dict(name="charge",mode="charge",duration_s=3000,ambient_temperature_c=25,
             charger_type="DC",charger_power_kw=60,charger_efficiency=.96,
             sample_period_s=1,cycle_stage="charge",stop_soc_pct=60,stop_when="above"),
        dict(name="rest_high",mode="rest",duration_s=12,ambient_temperature_c=25,
             park_power_w=24.1667,sample_period_s=1,cycle_stage="rest_after_charge")]
    return c


CHILD = r'''
import json,os,sys
from pathlib import Path
from evsim.durable_journal import DurableJournal
from tools.durable_cycle_simulator import run_simulation
folder=Path(sys.argv[1]);target=sys.argv[2];position=sys.argv[3]
c=json.loads((folder/'config.json').read_text(encoding='utf-8'))
def hook(info):
    if info['position']!=position or info['status']!='running':return
    cp=DurableJournal(folder/'journal.sqlite3').load('cycle1')['checkpoint']
    runtime=cp['runtime']
    hit=(target=='phase_boundary' and info['phase_index']==0 and
         info['cycle_stage'] is None and info['elapsed_s']>0)
    hit=hit or (target=='hard_event' and runtime['event_counter']['previous']!='none')
    hit=hit or (target==info['cycle_stage'] and info['phase_elapsed_s']>=2)
    if hit: os._exit(73)
run_simulation(c,lambda *_:None,history_db=folder/'history.sqlite3',
    journal_path=folder/'journal.sqlite3',journal_run_id='cycle1',
    checkpoint_interval_s=1,checkpoint_wall_s=1000,checkpoint_hook=hook,
    steady_drive_step_s=10,steady_transition_window_s=1)
raise SystemExit(74)
'''


def portable_checkpoint(value):
    """JSON persistence intentionally maps deque tuple entries to lists."""
    return json.loads(json.dumps(value))


class DurableSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory(dir=ROOT/"tests",prefix=".durable_physics_")
        cls.base=Path(cls.tmp.name)
        cls.config=short_config()
        cls.reference=cls.run_folder(cls.base/"reference")
        cls.frozen=frozen_simulation(deepcopy(cls.config),lambda *_:None,
            history_db=cls.base/"frozen.sqlite3",steady_drive_step_s=10,
            steady_transition_window_s=1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_folder(cls,folder,**kwargs):
        folder.mkdir(parents=True,exist_ok=True)
        return run_simulation(deepcopy(cls.config),lambda *_:None,
            history_db=folder/"history.sqlite3",journal_path=folder/"journal.sqlite3",
            journal_run_id="cycle1",checkpoint_interval_s=1,checkpoint_wall_s=1000,
            steady_drive_step_s=10,steady_transition_window_s=1,**kwargs)

    def assert_equivalent(self,result):
        reference=self.reference
        self.assertEqual(result["status"],"completed")
        self.assertEqual(len(result["observations"]),len(reference["observations"]))
        for stream in ("observations","private_truth","thermal_events","power_control_events",
                       "regen_limit_events","drive_events","soh_records"):
            if result[stream] and reference[stream]:
                self.assertEqual(list(result[stream][0]),list(reference[stream][0]),stream)
        for key,tolerance in (("timestamp_s",1e-5),("interval_s",1e-5),
            ("pack_voltage_v",1e-4),("pack_current_a",1e-4),("soc_bms_pct",1e-5),
            ("battery_temp_max_c",1e-6),("cumulative_charge_ah",1e-7),
            ("cumulative_discharge_ah",1e-7),("cumulative_charge_kwh",1e-7),
            ("cumulative_discharge_kwh",1e-7),("odometer_km",1e-7)):
            np.testing.assert_allclose([x[key] for x in result["observations"]],
                [x[key] for x in reference["observations"]],rtol=0,atol=tolerance,
                err_msg=key)
        for key in ("cycle_id","cycle_stage","phase","mode"):
            self.assertEqual([x[key] for x in result["observations"]],
                             [x[key] for x in reference["observations"]])
        np.testing.assert_allclose(np.asarray(result["cell_samples"]),
            np.asarray(reference["cell_samples"]),rtol=0,atol=1e-5)
        self.assertEqual(result["driving_event_summary"],reference["driving_event_summary"])
        self.assertEqual(result["final_checkpoint"]["completed_cycles"],1)
        self.assertEqual(result["final_checkpoint"]["completed_sessions"],1)
        self.assertEqual(len(result["soh_records"]),len(reference["soh_records"]))
        for key in ("q_loss_calendar","q_loss_cycle","q_loss_lam","r_gain_calendar","r_gain_cycle"):
            np.testing.assert_allclose(result["final_checkpoint"]["pack"]["aging"]["states"][key],
                reference["final_checkpoint"]["pack"]["aging"]["states"][key],atol=1e-10,rtol=0)

    def test_uninterrupted_matches_frozen_physics(self):
        self.assertEqual(self.reference["observations"],self.frozen["observations"])
        np.testing.assert_array_equal(self.reference["cell_samples"],self.frozen["cell_samples"])
        self.assertEqual(portable_checkpoint(self.reference["final_checkpoint"]),
                         portable_checkpoint(self.frozen["final_checkpoint"]))

    def test_hard_exit_resumes_drive_event_before_history_mirror(self):
        self.crash_and_resume("hard_event","after_journal_commit")

    def test_hard_exit_resumes_after_phase_aging_flush(self):
        self.crash_and_resume("phase_boundary","after_journal_commit")

    def test_hard_exit_resumes_charge(self):
        self.crash_and_resume("charge","after_history_mirror")

    def test_hard_exit_resumes_rest(self):
        self.crash_and_resume("rest_after_charge","after_history_mirror")

    def crash_and_resume(self,target,position):
        folder=self.base/target;folder.mkdir()
        (folder/"config.json").write_text(json.dumps(self.config),encoding="utf-8")
        env=dict(os.environ,PYTHONUTF8="1",PYBAMM_DISABLE_TELEMETRY="true")
        crashed=subprocess.run([sys.executable,"-c",CHILD,str(folder),target,position],
            cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            text=True,encoding="utf-8",timeout=120)
        self.assertEqual(crashed.returncode,73,crashed.stdout+crashed.stderr)
        j=DurableJournal(folder/"journal.sqlite3").load("cycle1")
        self.assertEqual(j["checkpoint"]["status"],"running")
        result=self.run_folder(folder)
        self.assert_equivalent(result)
        saved=HistoryStore(folder/"history.sqlite3").get_battery("durable_test")
        self.assertEqual(saved["snapshot"]["completed_cycles"],1)
        self.assertEqual(saved["snapshot"]["completed_sessions"],1)
        self.assertEqual(len(HistoryStore(folder/"history.sqlite3").sessions("durable_test")),1)

    def test_graceful_pause_does_not_finish_or_flush_phase(self):
        folder=self.base/"paused"
        calls=0
        def request():
            nonlocal calls
            calls+=1
            return calls>=4
        with self.assertRaises(DurablePause):
            self.run_folder(folder,pause_requested=request)
        cp=DurableJournal(folder/"journal.sqlite3").load("cycle1")["checkpoint"]
        self.assertEqual(cp["status"],"paused")
        self.assertEqual(cp["physics"]["completed_cycles"],0)
        self.assertEqual(len(cp["runtime"]["phase_terminations"]),0)
        self.assertIsNotNone(cp["physics"]["pack"]["aging"]["buffer"])
        self.assert_equivalent(self.run_folder(folder))

    def test_keyboard_interrupt_after_journal_does_not_duplicate_chunks(self):
        folder=self.base/"ctrl_c_between_databases"
        def interrupt(info):
            if info["position"]=="after_journal_commit" and info["seq"]==4:
                raise KeyboardInterrupt()
        with self.assertRaises(DurablePause):
            self.run_folder(folder,checkpoint_hook=interrupt)
        journal=DurableJournal(folder/"journal.sqlite3").load("cycle1")
        self.assertEqual(journal["last_seq"],4)
        self.assert_equivalent(self.run_folder(folder))

    def test_completed_reload_returns_same_rows_without_another_cycle(self):
        folder=self.base/"reference"
        before=HistoryStore(folder/"history.sqlite3").get_battery("durable_test")
        reloaded=self.run_folder(folder)
        after=HistoryStore(folder/"history.sqlite3").get_battery("durable_test")
        self.assertEqual(before["revision"],after["revision"])
        self.assertEqual(reloaded["observations"],self.reference["observations"])
        self.assertEqual(portable_checkpoint(reloaded["final_checkpoint"]),
                         portable_checkpoint(self.reference["final_checkpoint"]))


class DurableLimitTests(unittest.TestCase):
    def test_safety_limit_reload_preserves_failure_without_more_integration(self):
        with TemporaryDirectory(dir=ROOT/"tests",prefix=".durable_limit_") as tmp:
            folder=Path(tmp);c=short_config()
            c["phases"]=c["phases"][:1]
            # Fail inside a still-active drive phase, with plenty of time left.
            # A reload must not retry even one solver interval at that limit.
            c["battery"]["pack_max_discharge_a"]=1
            kw=dict(history_db=folder/"history.sqlite3",journal_path=folder/"journal.sqlite3",
                    journal_run_id="limit1",checkpoint_interval_s=1,checkpoint_wall_s=1000)
            first=run_simulation(c,lambda *_:None,**kw)
            self.assertEqual(first["status"],"stopped_at_limit")
            before=HistoryStore(folder/"history.sqlite3").get_battery("durable_test")
            def no_save(info):
                raise AssertionError("Terminal replay attempted another save/integration")
            with patch("evsim.cell_pack.CellResolvedPack.step_power",
                       side_effect=AssertionError("A terminal safety stop retried the physical solver")):
                loaded=run_simulation(c,lambda *_:None,checkpoint_hook=no_save,**kw)
            after=HistoryStore(folder/"history.sqlite3").get_battery("durable_test")
            self.assertEqual(loaded["status"],first["status"])
            self.assertEqual(loaded["stop_reason"],first["stop_reason"])
            self.assertEqual(loaded["observations"],first["observations"])
            self.assertEqual(loaded["phase_terminations"],first["phase_terminations"])
            self.assertEqual(portable_checkpoint(loaded["final_checkpoint"]),
                             portable_checkpoint(first["final_checkpoint"]))
            self.assertEqual(before["revision"],after["revision"])


if __name__=="__main__":
    unittest.main()
