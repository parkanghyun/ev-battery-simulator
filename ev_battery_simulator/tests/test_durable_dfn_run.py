"""Exact cursor/output recovery with a cheap plant and the real BMS/RNG layer."""
from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsim.config import ROOT, validate_config
from evsim.durable_run import DurableRunError, DurableRunJournal, STREAM_KEYS, durable_status
from evsim.simulator import run_simulation


def config():
    c=json.loads((ROOT/'configs/id3_dfn.json').read_text(encoding='utf-8-sig'))
    c['battery'].update(series_groups=1,parallel_cells=2,modules=1)
    c['lifetime']=dict(enabled=True,battery_id='durable_test',repeat_days=1)
    c['sensors']['enabled']=True
    c['phases']=[dict(name='first',mode='rest',duration_s=2,sample_period_s=1,
                      ambient_temperature_c=25,park_power_w=1),
                 dict(name='second',mode='rest',duration_s=2,sample_period_s=1,
                      ambient_temperature_c=25,park_power_w=2)]
    return validate_config(c)


COOLING=dict(cooling_electric_power_w=0.,pack_heat_rejection_w=0.,cop=3.)


class FakePack:
    def __init__(self,c,progress=None,checkpoint=None):
        self.c=c
        self.parallel=2
        self.nominal_cell_ah=78.
        self.nominal_pack_ah=156.
        self.current_a=0.
        self.mode='rest'
        self.time=0.
        if checkpoint:
            self.time=checkpoint['time']
            self.current_a=checkpoint['current']
            self.mode=checkpoint['mode']
        self.mean_voltage_v=3.7
        self.modules=[dict(module_id=1,temperature_c=25.)]
        self.aging=SimpleNamespace(extrapolation_flags=set())
        self.last_cooling_command=deepcopy(COOLING)
        self.close_calls=0
        self.refresh()

    def refresh(self):
        self.state=dict(time_s=self.time,pack_voltage_v=3.7,pack_current_a=self.current_a,
            group_voltages_v=[3.7],modules=self.modules,
            jig_temperatures_c=[25.],represented_cells=[2],thermal_parameters={},
            cells=[dict(voltage_v=3.7,current_a=self.current_a/2,temperature_c=25.,soc_pct=60.) for _ in range(2)])

    def checkpoint(self):
        return dict(time=self.time,current=self.current_a,mode=self.mode)

    def set_mode(self,mode):self.mode=mode
    def record_aging(self,*args):pass
    def flush_aging(self):pass
    def close(self):self.close_calls+=1

    def step_power(self,dt,power,ambient,**kwargs):
        self.current_a=power/3.7
        self.time+=dt
        self.refresh()
        return dict(current_a=self.current_a,power_limited=False,accepted_power_w=power,
            actual_power_w=power,iterations=1,power_error_w=0.)


class DurableDfnRunTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.c=config()
        self.created=[]
        def factory(c,progress,checkpoint=None):
            p=FakePack(c,progress,checkpoint)
            self.created.append(p)
            return p
        patch('evsim.simulator.create_pack',side_effect=factory).start()
        patch('evsim.operating.cooling_power',return_value=COOLING).start()
        patch('evsim.simulator.aging_truth',return_value=None).start()
        self.addCleanup(patch.stopall)

    def journal(self,name,**kwargs):
        return DurableRunJournal(self.root/name,self.c,source_manifest={'fake.py':'frozen'},
            origin_pack_id='one_origin',save_interval_s=.001,**kwargs)

    def execute(self,journal):
        return run_simulation(self.c,progress=lambda _:None,durable=journal)

    def test_pause_resume_preserves_rng_bms_accepted_rows_and_phase_cursor(self):
        reference=self.execute(self.journal('reference.sqlite3'))
        def pause(row):
            return dict(status='paused',reason='test pause') if row['timestamp_s']>=1 else None
        paused=self.execute(self.journal('resumed.sqlite3',stop_check=pause))
        self.assertEqual(paused['status'],'paused')
        self.assertEqual(len(paused['observations']),2)
        state=durable_status(self.root/'resumed.sqlite3')
        self.assertEqual(state['phase_index'],0)
        self.assertEqual(state['phase_elapsed_s'],1)
        finished=self.execute(self.journal('resumed.sqlite3'))
        self.assertEqual(finished['status'],'completed')
        self.assertEqual(finished['observations'],reference['observations'])
        self.assertEqual(finished['final_checkpoint'],reference['final_checkpoint'])
        self.assertEqual(finished['phase_terminations'],reference['phase_terminations'])
        self.assertTrue(all(p.close_calls==1 for p in self.created))
        self.assertEqual(finished['private_truth'],[])
        self.assertEqual(finished['cell_samples'],[])
        self.assertFalse(any('cell_001_voltage_v' in row for row in finished['observations']))

    def test_pause_at_phase_boundary_does_not_duplicate_a_completed_phase(self):
        reference=self.execute(self.journal('reference.sqlite3'))
        paused=self.execute(self.journal('boundary.sqlite3',stop_check=lambda row:
            dict(status='paused',reason='boundary') if row['timestamp_s']>=2 else None))
        self.assertEqual(paused['status'],'paused')
        status=durable_status(self.root/'boundary.sqlite3')
        self.assertEqual(status['phase_index'],1)
        self.assertEqual(status['phase_elapsed_s'],0)
        finished=self.execute(self.journal('boundary.sqlite3'))
        self.assertEqual(finished['observations'],reference['observations'])
        self.assertEqual(finished['phase_terminations'],reference['phase_terminations'])

    def test_completed_journal_returns_saved_result_without_a_new_plant(self):
        expected=self.execute(self.journal('complete.sqlite3'))
        self.created.clear()
        actual=self.execute(self.journal('complete.sqlite3'))
        self.assertEqual(self.created,[])
        self.assertEqual(actual,expected)

    def test_safety_stop_is_terminal_and_is_not_restarted(self):
        stopped=self.execute(self.journal('stop.sqlite3',stop_check=lambda row:
            'test safety threshold' if row['timestamp_s']>=1 else None))
        self.assertEqual(stopped['status'],'stopped_at_limit')
        self.assertFalse(stopped['cycle_completed'])
        self.created.clear()
        cached=self.execute(self.journal('stop.sqlite3'))
        self.assertEqual(self.created,[])
        self.assertEqual(cached,stopped)

    def test_configuration_and_source_mismatch_cannot_force_resume(self):
        self.execute(self.journal('manifest.sqlite3'))
        other=deepcopy(self.c);other['phases'][0]['duration_s']=3
        for c,m in ((other,{'fake.py':'frozen'}),(self.c,{'fake.py':'changed'})):
            with self.assertRaises(DurableRunError):
                DurableRunJournal(self.root/'manifest.sqlite3',c,source_manifest=m,origin_pack_id='one_origin')

    def test_compact_capture_changes_no_retained_observation_or_internal_state(self):
        full=self.execute(self.journal('full.sqlite3',retain_diagnostics=True))
        compact=self.execute(self.journal('compact.sqlite3',retain_diagnostics=False))
        for actual,expected in zip(compact['observations'],full['observations']):
            self.assertEqual(actual,{key:expected[key] for key in actual})
        self.assertEqual(compact['final_checkpoint'],full['final_checkpoint'])
        self.assertTrue(full['cell_samples'])
        self.assertEqual(compact['cell_samples'],[])


class DurableTransactionTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'run.sqlite3'
        self.c=config()

    def journal(self):
        return DurableRunJournal(self.path,self.c,source_manifest={'test':'frozen'},origin_pack_id='origin')

    def test_failed_transaction_leaves_the_previous_state_and_prefix_together(self):
        j=self.journal()
        streams={key:[] for key in STREAM_KEYS};streams['observations']=[{'timestamp_s':0}]
        j.save({'elapsed':0},streams,'running',{'rows':1})
        before=self.path.read_bytes()
        # A duplicate append violates the stream primary key after BEGIN; the
        # state update must not survive the failed transaction.
        j._counts['observations']=0
        with self.assertRaises(sqlite3.IntegrityError):
            j.save({'elapsed':1},streams,'running',{'rows':2})
        restored=self.journal().load()
        self.assertEqual(restored['state'],{'elapsed':0})
        self.assertEqual(restored['streams']['observations'],[{'timestamp_s':0}])
        self.assertEqual(self.path.read_bytes(),before)

    def test_stale_writer_and_corrupt_chunk_are_rejected(self):
        first,second=self.journal(),self.journal()
        streams={key:[] for key in STREAM_KEYS};streams['observations']=[{'timestamp_s':0}]
        first.save({'elapsed':0},streams,'running',{'rows':1})
        with self.assertRaises(DurableRunError):
            second.save({'elapsed':1},streams,'running',{'rows':1})
        with closing(sqlite3.connect(self.path)) as db:
            with db:
                db.execute("UPDATE chunks SET payload=x'0000'")
        with self.assertRaises(DurableRunError):
            self.journal().load()

    def test_initial_checkpoint_and_origin_must_match_saved_lineage(self):
        self.journal()
        for initial,origin in (({'elapsed_s':123},'origin'),(None,'different_origin')):
            with self.assertRaises(DurableRunError):
                DurableRunJournal(self.path,self.c,source_manifest={'test':'frozen'},
                    initial_state=initial,origin_pack_id=origin)


if __name__=='__main__':
    unittest.main()
