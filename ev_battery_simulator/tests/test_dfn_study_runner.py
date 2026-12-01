"""Study orchestration tests; no cell solve, cycle integration or AWS access."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsim.config import ROOT, ConfigError
from evsim.public_output import RAW_FIELDS
from tools import run_dfn_study as runner


def protocol():
    c=json.loads((ROOT/'configs/cycles_dfn.json').read_text(encoding='utf-8-sig'))
    c['battery'].update(initial_soc_pct=80,charge_target_soc_pct=80,dfn_parallel_workers=4)
    c['lifetime']['battery_id']='taxi_mock'
    c['cycling'].update(cycle_count=2,upper_soc_pct=80,lower_soc_pct=20)
    c['phases']=[dict(name='drive',mode='drive',duration_s=2,ambient_temperature_c=20,
        profile_csv='profiles/city.csv',cycle_stage='discharge'),
        dict(name='charge',mode='charge',duration_s=2,ambient_temperature_c=20,
        charger_type='DC',charger_power_kw=50,charger_efficiency=.96,sample_period_s=1,
        cycle_stage='charge',stop_soc_pct=80,stop_when='above')]
    return dict(config=c,study=dict(target_cycles=2,cycle_duration_s=6,
        operating_duration_s=2,charge_budget_s=4,min_free_gib=4,
        expected_distance_km=1,off_park_power_w=20))


class FakeJournal:
    created=[]
    pause_once=False
    computations=[]
    def __init__(self,path,config,**kwargs):
        self.path=Path(path);self.config=deepcopy(config);self.kw=kwargs
        self.created.append(self)
        self.path.parent.mkdir(parents=True,exist_ok=True)

    def info(self):
        return json.loads(self.path.read_text()).get('info',{}) if self.path.exists() else {'status':'new'}

    def load_result(self):
        if self.path.exists():
            value=json.loads(self.path.read_text())
            if value['result']['status'] in ('completed','stopped_at_limit'):
                return value['result']
        return None


def fake_run(config,progress,durable):
    """Small deterministic stream whose accepted prefix survives a fake restart."""
    saved=json.loads(durable.path.read_text()) if durable.path.exists() else None
    off=config['phases'][0]['name']=='depot_off_park'
    initial=durable.kw['initial_state'] or {}
    offset=initial.get('elapsed_s',0.)
    index=config['cycle_context']['cycle_id']
    end=config['phases'][0]['duration_s'] if off else 3.
    previous=(initial.get('observer') or {}).get('odometer',0.)
    def row(t):
        return dict(timestamp_s=offset+t,cycle_id=index,pack_voltage_v=400.-t/100,
            pack_current_a=.05 if off else (10 if t<2 else -5),module_01_temperature_c=20.,
            soc_bms_pct=80.,soh_bms_pct=100.,odometer_km=previous+(0 if off else min(t,2)/2),
            cumulative_discharge_ah=(offset+t)/3600,cumulative_charge_ah=(offset+t)/7200,
            cumulative_charge_kwh=0.,cumulative_discharge_kwh=0.,battery_temp_max_c=20.,
            mode='rest' if off else 'drive')
    rows=saved['result']['observations'] if saved else [row(0)]
    resume_at=rows[-1]['timestamp_s']-offset
    status='completed';reason=''
    elapsed=end
    for i in range(int(resume_at)+1,int(end)+1):
        FakeJournal.computations.append((index,'off' if off else 'op',i));rows.append(row(i))
        if FakeJournal.pause_once and not off:
            FakeJournal.pause_once=False;status='paused';reason='사용자 중단';elapsed=i;break
    complete=status=='completed' and not off
    checkpoint=dict(elapsed_s=offset+elapsed,pack={'mock_full_state':offset+elapsed},
        observer={'odometer':rows[-1]['odometer_km']},last_cycle_id=index,
        completed_cycles=initial.get('completed_cycles',0)+int(complete))
    result=dict(config=config,observations=rows,status=status,stop_reason=reason,
        cycle_completed=complete,duration_s=elapsed,final_checkpoint=checkpoint,
        lifetime=dict(origin_pack_id=durable.kw['origin_pack_id'],total_efc=(offset+elapsed)/1000))
    info=dict(status=status,phase_index=0,phase_elapsed_s=elapsed,elapsed_s=elapsed,
        absolute_time_s=offset+elapsed,rows=len(rows),last_observation=rows[-1])
    durable.path.write_text(json.dumps({'result':result,'info':info}),encoding='utf-8')
    durable.kw['on_checkpoint'](info)
    return result


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.study=self.root/'study';self.protocol=self.root/'protocol.json'
        self.protocol.write_text(json.dumps(protocol()),encoding='utf-8')
        FakeJournal.created=[];FakeJournal.computations=[];FakeJournal.pause_once=False
        patch('evsim.durable_run.DurableRunJournal',FakeJournal).start()
        patch('evsim.simulator.run_simulation',fake_run).start()
        patch.object(runner,'source_manifest',return_value={'sources':'fixed-test-only'}).start()
        self.addCleanup(patch.stopall)

    def execute(self,**kwargs):
        return runner.run_study(self.study,self.protocol,progress=lambda _:None,**kwargs)

    def test_total_target_does_not_add_another_two_cycles_on_second_launch(self):
        result=self.execute()
        self.assertEqual(result['cycle_protocol']['completed_cycles'],2)
        count=len(FakeJournal.computations)
        result=self.execute()
        self.assertEqual(len(FakeJournal.computations),count)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(runner._checkpoint_from_archive(self.study,2)['elapsed_s'],12)
        fields=(self.study/'team_data/raw_input.csv').read_text().splitlines()[0].split(',')
        self.assertEqual(tuple(fields),RAW_FIELDS)
        self.assertEqual(result['observation_rows'],14)
        self.assertEqual(len({j.kw['origin_pack_id'] for j in FakeJournal.created}),1)

    def test_pause_resume_preserves_prefix_and_does_not_replay_accepted_intervals(self):
        FakeJournal.pause_once=True
        first=self.execute()
        self.assertEqual(first['status'],'paused')
        self.assertEqual(first['cycle_protocol']['completed_cycles'],0)
        before=(self.study/'private/runtime/cycle_000001_operation.sqlite3').read_text()
        self.assertEqual(json.loads(before)['result']['observations'][-1]['timestamp_s'],1)
        with self.assertRaises(ConfigError):
            self.execute()
        final=self.execute(resume=True)
        self.assertEqual(final['status'],'completed')
        self.assertEqual(FakeJournal.computations.count((1,'op',1)),1)
        self.assertEqual(final['cycle_protocol']['completed_cycles'],2)

    def test_archive_rename_before_progress_update_is_recovered_without_recompute(self):
        real=runner.publish_combined
        def fail_once(output,records,manifest,status,reason=''):
            if len(records)==1:
                raise RuntimeError('power loss after archive rename')
            return real(output,records,manifest,status,reason)
        with patch.object(runner,'publish_combined',side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError,'power loss'):
                self.execute()
        count=FakeJournal.computations.count((1,'op',1))
        final=self.execute(resume=True)
        self.assertEqual(FakeJournal.computations.count((1,'op',1)),count)
        self.assertEqual(final['status'],'completed')

    def test_changed_protocol_refuses_resume_without_resetting_saved_prefix(self):
        FakeJournal.pause_once=True;self.execute()
        snapshot=(self.study/'private/runtime/cycle_000001_operation.sqlite3').read_bytes()
        value=protocol();value['config']['seed']=99
        self.protocol.write_text(json.dumps(value))
        with self.assertRaises(ConfigError):
            self.execute(resume=True)
        self.assertEqual((self.study/'private/runtime/cycle_000001_operation.sqlite3').read_bytes(),snapshot)

    def test_modified_completed_csv_is_not_counted_as_valid_archive(self):
        self.execute()
        path=self.study/'segments/cycle_000001/team_data/raw_input.csv'
        path.write_text(path.read_text()+'bad\n')
        with self.assertRaisesRegex(RuntimeError,'SHA256'):
            self.execute()

    def test_kernel_lock_blocks_duplicate_writer(self):
        with runner.StudyLock(self.root/'lock'):
            with self.assertRaises(runner.StudyBusy):
                with runner.StudyLock(self.root/'lock'):
                    pass

    def test_host_budget_marker_cannot_be_cleared_by_resume(self):
        FakeJournal.pause_once=True;self.execute()
        runner.atomic_json(self.study/'control/budget_stop.json',{'reason':'budget_limit'})
        count=len(FakeJournal.computations)
        with self.assertRaisesRegex(ConfigError,'예산'):
            self.execute(resume=True)
        self.assertEqual(len(FakeJournal.computations),count)

    def test_duplicate_time_inside_a_segment_is_rejected(self):
        row={'timestamp_s':1}
        with self.assertRaisesRegex(RuntimeError,'Duplicate'):
            list(runner._combine_rows([{'observations':[row,row]}]))

    def test_low_disk_pauses_before_any_physical_segment_is_created(self):
        with patch.object(runner.shutil,'disk_usage',return_value=SimpleNamespace(free=1024)):
            result=self.execute()
        self.assertEqual(result['status'],'paused')
        self.assertIn('disk_guard',result['stop_reason'])
        self.assertEqual(FakeJournal.created,[])

    def test_worker_budget_usage_accumulates_across_restart(self):
        clock=[100.]
        study=dict(budget_usd=20,hourly_rate_usd=.30)
        with patch.object(runner.time,'monotonic',side_effect=lambda:clock[0]):
            first=runner.Usage(self.root,study)
            clock[0]+=3600
            self.assertAlmostEqual(first.save()['estimated_compute_usd'],.30)
            clock[0]+=9999  # Downtime is not active-worker cost.
            second=runner.Usage(self.root,study)
            clock[0]+=3600
            self.assertAlmostEqual(second.save()['estimated_compute_usd'],.60)

    def test_completed_archive_wins_over_stale_pause_and_budget_marker(self):
        self.execute()
        runner.atomic_json(self.study/'control/budget_stop.json',{'reason':'budget_limit'})
        (self.study/'control/pause.request').write_text('budget_limit')
        before=len(FakeJournal.computations)
        final=self.execute()
        self.assertEqual(final['status'],'completed')
        self.assertEqual(len(FakeJournal.computations),before)


if __name__=='__main__':
    unittest.main()
