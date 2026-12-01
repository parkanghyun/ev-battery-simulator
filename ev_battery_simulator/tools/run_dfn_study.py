"""Run a fixed TOTAL of real DFN taxi cycles with durable partial-stage resume.

This is a separate study runner. It never opens a user's ordinary battery ledger,
and never changes a model parameter, time step, grid or tolerance for speed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import uuid
import csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYBAMM_DISABLE_TELEMETRY', 'true')

from evsim.config import ConfigError, validate_config
from evsim.public_output import RAW_FIELDS, TEMPERATURE_CHANNEL, finalize_public_output, public_contract


class StudyBusy(RuntimeError):
    pass


class StudyLock:
    """Kernel lock: a stale PID/lock file never grants another writer access."""
    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('a+b')
        if self.path.stat().st_size == 0:
            self.handle.write(b'0')
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            self.handle = None
            raise StudyBusy('이미 이 실험을 계산 중입니다. 중복 실행하지 않습니다.') from exc
        return self

    def __exit__(self, *_):
        if self.handle:
            try:
                self.handle.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf-8')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('xb') as handle:
        handle.write(encode(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def source_manifest(config):
    """Pin actual execution sources, calibration, versions and input profiles."""
    paths = {Path(__file__).resolve()}
    engine = ROOT.parent/'ev_battery_electrochemical'
    for directory in (ROOT/'evsim', engine/'echem', ROOT/'calibration', engine/'calibration'):
        paths.update(p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.csv')
                     and '__pycache__' not in p.parts)
    aging = engine/'datasets/e78_aging_model.json'
    if aging.exists():
        paths.add(aging)
    reference = engine/'datasets/id3_reference'
    paths.update(p for p in reference.glob('*') if p.is_file())
    for phase in config['phases']:
        if 'profile_csv' in phase:
            path = (ROOT/phase['profile_csv']).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ConfigError('Study drive input must be an existing project profile')
            paths.add(path)
    versions = {'python':sys.version.split()[0]}
    for package in ('pybamm','pybammsolvers','casadi','numpy','scipy'):
        versions[package] = importlib.metadata.version(package)
    return dict(files={str(p.relative_to(ROOT.parent)).replace('\\','/'):file_sha(p) for p in sorted(paths)},
                versions=versions)


def validate_protocol(protocol):
    if not isinstance(protocol, dict) or set(protocol) != {'config', 'study'}:
        raise ConfigError('Study protocol requires config and study')
    result = deepcopy(protocol)
    c = result['config'] = validate_config(result['config'])
    b, s = c['battery'], result['study']
    if (b['model'] != 'DFN' or b['series_groups'] != 108 or b['parallel_cells'] != 2
            or b['modules'] != 9 or b.get('dfn_resolution','full') != 'full'
            or b.get('dfn_parallel_workers',1) != 4 or not c.get('lifetime',{}).get('enabled')):
        raise ConfigError('Taxi study requires the unchanged full108S2P216-cell DFN with4 workers')
    if type(s.get('target_cycles')) is not int or not 1 <= s['target_cycles'] <= 10000:
        raise ConfigError('target_cycles is the total number of completed study cycles')
    for key in ('cycle_duration_s','operating_duration_s','charge_budget_s'):
        if isinstance(s.get(key),bool) or not isinstance(s.get(key),(int,float)) or s[key] <= 0:
            raise ConfigError('Study schedule durations must be positive')
    if abs(s['operating_duration_s']+s['charge_budget_s']-s['cycle_duration_s']) > 1e-6:
        raise ConfigError('Operating time and charge/parking envelope must fill the study cycle')
    if c.get('cycling',{}).get('cycle_count') != s['target_cycles']:
        raise ConfigError('The engine protocol and study total cycle count disagree')
    if not any(p['mode']=='charge' for p in c['phases']) or not any(p['mode']=='drive' for p in c['phases']):
        raise ConfigError('Each operational cycle needs driving and an external charge')
    if s.get('budget_usd') is not None:
        for key in ('budget_usd','hourly_rate_usd'):
            if isinstance(s.get(key),bool) or not isinstance(s.get(key),(int,float)) or s[key] <= 0:
                raise ConfigError('Budget and pinned hourly rate must be positive')
    return result


class Usage:
    """Persist active worker wall time; this is NOT an AWS billing hard limit."""
    def __init__(self, output, study):
        self.path = Path(output)/'usage.json'
        self.study = study
        old = load_json(self.path) if self.path.exists() else {}
        self.base = float(old.get('active_worker_wall_s',0.))
        self.started = time.monotonic()

    def snapshot(self):
        seconds = self.base+max(0.,time.monotonic()-self.started)
        rate = self.study.get('hourly_rate_usd')
        return dict(updated_utc=now(),active_worker_wall_s=seconds,hourly_rate_usd=rate,
                    estimated_compute_usd=seconds*rate/3600 if rate else None,
                    budget_usd=self.study.get('budget_usd'),
                    accounting_scope='Active study worker wall time, including initialization/export. Not actual AWS billing; powered-on idle, storage, IP and other services are excluded.')

    def save(self):
        value = self.snapshot()
        atomic_json(self.path,value)
        return value

    def exhausted(self):
        value = self.snapshot()
        limit = self.study.get('budget_usd')
        return limit is not None and value['estimated_compute_usd'] >= limit


def _archive_files(folder):
    return {p.relative_to(folder).as_posix():dict(bytes=p.stat().st_size,sha256=file_sha(p))
            for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'segment.json'}


def validate_archive(folder, index):
    folder = Path(folder)
    record = load_json(folder/'segment.json')
    if (record.get('finalized') is not True or record.get('cycle_id') != index
            or record.get('experiment_cycle_index') != index or record.get('status') != 'completed'):
        raise RuntimeError('완료 확정되지 않은 회차를 완료 횟수에 포함하지 않습니다.')
    if _archive_files(folder) != record.get('files'):
        raise RuntimeError('완료 회차의 파일 크기 또는 SHA256이 다릅니다.')
    for required in ('team_data/raw_input.csv','team_data/metadata.json','private/final_checkpoint.json.gz'):
        if required not in record['files']:
            raise RuntimeError('완료 회차의 필수 결과가 없습니다: '+required)
    return record


def accepted_cycles(output):
    records = []
    for folder in sorted((Path(output)/'segments').glob('cycle_*')):
        index = len(records)+1
        if folder.name != f'cycle_{index:06d}' or not folder.is_dir():
            raise RuntimeError('완료 회차에 누락·중복·설명되지 않은 폴더가 있습니다.')
        records.append(validate_archive(folder,index))
    return records


def _checkpoint_from_archive(output, index):
    path = Path(output)/'segments'/f'cycle_{index:06d}'/'private/final_checkpoint.json.gz'
    with gzip.open(path,'rt',encoding='utf-8') as handle:
        return json.load(handle)


def _combine_rows(results):
    """One exact boundary observation per vehicle/cycle; never interpolate."""
    previous = None
    for result_index,result in enumerate(results):
        for row_index,row in enumerate(result['observations']):
            timestamp = float(row['timestamp_s'])
            if previous is not None and abs(timestamp-previous) <= 1e-9:
                if result_index and row_index==0:
                    continue  # The next segment's zero-duration boundary row.
                raise RuntimeError('Duplicate observation time inside a saved stage')
            if previous is not None and timestamp < previous:
                raise RuntimeError('A resumed stage moved its observation clock backwards')
            yield row
            previous = timestamp


def _cycle_metrics(results):
    rows = list(_combine_rows(results))
    first,last = rows[0],rows[-1]
    diff = lambda field:float(last.get(field,0))-float(first.get(field,0))
    return dict(observation_rows=len(rows),start_timestamp_s=first['timestamp_s'],end_timestamp_s=last['timestamp_s'],
        duration_s=float(last['timestamp_s'])-float(first['timestamp_s']),distance_km=diff('odometer_km'),
        discharge_ah=diff('cumulative_discharge_ah'),charge_ah=diff('cumulative_charge_ah'),
        discharge_kwh=diff('cumulative_discharge_kwh'),charge_kwh=diff('cumulative_charge_kwh'),
        minimum_soc_bms_pct=min(float(r['soc_bms_pct']) for r in rows),
        initial_soc_bms_pct=first['soc_bms_pct'],final_soc_bms_pct=last['soc_bms_pct'],
        final_soh_bms_pct=last.get('soh_bms_pct'),
        total_efc=results[-1].get('lifetime',{}).get('total_efc'),
        max_battery_temperature_c=max(float(r.get('battery_temp_max_c',r[TEMPERATURE_CHANNEL])) for r in rows))


def archive_cycle(output, index, results, manifest):
    """Publish the existing exact six-column contract, without giant VIT tables."""
    output = Path(output)
    target = output/'segments'/f'cycle_{index:06d}'
    if target.exists():
        return validate_archive(target,index)
    stage = output/'private/working'/f'cycle_{index:06d}_{uuid.uuid4().hex}'
    team = stage/'team_data'
    team.mkdir(parents=True,exist_ok=False)
    (stage/'private').mkdir()
    metrics = _cycle_metrics(results)
    fields = ('timestamp_s','cycle_id','pack_voltage_v','pack_current_a',TEMPERATURE_CHANNEL)
    with (team/'obd_timeseries.csv').open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for row in _combine_rows(results):
            writer.writerow({key:row[key] for key in fields})
        handle.flush();os.fsync(handle.fileno())
    metadata = dict(status='completed',observation_rows=metrics['observation_rows'],columns=len(fields),
        study_id=manifest['study_id'],origin_pack_id=manifest['origin_pack_id'],
        lifetime=dict(results[-1].get('lifetime',{}),battery_id=manifest['battery_id']),
        cycle_protocol=dict(requested_cycles=manifest['target_cycles'],completed_cycles=1,
            experiment_cycle_index=index,cycle_id=index,preparation_counted_as_cycle=False,
            definition='One actual taxi half-day operation, external recharge and computed parking to the fixed half-day boundary.'),
        cycle_metrics=metrics,physics_resolution='216 independently integrated DFN cell states',
        sampling_note='Original accepted variable sampling: drive1s, powered waits/charge/park configured separately; no interpolation.',
        diagnostic_retention='No per-time per-cell VIT/truth tables. Full latest physical/BMS checkpoint and all pack observations are preserved.',
        actual_preprocessor_execution_verified=False)
    atomic_json(stage/'manifest.json',metadata)
    atomic_json(team/'metadata.json',metadata)
    finalize_public_output(stage,vehicle_id=manifest['battery_id'])
    checkpoint=results[-1]['final_checkpoint']
    with gzip.open(stage/'private/final_checkpoint.json.gz','wt',encoding='utf-8',compresslevel=6) as handle:
        json.dump(checkpoint,handle,separators=(',',':'),allow_nan=False)
    for path in stage.rglob('*'):
        if path.is_file():
            with path.open('r+b') as handle:
                handle.flush();os.fsync(handle.fileno())
    record=dict(finalized=True,status='completed',cycle_id=index,experiment_cycle_index=index,
        completed_utc=now(),metrics=metrics,origin_pack_id=manifest['origin_pack_id'],files=_archive_files(stage))
    atomic_json(stage/'segment.json',record)
    target.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(target)
    return validate_archive(target,index)


def publish_combined(output, records, manifest, status, reason=''):
    """Rebuild atomically from verified complete archives; a crash cannot append twice."""
    output=Path(output)
    team=output/'team_data'
    team.mkdir(exist_ok=True)
    temporary=team/('.raw_input.'+uuid.uuid4().hex+'.tmp')
    rows=0
    with temporary.open('x',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=RAW_FIELDS)
        writer.writeheader()
        for record in records:
            path=output/'segments'/f"cycle_{record['cycle_id']:06d}"/'team_data/raw_input.csv'
            with path.open(encoding='utf-8',newline='') as source:
                reader=csv.DictReader(source)
                if tuple(reader.fieldnames or ())!=RAW_FIELDS:
                    raise RuntimeError('Saved cycle CSV contract changed')
                for row in reader:
                    if row['vehicle_id']!=manifest['battery_id'] or int(row['cycle_id'])!=record['cycle_id']:
                        raise RuntimeError('Saved cycle identity differs from archive')
                    writer.writerow(row);rows+=1
        handle.flush();os.fsync(handle.fileno())
    temporary.replace(team/'raw_input.csv')
    value=dict(status=status,stop_reason=reason,study_id=manifest['study_id'],origin_pack_id=manifest['origin_pack_id'],
        columns=6,observation_rows=rows,public_export=public_contract(),
        cycle_protocol=dict(requested_cycles=manifest['target_cycles'],completed_cycles=len(records),
            cycle_ids=[r['cycle_id'] for r in records],preparation_counted_as_cycle=False,
            total_target_not_additional_cycles=True,cycle_is_not_efc=True),
        completed_cycle_metrics=[r['metrics'] for r in records],
        incomplete_cycle_policy='Active partial observations remain in private/runtime SQLite and are not presented as complete cycles.',
        actual_preprocessor_execution_verified=False)
    atomic_json(team/'metadata.json',value)
    atomic_json(output/'progress.json',dict(updated_utc=now(),status=status,reason=reason,
        completed_cycles=len(records),target_cycles=manifest['target_cycles'],origin_pack_id=manifest['origin_pack_id']))
    return value


def _prepare(output, protocol_path):
    output=Path(output)
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        protocol=validate_protocol(load_json(output/'protocol.json'))
        if protocol_path and digest(validate_protocol(load_json(protocol_path)))!=digest(protocol):
            raise ConfigError('다른 설정으로 저장된 실험을 이어서 돌릴 수 없습니다.')
        manifest=load_json(manifest_path)
        if digest(protocol)!=manifest['protocol_sha256'] or source_manifest(protocol['config'])!=manifest['source_manifest']:
            raise ConfigError('실험 설정·코드·보정·실행 환경이 달라졌습니다. 기록을 보존하고 중단합니다.')
        return protocol,manifest
    if not protocol_path:
        raise ConfigError('첫 실행에는 --protocol 설정 파일이 필요합니다.')
    unexpected=[p.name for p in output.iterdir() if p.name not in ('private','control')]
    if unexpected:
        raise ConfigError('설명되지 않은 기존 실험 파일을 덮어쓰지 않습니다: '+str(unexpected))
    protocol=validate_protocol(load_json(protocol_path))
    c,s=protocol['config'],protocol['study']
    manifest=dict(schema='durable_DFN_taxi_study_v1',study_id=output.name,created_utc=now(),
        battery_id=c['lifetime']['battery_id'],origin_pack_id='dfn_taxi_'+uuid.uuid4().hex,
        target_cycles=s['target_cycles'],protocol_sha256=digest(protocol),source_manifest=source_manifest(c),
        model='full216_cell_DFN_E78',ordinary_user_history_opened=False,
        accounting_note='Worker compute budget is an estimate, not an AWS billing hard cap.')
    atomic_json(output/'protocol.json',protocol)
    atomic_json(manifest_path,manifest)
    return protocol,manifest


def _off_rest_config(base, seconds, index, study):
    c=deepcopy(base)
    c['phases']=[dict(name='depot_off_park',mode='rest',duration_s=seconds,
        ambient_temperature_c=base['phases'][0]['ambient_temperature_c'],
        park_power_w=study.get('off_park_power_w',20),sample_period_s=study.get('park_sample_period_s',300),
        cycle_stage='rest_after_charge')]
    c['cycle_context']=dict(cycle_id=index,cycle_stage='rest_after_charge',complete_cycle_on_success=False)
    return validate_config(c)


def run_study(output, protocol_path=None, *, resume=False, progress=print):
    """Execute/resume the immutable total target. Never run two study writers."""
    from evsim.durable_run import DurableRunJournal
    from evsim.simulator import run_simulation
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    with StudyLock(output/'private/study_worker.lock'):
        protocol,manifest=_prepare(output,protocol_path)
        base,study=protocol['config'],protocol['study']
        records=accepted_cycles(output)
        if len(records)>manifest['target_cycles']:
            raise RuntimeError('완료 회차가 목표보다 많습니다. 추가 계산을 시작하지 않습니다.')
        if len(records)==manifest['target_cycles']:
            # The archive rename can survive a crash before the final progress
            # write. Completed archives, never a stale paused/PID file, decide.
            prior=load_json(output/'worker_status.json') if (output/'worker_status.json').exists() else {}
            prior.update(status='completed',reason='',updated_utc=now(),completed_cycles=len(records),
                         target_cycles=manifest['target_cycles'],active={})
            atomic_json(output/'worker_status.json',prior)
            return publish_combined(output,records,manifest,'completed')
        control=output/'control';control.mkdir(exist_ok=True)
        pause_path=control/'pause.request'
        previous=load_json(output/'worker_status.json') if (output/'worker_status.json').exists() else {}
        if (pause_path.exists() or previous.get('status')=='paused') and not resume:
            raise ConfigError('일시정지된 실험입니다. --resume을 명시해야 이어서 실행합니다.')
        usage=Usage(output,study)
        if usage.exhausted() or (control/'budget_stop.json').exists():
            raise ConfigError('누적 계산 예산에 도달했습니다. 기존 예산을 초기화하거나 임의 재개하지 않습니다.')
        if resume and pause_path.exists():
            pause_path.unlink()
        state=_checkpoint_from_archive(output,len(records)) if records else None
        runtime=output/'private/runtime';runtime.mkdir(parents=True,exist_ok=True)
        active={}
        last_disk_check=[-float('inf'),None]

        def status(value, reason=''):
            if value=='paused' and (control/'budget_stop.json').exists():
                reason='budget_limit: 예산 중단 요청에 따라 확정 상태를 저장하고 일시정지했습니다.'
            atomic_json(output/'worker_status.json',dict(updated_utc=now(),pid=os.getpid(),status=value,
                reason=reason,completed_cycles=len(records),target_cycles=manifest['target_cycles'],
                active=active,usage=usage.save(),origin_pack_id=manifest['origin_pack_id']))

        def stop_check(row):
            if usage.exhausted():
                detail=dict(reason='budget_limit',updated_utc=now(),usage=usage.save())
                atomic_json(control/'budget_stop.json',detail)
                pause_path.write_text('budget_limit\n',encoding='utf-8')
                return dict(status='paused',reason='budget_limit: 누적 계산 예산에 도달해 저장 후 일시정지합니다.')
            clock=time.monotonic()
            if clock-last_disk_check[0]>=2:
                last_disk_check[:]=[clock,shutil.disk_usage(output).free]
            if last_disk_check[1]<study.get('min_free_gib',4)*1024**3:
                return dict(status='paused',reason='disk_guard: 저장 공간이 안전 한도보다 작아 저장 후 일시정지합니다.')
            temperature=float(row.get('battery_temp_max_c',row.get(TEMPERATURE_CHANNEL,0)))
            if temperature>study.get('max_battery_temperature_c',60):
                return 'battery_temperature_guard: 배터리 온도 안전 한도를 초과했습니다.'
            if row.get('mode')!='charge' and float(row.get('soc_bms_pct',100))<study.get('min_driving_soc_pct',20)-1e-8:
                return 'low_SOC_guard: 목표 거리 이전에 운행 SOC 하한에 도달했습니다.'
            return None

        def on_checkpoint(info):
            active.update(info)
            status('running')

        def segment(config, path, initial):
            active.clear()
            active.update(cycle_id=config['cycle_context']['cycle_id'],journal=str(path),
                          stage='off_park' if config['phases'][0]['name']=='depot_off_park' else 'operation')
            status('running')
            journal=DurableRunJournal(path,config,source_manifest=manifest['source_manifest'],
                initial_state=initial,origin_pack_id=manifest['origin_pack_id'],pause_path=pause_path,
                save_interval_s=10,retain_diagnostics=False,stop_check=stop_check,on_checkpoint=on_checkpoint)
            if journal.info().get('status')=='failed':
                raise RuntimeError('이 단계에 계산 오류가 저장되어 있습니다. 원인을 확인하기 전에는 강제 재개하지 않습니다.')
            result=journal.load_result()
            if result is None:
                result=run_simulation(config,progress=progress,durable=journal)
            return result

        old_handlers={}
        def request_pause(signum,_frame):
            pause_path.write_text('signal_'+str(signum)+'\n',encoding='utf-8')
            progress('중단 요청을 받았습니다. 현재 확정 구간을 저장한 뒤 멈춥니다.')
        for name in ('SIGINT','SIGTERM'):
            number=getattr(signal,name,None)
            if number is not None:
                try:
                    old_handlers[number]=signal.signal(number,request_pause)
                except ValueError:
                    pass  # Unit-test threads cannot install process signal handlers.
        try:
            status('running')
            if not records and state is None and abs(base['battery']['initial_soc_pct']-base['cycling']['upper_soc_pct'])>.1:
                from run_cycles import _conditioning_config
                preparation=_conditioning_config(base,base['battery']['initial_soc_pct'])
                prepared=segment(preparation,runtime/'conditioning_000000.sqlite3',None)
                if prepared['status']!='completed':
                    status(prepared['status'],prepared.get('stop_reason',''))
                    return publish_combined(output,records,manifest,prepared['status'],prepared.get('stop_reason',''))
                state=prepared['final_checkpoint']
            while len(records)<manifest['target_cycles']:
                index=len(records)+1
                if source_manifest(base)!=manifest['source_manifest']:
                    raise ConfigError('실행 중 소스·보정·실행환경이 바뀌었습니다. 다음 회차를 시작하지 않습니다.')
                guard=stop_check({})
                if guard or pause_path.exists():
                    reason=guard.get('reason','') if isinstance(guard,dict) else guard or '사용자 일시정지 요청'
                    status('paused',reason)
                    return publish_combined(output,records,manifest,'paused',reason)
                operation=deepcopy(base)
                operation['cycle_context']=dict(cycle_id=index,cycle_stage='discharge',complete_cycle_on_success=True)
                progress(f'실험 {index}/{manifest["target_cycles"]}회차 시작 · 완료 {len(records)}회')
                result=segment(validate_config(operation),runtime/f'cycle_{index:06d}_operation.sqlite3',state)
                if result['status']!='completed' or not result.get('cycle_completed',False):
                    reason=result.get('stop_reason','주행·충전 회차가 끝나지 않았습니다.')
                    status(result['status'],reason)
                    return publish_combined(output,records,manifest,result['status'],reason)
                phases=[result]
                actual=float(result['duration_s'])
                if actual>study['cycle_duration_s']+1e-6:
                    raise RuntimeError('교대 시간표를 초과했습니다. 완료 회차로 세지 않습니다.')
                if study.get('expected_distance_km') is not None:
                    metric=_cycle_metrics(phases)
                    if abs(metric['distance_km']-study['expected_distance_km'])>study.get('distance_tolerance_km',.001):
                        raise RuntimeError('실제 주행거리가 실험 거리와 다릅니다. 완료 회차로 세지 않습니다.')
                remaining=study['cycle_duration_s']-actual
                if remaining>=1:
                    off=_off_rest_config(base,remaining,index,study)
                    rested=segment(off,runtime/f'cycle_{index:06d}_offpark.sqlite3',result['final_checkpoint'])
                    if rested['status']!='completed':
                        reason=rested.get('stop_reason','교대 종료 후 주차가 끝나지 않았습니다.')
                        status(rested['status'],reason)
                        return publish_combined(output,records,manifest,rested['status'],reason)
                    phases.append(rested)
                elif remaining>1e-6:
                    raise RuntimeError('1초 미만 남은 시간표를 임의로 늘이거나 생략하지 않습니다.')
                records.append(archive_cycle(output,index,phases,manifest))
                state=phases[-1]['final_checkpoint']
                publish_combined(output,records,manifest,'running')
                status('running')
                progress(f'저장 완료 · {len(records)}/{manifest["target_cycles"]}회 · 실제 누적 EFC={records[-1]["metrics"].get("total_efc")}')
                del phases,result
                gc.collect()
            active.clear();status('completed')
            progress(f'완료 확정 · {len(records)}/{manifest["target_cycles"]}회 · CSV 저장 완료')
            return publish_combined(output,records,manifest,'completed')
        except BaseException as exc:
            status('failed',str(exc))
            raise
        finally:
            usage.save()
            for number,handler in old_handlers.items():
                signal.signal(number,handler)


def inspect_study(output):
    output=Path(output).resolve()
    value=load_json(output/'worker_status.json') if (output/'worker_status.json').exists() else {'status':'not_started'}
    path=value.get('active',{}).get('journal')
    if path and Path(path).is_file():
        from evsim.durable_run import durable_status
        value['latest_saved_state']=durable_status(path)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--protocol',type=Path)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--resume',action='store_true')
    action.add_argument('--pause',action='store_true')
    action.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if args.pause:
        if not (args.study/'manifest.json').is_file():
            raise ConfigError('존재하는 실험에만 일시정지를 요청할 수 있습니다.')
        path=args.study/'control/pause.request'
        path.parent.mkdir(exist_ok=True)
        path.write_text('user_pause\n',encoding='utf-8')
        print('일시정지 요청 완료. 현재 확정 구간을 저장하고 멈춥니다.',flush=True)
    elif args.status:
        print(json.dumps(inspect_study(args.study),ensure_ascii=False,indent=2),flush=True)
    else:
        result=run_study(args.study,args.protocol,resume=args.resume)
        print('상태:',result['status'],flush=True)


if __name__=='__main__':
    main()
