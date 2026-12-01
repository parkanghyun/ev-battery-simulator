"""Dedicated-host budget guard. Default is read-only; shutdown needs --execute.

The rate is a conservative budget assumption, not an AWS billing quote. Root
must first verify EC2 instance-initiated shutdown behaviour is Stop, not Terminate.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time

TERMINAL_FAILURES = {'failed', 'stopped_at_limit'}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.guard-tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load(path, fallback=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else fallback


def host_clock():
    return time.time(), float(Path('/proc/uptime').read_text().split()[0]), Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def worker_alive(status, study):
    """PID reuse or another user's process is not evidence our worker is alive."""
    pid = status.get('pid')
    if type(pid) is not int or pid <= 1:
        return False
    try:
        arguments = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
        return (any(Path(a).name == 'run_dfn_study.py' for a in arguments if a)
                and any(Path(a).is_absolute() and Path(a).resolve() == study for a in arguments if a))
    except (OSError, UnicodeError):
        return False


def checkpoint_evidence(study, status):
    """Validate the latest committed state BLOB without unpickling its contents."""
    active = status.get('active') or {}
    candidates = [Path(active['journal'])] if active.get('journal') else []
    candidates += sorted((study/'private/runtime').rglob('*.sqlite3'), key=lambda p:p.stat().st_mtime, reverse=True)
    candidates += sorted((study/'runtime').rglob('*.sqlite3'), key=lambda p:p.stat().st_mtime, reverse=True)
    seen=set()
    for path in candidates:
        path=path.resolve()
        if path in seen or not path.is_relative_to(study) or not path.is_file():
            continue
        seen.add(path)
        try:
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=.5)) as db:
                row=db.execute('SELECT revision,state,state_sha,updated_utc FROM runtime WHERE singleton=1').fetchone()
                if row and hashlib.sha256(row[1]).hexdigest()==row[2] and db.execute('PRAGMA quick_check(1)').fetchone()[0]=='ok':
                    return dict(kind='verified_atomic_sqlite', path=str(path), revision=row[0], updated_utc=row[3])
        except (OSError,sqlite3.Error,TypeError):
            continue
    # Completed execution clears active.journal. A finalized, checksum-matched
    # archive remains valid recovery evidence without decompressing its state.
    for folder in sorted((study/'segments').glob('cycle_*'),reverse=True):
        try:
            record=load(folder/'segment.json',{})
            index=record.get('cycle_id')
            required=('private/final_checkpoint.json.gz','team_data/raw_input.csv','team_data/metadata.json')
            if (type(index) is not int or index<1 or folder.name!=f'cycle_{index:06d}'
                    or record.get('finalized') is not True or record.get('status')!='completed'):
                continue
            valid=True
            for name in required:
                path=(folder/name).resolve()
                expected=record.get('files',{}).get(name,{})
                if (not path.is_relative_to(study) or not path.is_file()
                        or path.stat().st_size!=expected.get('bytes')
                        or hashlib.sha256(path.read_bytes()).hexdigest()!=expected.get('sha256')):
                    valid=False
                    break
            if valid:
                return dict(kind='verified_completed_archive',path=str(folder/required[0]),cycle_id=index,
                    updated_utc=record.get('completed_utc'))
        except (OSError,ValueError,TypeError):
            continue
    return None


def arm(study, *, budget=20., rate=.30, verified_stop=False, execute=False, clock=None):
    study=Path(study).resolve(strict=True)
    if (not study.is_dir() or not math.isfinite(budget) or budget<=0
            or not math.isfinite(rate) or rate<=0):
        raise ValueError('Valid study directory, positive budget and hourly rate required')
    record_path=study/'host_guard.json'
    if record_path.exists():
        raise ValueError('Guard record already exists; never reset its accumulated budget')
    now,uptime,boot=clock or host_clock()
    record=dict(schema_version=1,armed=True,study_path=str(study),budget_usd=budget,
        hourly_rate_usd=rate,rate_kind='conservative_budget_assumption_not_AWS_invoice',
        shutdown_behavior_verified_stop=verified_stop,accounted_active_host_s=0.,
        last_boot_id=boot,last_uptime_s=uptime,last_epoch=now,armed_epoch=now,
        grace_seconds=120.,idle_timeout_seconds=120.,poll_interval_seconds=30.,
        target_cycles=100,stop_on_completed=True,stop_on_failure=True)
    if execute:
        if verified_stop is not True:
            raise ValueError('Refuse to arm executable shutdown without verified EC2 Stop behaviour')
        atomic_json(record_path,record)
    return dict(action='armed' if execute else 'would_arm',record=record)


def tick(study, *, execute=False, clock=None, alive=None, evidence=None, poweroff=None):
    study=Path(study).resolve(strict=True)
    record_path=study/'host_guard.json'
    record=load(record_path)
    if not isinstance(record,dict) or record.get('schema_version')!=1 or Path(record.get('study_path','')).resolve()!=study:
        raise ValueError('Missing or mismatched immutable study guard record')
    if not record.get('armed'):
        return dict(action='disarmed',reason=record.get('disarm_reason'))
    if execute and record.get('shutdown_behavior_verified_stop') is not True:
        raise ValueError('Refuse host shutdown: EC2 Stop behaviour is not verified')
    now,uptime,boot=clock or host_clock()
    if record.get('shutdown_retry_boot_id') not in (None,boot):
        # A failed shutdown command may nevertheless be followed by a reboot.
        # Do not turn the next manual boot into an automatic shutdown loop.
        if execute:
            record.update(armed=False,disarmed_epoch=now,disarm_reason='new_boot_after_shutdown_attempt')
            atomic_json(record_path,record)
        return dict(action='disarmed' if execute else 'would_disarm',reason='new_boot_after_shutdown_attempt')
    same_boot=boot==record['last_boot_id']
    if same_boot and uptime<record['last_uptime_s']:
        raise ValueError('Host uptime moved backwards within one boot')
    # Across reboot, charge the new boot's uptime plus one unobserved timer
    # interval for the previous boot. Stopped/offline wall time is not charged.
    delta=uptime-record['last_uptime_s'] if same_boot else uptime+record.get('poll_interval_seconds',30.)
    total=record['accounted_active_host_s']+delta
    rate=float(record['hourly_rate_usd']); budget=float(record['budget_usd'])
    if not math.isfinite(rate) or rate<=0 or not math.isfinite(budget) or budget<=0:
        raise ValueError('Invalid persisted budget/rate')
    cost=total/3600*rate
    record.update(last_boot_id=boot,last_uptime_s=uptime,last_epoch=now,
        accounted_active_host_s=total,estimated_host_compute_usd=cost,
        remaining_budget_usd=max(0.,budget-cost))
    status=load(study/'worker_status.json',{})
    is_alive=(alive or worker_alive)(status,study)
    if is_alive:
        record.pop('inactive_since_active_s',None)
    else:
        record.setdefault('inactive_since_active_s',total)
    pending=record.get('pending_stop_reason')
    reserve_s=record['grace_seconds']+record.get('poll_interval_seconds',30.)
    if cost+reserve_s/3600*rate>=budget:
        pending='budget_limit'
    elif (record.get('stop_on_completed') and status.get('status')=='completed'
            and status.get('completed_cycles')==record['target_cycles']):
        pending='completed_target'
    elif record.get('stop_on_failure') and status.get('status') in TERMINAL_FAILURES:
        pending='worker_'+status['status']
    elif not is_alive and total-record.get('inactive_since_active_s',total)>=record['idle_timeout_seconds']:
        pending='worker_inactive'
    if not pending:
        if execute:
            atomic_json(record_path,record)
        return dict(action='monitoring',estimated_host_compute_usd=cost,worker_alive=is_alive)
    record.setdefault('stop_requested_active_s',total)
    record.setdefault('stop_requested_epoch',now)
    record['pending_stop_reason']=pending
    request=dict(reason=pending,requested_epoch=record['stop_requested_epoch'],estimated_host_compute_usd=cost,
        budget_usd=budget,hourly_rate_usd=rate,study_path=str(study))
    grace_elapsed=total-record['stop_requested_active_s']
    ready=(not is_alive or grace_elapsed>=record['grace_seconds'])
    if not execute:
        return dict(action='would_poweroff' if ready else 'would_request_pause',reason=pending,
            estimated_host_compute_usd=cost,requires_verified_checkpoint=True)
    control=study/'control'
    atomic_json(control/('budget_stop.json' if pending=='budget_limit' else 'host_stop.json'),request)
    atomic_json(control/'pause.request',request)
    atomic_json(record_path,record)
    if not ready:
        return dict(action='pause_requested',reason=pending,grace_remaining_s=record['grace_seconds']-grace_elapsed)
    accepted=(evidence or checkpoint_evidence)(study,status)
    critical=None
    if accepted is None and not (pending=='budget_limit' and grace_elapsed>=record['grace_seconds']):
        record['last_guard_error']='No readable atomic checkpoint; preserving host for inspection'
        atomic_json(record_path,record)
        return dict(action='checkpoint_unverified',reason=pending)
    if accepted is None:
        critical=('Budget grace expired without a verifiable recovery checkpoint. All existing files are retained on EBS; '
                  'resumability is unverified and needs inspection. Cost cap takes priority over indefinite host billing.')
        record['last_guard_error']=critical
    shutdown_reason='budget_limit_checkpoint_unverified' if critical else pending
    intent=dict(reason=shutdown_reason,requested_epoch=now,study_path=str(study),checkpoint=accepted,
        checkpoint_verified=accepted is not None,critical_error=critical,existing_files_preserved=True,
        worker_status=status,estimated_host_compute_usd=cost,grace_elapsed_s=grace_elapsed,
        ec2_shutdown_behavior='stop_verified',scope='Dedicated calculation instance OS shutdown, not termination')
    atomic_json(study/'host_shutdown_intent.json',intent)
    record.update(armed=False,disarmed_epoch=now,disarm_reason=shutdown_reason)
    atomic_json(record_path,record)  # Disarm BEFORE shutdown to avoid a reboot loop.
    try:
        (poweroff or (lambda:subprocess.run(['systemctl','poweroff'],check=True)))()
    except Exception as exc:
        record.update(armed=True,shutdown_retry_boot_id=boot,last_guard_error='Poweroff command failed: '+str(exc))
        atomic_json(record_path,record)
        raise
    return dict(action='poweroff_requested',reason=shutdown_reason,checkpoint=accepted,critical_error=critical)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--execute',action='store_true',help='Allow marker writes and verified OS poweroff; omitted means read-only')
    parser.add_argument('--arm',action='store_true')
    parser.add_argument('--verified-stop',action='store_true',help='Operator has verified EC2 instance-initiated shutdown behaviour is Stop')
    parser.add_argument('--budget',type=float,default=20)
    parser.add_argument('--hourly-rate',type=float,default=.30)
    args=parser.parse_args()
    result=(arm(args.study,budget=args.budget,rate=args.hourly_rate,verified_stop=args.verified_stop,execute=args.execute)
        if args.arm else tick(args.study,execute=args.execute))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
