"""Measure one unchanged cycle on separate hosts with an isolated battery DB."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def fingerprint():
    files = []
    engine = ROOT.parent / 'ev_battery_electrochemical'
    for project, folder in ((ROOT, 'evsim'), (engine, 'echem'),
                            (ROOT, 'calibration'), (engine, 'calibration'), (ROOT, 'profiles')):
        allowed = {'.json'} if folder == 'calibration' else {'.csv','.json'} if folder == 'profiles' else {'.py'}
        files += [p for p in (project / folder).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix in allowed]
    files += list(ROOT.glob('*.py')) + list(engine.glob('*.py'))
    files += [engine / 'datasets/e78_aging_model.json',
              engine / 'datasets/id3_reference/VW_78Ah_1964_pOCV_C40_20deg.csv',
              engine / 'datasets/id3_reference/VW_78Ah_1964_pOCV_C40_20deg.csv.source.json']
    return {p.relative_to(ROOT.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    versions = {name:importlib.metadata.version(name) for name in
                ('pybamm','pybammsolvers','casadi','numpy','scipy','pandas','pyarrow')}
    cpu = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    info = dict(label=args.label, python=platform.python_version(), platform=platform.platform(),
                cpu=cpu, logical_cpus=os.cpu_count(), versions=versions,
                config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                source_sha256=fingerprint(), runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(args.work/'preflight.json',info)
    if args.preflight:
        print(json.dumps({k:v for k,v in info.items() if k!='source_sha256'},ensure_ascii=False),flush=True)
        return 0
    history = args.work/'private/benchmark.sqlite3'
    assert not history.exists(), 'Fresh isolated DB required; never resume another benchmark silently.'
    history.parent.mkdir(exist_ok=True)
    output = args.work/'result'
    assert not output.exists()
    process_started = time.perf_counter()
    status = dict(state='starting',label=args.label,pid=os.getpid(),started_at_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_wall_s=0., message='Loading unchanged DFN cycle runner')
    write_json(args.work/'status.json',status)
    # Timing includes cold imports, model initialization, accepted physical steps,
    # history commits, intermediate exports, merged CSVs and final public output.
    import evsim.simulator as simulator
    import evsim.export as exporter
    import evsim.public_output as public
    from evsim.config import read_config
    from run_cycles import run_cycles
    accumulated = dict(simulation_and_history_s=0.,export_run_s=0.,public_finalization_s=0.)
    calls = dict(simulation=0,export=0,public_finalization=0)
    def timed(module, name, metric, counter):
        original = getattr(module,name)
        def wrapper(*a, **kw):
            before = time.perf_counter()
            try:
                return original(*a,**kw)
            finally:
                accumulated[metric] += time.perf_counter()-before
                calls[counter] += 1
        setattr(module,name,wrapper)
    timed(simulator,'run_simulation','simulation_and_history_s','simulation')
    timed(exporter,'export_run','export_run_s','export')
    timed(public,'finalize_public_output','public_finalization_s','public_finalization')
    config = read_config(args.config)
    assert config['cycling']['cycle_count'] == 1
    assert config['battery']['model']=='DFN'
    assert config['battery']['series_groups']==108 and config['battery']['parallel_cells']==2
    log = (args.work/'worker.log').open('x',encoding='utf-8',buffering=1)
    last_log_time = 0.
    def progress(message):
        nonlocal last_log_time
        elapsed = time.perf_counter()-process_started
        status.update(state='running',elapsed_wall_s=elapsed,message=str(message))
        write_json(args.work/'status.json',status)
        log.write(f'{elapsed:.3f}s | {message}\n')
        if elapsed-last_log_time >= 30 or str(message).startswith(('CYCLE','RECOVERY')):
            print(f'{args.label} {elapsed:.2f}s | {message}',flush=True)
            last_log_time=elapsed
    cycle_started=time.perf_counter()
    try:
        manifest = run_cycles(config,output,progress=progress,history_db=history)
        cycle_wall=time.perf_counter()-cycle_started
        process_wall=time.perf_counter()-process_started
        with (output/'team_data/raw_input.csv').open(encoding='utf-8',newline='') as raw:
            rows=list(csv.DictReader(raw))
        assert manifest['status']=='completed'
        assert manifest['cycle_protocol']['completed_cycles']==1
        assert manifest['cycle_protocol']['current_request_completed'] is True
        assert manifest['independent_pybamm_models']==216
        result=dict(**info, state='completed', process_wall_s=process_wall, cycle_wall_s=cycle_wall,
                    import_and_setup_s=cycle_started-process_started, timing=accumulated, calls=calls,
                    other_cycle_overhead_s=cycle_wall-sum(accumulated.values()),
                    requested_cycles=1,completed_cycles=1,simulated_duration_s=manifest['duration_s'],
                    cycle_protocol=manifest['cycle_protocol'], raw_rows=len(rows),
                    first=rows[0],last=rows[-1],files_bytes=sum(p.stat().st_size for p in args.work.rglob('*') if p.is_file()),
                    output=str(output), history_db=str(history),
                    interpretation='One 1-km distance-defined discharge/recharge cycle; not 1 EFC. Single host comparison, not a repeated CPU-only microbenchmark.')
        write_json(args.work/'timing.json',result)
        status.update(state='completed',elapsed_wall_s=process_wall,completed_cycles=1)
        write_json(args.work/'status.json',status)
        print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','cycle_protocol')},ensure_ascii=False),flush=True)
        return 0
    except BaseException as exc:
        status.update(state='failed',elapsed_wall_s=time.perf_counter()-process_started,error=str(exc),traceback=traceback.format_exc())
        write_json(args.work/'status.json',status)
        traceback.print_exc()
        return 1
    finally:
        log.close()


if __name__=='__main__':
    raise SystemExit(main())
