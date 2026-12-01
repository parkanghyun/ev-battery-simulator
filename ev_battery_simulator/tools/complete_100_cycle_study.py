"""Finish the already-started isolated study, then assess its recorded outputs.

This coordinator never changes the plant/protocol or restarts partial cycles.
It waits for the first accepted cycle's archive before requesting total100.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / 'outputs'):
        parser.error('Output must be inside this project outputs directory')
    lock = output / 'coordinator.lock'
    with lock.open('x', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat()}, handle)
    state_file = output / 'coordinator_status.json'

    def state(status, **details):
        payload = dict(status=status, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat(), **details)
        temporary = state_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        temporary.replace(state_file)
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    state('waiting_for_first_cycle')
    try:
        while True:
            manifest = json.loads((output / 'progress.json').read_text(encoding='utf-8'))
            status = manifest.get('status')
            completed = manifest.get('completed_cycles', 0)
            if status in ('failed', 'interrupted', 'stopped_at_limit'):
                state('stopped', reason=manifest.get('reason'), completed_cycles=completed)
                return 3
            if status == 'completed':
                break
            time.sleep(30)
        if completed < 100:
            if completed != 1:
                raise RuntimeError('Expected precisely one accepted pilot cycle; no automatic replay')
            state('running_to_total_100', completed_cycles=completed)
            with (output / 'cycles_002_to_100.log').open('a', encoding='utf-8') as log:
                process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'tools/validate_100_cycles.py'),
                    '--output', str(output), '--target-cycles', '100'], cwd=ROOT,
                    stdout=log, stderr=subprocess.STDOUT)
                state('running_to_total_100', worker_pid=process.pid, completed_cycles=completed)
                code = process.wait()
            if code:
                state('stopped', worker_return_code=code)
                return code
        manifest = json.loads((output / 'progress.json').read_text(encoding='utf-8'))
        if manifest.get('status') != 'completed' or manifest.get('completed_cycles') != 100:
            raise RuntimeError('Worker exited without100 accepted cycles; refusing completion claim')
        assessor = ROOT / 'tools/assess_100_cycles.py'
        if not assessor.is_file():
            state('computed_waiting_for_assessor', completed_cycles=100)
            return 4
        state('assessing', completed_cycles=100)
        with (output / 'assessment.log').open('a', encoding='utf-8') as log:
            code = subprocess.call([sys.executable, str(assessor), '--output', str(output)],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        state('finished' if code == 0 else 'assessment_failed', completed_cycles=100,
              assessment_return_code=code, report=str(output / 'report.html'))
        return code
    except BaseException as exc:
        state('coordinator_failed', error=str(exc))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
