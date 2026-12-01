"""Create a simple server workspace while preserving the existing execution paths.

Run once on the freshly installed Ubuntu calculation host. No simulation settings
or result contents are changed. The former capstone path remains an alias.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import urllib.request


def digest_tree(root):
    records = {}
    for project, section in (("ev_battery_simulator", "evsim"),
                             ("ev_battery_simulator", "configs"),
                             ("ev_battery_simulator", "calibration"),
                             ("ev_battery_electrochemical", "echem"),
                             ("ev_battery_electrochemical", "configs"),
                             ("ev_battery_electrochemical", "calibration")):
        for path in (root / project / section).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                records[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return records


def main():
    home = Path.home()
    assert home == Path('/home/ubuntu'), 'This one-time setup targets the installed Ubuntu host.'
    old = home / 'capstone'
    root = home / 'battery-simulator'
    assert old.is_dir() and not old.is_symlink() and not root.exists()
    service_pid = subprocess.check_output(['systemctl','show','battery-simulator.service','--property=MainPID','--value'],text=True).strip()
    assert service_pid not in ('', '0')
    processes = subprocess.check_output(['ps','-u','ubuntu','-o','args='],text=True).splitlines()
    workers = ('simulate.py', 'run_cycles.py', 'run_fleet.py', 'run_lifetime.py')
    assert not any('python' in line and any(name in line for name in workers) for line in processes), 'A simulation is running; keep its paths unchanged until it finishes.'
    before = digest_tree(old)
    root.mkdir()
    internal = root / '.internal'
    try:
        old.rename(internal)
        old.symlink_to(internal, target_is_directory=True)
    except BaseException:
        if internal.is_dir() and not old.exists():
            internal.rename(old)
        raise
    sim = internal / 'ev_battery_simulator'
    battery = internal / 'ev_battery_electrochemical'
    (root / 'ui').symlink_to(sim / 'ui', target_is_directory=True)
    (root / 'config').symlink_to(sim / 'configs', target_is_directory=True)
    (root / 'docs').symlink_to(sim / 'docs', target_is_directory=True)
    (root / 'code').mkdir()
    (root / 'code/vehicle').symlink_to(sim, target_is_directory=True)
    (root / 'code/battery').symlink_to(battery, target_is_directory=True)
    (root / 'results').mkdir()
    settings = {
        'python.defaultInterpreterPath': str(internal / '.venv313/bin/python'),
        'terminal.integrated.cwd': str(root),
        'files.exclude': {'.internal':True, '**/__pycache__':True, '**/*.pyc':True,
            '.vscode':True, 'AGENTS.md':True,
            **{'code/vehicle/'+s:True for s in ('ui','configs','docs','runs','outputs','.venv','.tmp','.test_tmp','sample_output','backups')},
            **{'code/battery/'+s:True for s in ('outputs',)}},
        'search.exclude': {'.internal/**':True, 'results/**':True},
        'files.watcherExclude': {'.internal/**':True, 'results/**/details/**':True},
    }
    (root / '.vscode').mkdir()
    (root / '.vscode/settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2)+'\n')
    (root / 'README.txt').write_text('''배터리 시뮬레이터 작업 폴더

ui       화면 HTML, CSS, JavaScript
config   주행·충전·사이클 실행 조건 JSON
code/vehicle  차량 부하, 실행 제어, CSV 출력 코드
code/battery  DFN 배터리와 노화 계산 코드
results  최종 저장된 실행별 raw_input.csv와 metadata.json 바로가기
docs     모델·출력 양식·사용법 설명

실행: 서버 터미널에서 batterysimulator
웹 화면: VS Code PORTS에서 8766 전달 후 브라우저에서 열기
결과: results/실행ID/raw_input.csv (최종 저장 후 약 5초 이내 자동 연결)
플릿: results/실행ID/vehicles/차량ID/raw_input.csv
details는 원본 상세 결과를 여는 고급 진단용 바로가기입니다.
results가 비어 있으면 아직 최종 저장된 사용자 실행이 없는 상태입니다.

ui/config/code는 실행에 사용하는 원본 파일로 연결됩니다. 수정하고 저장하면
서버 원본에 반영됩니다. .internal에는 전체 원본, 이력, 설치 환경을 보존했고
이전 /home/ubuntu/capstone 경로도 그대로 접근할 수 있습니다.
폴더 정리는 계산식이나 파라미터를 바꾸지 않습니다. 결과를 별도로 복사하지 않습니다.
CSV 사이클 번호 존재만으로 완료 사이클이라고 판단하지 말고 metadata.json을 확인하세요.

Codex 서버 로그인: codex login --device-auth
그다음 데스크톱 앱 설정 → 연결 → SSH → battery-dfn에서
프로젝트 /home/ubuntu/battery-simulator를 선택합니다.
이전 대화 기록이 서버 프로젝트에 자동 이전되는 것은 아닙니다.

서버 재부팅 시 화면과 결과 연결 서비스는 다시 시작합니다.
진행 중 DFN 계산의 서버 재부팅 복구를 보증하지는 않습니다.
''',encoding='utf-8')
    (root / 'AGENTS.md').write_text('''# Battery simulation workspace

This is the user's AWS calculation host, not their Windows source copy.
The visible ui, config, docs, code/vehicle and code/battery paths are editable
aliases into .internal, entirely within this workspace. Edit the existing files;
do not replace those aliases with copied or reimplemented models.

Runtime: .internal/.venv313/bin/python (Python 3.13.2). The earlier .venv is
Python 3.14 and fails the existing bytecode-bound parameter fingerprint. Do not
disable fingerprint checks or rewrite calibration hashes to bypass a mismatch.
The two original projects remain siblings under .internal; relative imports,
calibration sources and history ownership depend on that arrangement.

The main UI is the system service battery-simulator.service, listening on
127.0.0.1:8766. Existing /home/ubuntu/capstone paths resolve to .internal.
Inspect running workers before restarting the service: stopping it kills its
simulation children. Do not change user profiles, battery histories, calibration
or physical parameters as part of a directory or UI task.

Final public CSV: vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c.
Pack scope; seconds; discharge positive, charge/regeneration negative; fixed
module_01_temperature_c. Retain metadata.json. No fabricated labels or features.
The results directory is a read/edit-through alias index into finalized runs,
not a separate dataset or proof that a requested cycle count completed.

Original 2RC 100-cycle experiments are on the user's Windows machine and were
not migrated. Never claim that these are DFN experiments or already completed.
The cloud installation check was 216 DFN cells for one simulated second only.
Model limitations and handoff contracts are documented under docs.
''',encoding='utf-8')
    after = digest_tree(internal)
    assert before == after, 'Unexpected source/config/calibration content change'
    after_pid = subprocess.check_output(['systemctl','show','battery-simulator.service','--property=MainPID','--value'],text=True).strip()
    assert after_pid == service_pid
    with urllib.request.urlopen('http://127.0.0.1:8766/api/health',timeout=5) as response:
        health = json.load(response)
    assert health['battery_backend'] == 'DFN/P2D'
    receipt = dict(workspace=str(root), compatibility_alias=str(old),
                   preserved_files=len(before), sources_unchanged=before==after,
                   service_pid_before=service_pid, service_pid_after=after_pid, health=health)
    (internal / 'workspace-setup-receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
