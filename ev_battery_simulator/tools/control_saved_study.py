"""Request a cooperative pause of the saved100-cycle study; never kill a process."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/validation_100_cycles_20261102_resumed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pause",))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs") or not (output / "experiment_config.json").is_file():
        parser.error("이 프로젝트의 기존 실험 폴더를 선택하세요.")
    control = output / "control"
    control.mkdir(exist_ok=True)
    target = control / "pause.request"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"action": "pause", "requested_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Save physical/BMS/runtime state and raw observation chunks before returning."},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print("일시정지를 요청했습니다. 계산기가 다음 저장 지점에서 상태와 데이터를 보존하고 멈춥니다.")
    print("08_100_CYCLE_STATUS.cmd에서 일시정지를 확인하세요.")
    print("다시 계속할 때는09_RESUME_100_CYCLES.cmd를 실행하세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
