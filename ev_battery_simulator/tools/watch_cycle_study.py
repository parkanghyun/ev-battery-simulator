"""Read-only live status for the isolated100-cycle experiment.

This viewer never launches/stops simulations, writes their databases, or changes
vehicle settings. Physical completion and finalized CSV archives are distinct.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
DEFAULT_OUTPUT = ROOT / "outputs/validation_100_cycles_20261102_resumed"
STAGES = {
    "discharge": "주행 방전 중",
    "rest_after_discharge": "방전 후 휴지 중",
    "charge": "충전 중",
    "rest_after_charge": "충전 후 휴지 중",
    "conditioning": "시작 조건 맞추는 중 · 완료 횟수에서 제외",
}
MODES = {"drive": "주행 방전 중", "charge": "충전 중", "rest": "휴지 중"}
LOG_PHASES = {"general_drive": "주행 방전 중", "cycle_charge": "충전 중",
              "rest_after_discharge": "방전 후 휴지 중", "rest_after_charge": "충전 후 휴지 중",
              "conditioning_charge": "시작 SOC 맞추는 중", "recovery_relaxation": "준비 휴지 중"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def latest_log_step(output):
    log = output.parent / (output.name + "_console.log")
    if not log.is_file():
        return None, None
    with log.open("rb") as handle:
        handle.seek(max(0, log.stat().st_size - 65536))
        lines = handle.read().decode("utf-8-sig", errors="replace").splitlines()
    current, label = None, None
    for line in lines:
        begin = re.search(r"BEGIN STUDY (\d+)/(\d+) PHYSICAL_ID", line)
        if begin:
            current, label = int(begin.group(1)), "모델 준비 중"
        step = re.search(r"STUDY (\d+) \| PROGRESS [\d.]+% \| ([^|]+) \|", line)
        if step and int(step.group(1)) == current:
            phase = step.group(2).strip()
            label = LOG_PHASES.get(phase, phase)
    return current, label


def status_snapshot(output=DEFAULT_OUTPUT):
    output = Path(output).resolve()
    manifest = read_json(output / "progress.json")
    recovery = manifest.get("recovery") or read_json(output / "recovery.json")
    battery_id = manifest["battery_id"]
    database = output / "private/validation_history.sqlite3"
    # URI mode=ro makes this connection unable to modify even its own history.
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)) as connection:
        row = connection.execute(
            "SELECT snapshot_json, updated_at FROM batteries WHERE battery_id=?", (battery_id,)
        ).fetchone()
        if row is None:
            raise ValueError("검증 차량의 저장 상태를 찾을 수 없습니다.")
        saved, updated = json.loads(row[0]), row[1]
        session = connection.execute(
            "SELECT summary_json FROM sessions WHERE battery_id=? "
            "ORDER BY updated_at DESC, rowid DESC LIMIT 1", (battery_id,)
        ).fetchone()
        summary = json.loads(session[0]) if session else {}
    physical_id = int(saved.get("last_cycle_id", 0))
    first_id = int(recovery["first_full_cycle_id"])
    ordinal = max(0, physical_id - first_id + 1)
    physical_completed = int(saved.get("completed_cycles", 0)) - int(recovery.get("source_completed_cycles", 0))
    archived = int(manifest.get("completed_cycles", 0))
    stage = summary.get("cycle_stage") or ""
    mode = saved.get("pack", {}).get("mode")
    updated_dt = datetime.fromisoformat(updated)
    age = max(0.0, (datetime.now(timezone.utc) - updated_dt).total_seconds())
    report = output / "assessment.json"
    assessment_complete = False
    if report.exists():
        assessment_complete = read_json(report).get("hundred_cycle_claim_verified") is True
    log_ordinal, log_label = latest_log_step(output)
    active_ordinal = max(ordinal, log_ordinal if log_ordinal is not None else ordinal)
    active_label = (log_label if active_ordinal > ordinal else
                    STAGES.get(stage, MODES.get(mode, "상태 확인 중")))
    return dict(
        status=manifest.get("status"), reason=manifest.get("reason", ""),
        target_cycles=int(manifest["target_cycles"]),
        physical_completed_cycles=physical_completed, archived_completed_cycles=archived,
        current_study_cycle=ordinal, physical_cycle_id=physical_id,
        active_study_cycle=active_ordinal, active_stage_label=active_label,
        stage=stage, stage_label=STAGES.get(stage, MODES.get(mode, "상태 확인 중")),
        bms_soc_pct=float(saved["observer"]["soc_bms"]),
        last_checkpoint_utc=updated, last_checkpoint_kst=updated_dt.astimezone(KST).strftime("%m/%d %H:%M:%S"),
        seconds_since_checkpoint=round(age, 1),
        cumulative_simulation_days=float(saved["elapsed_s"]) / 86400,
        same_origin_pack_id=manifest.get("origin_pack_id"),
        csv_archive_pending=physical_completed > archived,
        report_verified_100_cycles=assessment_complete,
        output_directory=str(output),
    )


def render(s):
    print("뽀삐 · 100사이클 실행 확인")
    print("=" * 60)
    print(f"화면 확인 시각  {datetime.now(KST).strftime('%m/%d %H:%M:%S')} · 5초마다 새로 읽음")
    print()
    print(f"계산 완료       {s['physical_completed_cycles']} / {s['target_cycles']}회")
    print(f"CSV 저장 완료   {s['archived_completed_cycles']} / {s['target_cycles']}회")
    print()
    if s["status"] == "completed":
        print(f"현재 상태       설정한 {s['target_cycles']}회 계산 완료")
        print("분석 보고서     " + ("생성 및 관측 검증 완료" if s["report_verified_100_cycles"] else "생성 중이거나 결과 확인 필요"))
    elif s["status"] == "paused":
        print("현재 상태       저장 완료 · 일시정지")
        print("이어 실행       09_RESUME_100_CYCLES.cmd")
    elif s["status"] in ("failed", "interrupted", "stopped_at_limit"):
        print("현재 상태       실행 중단 · 원인 확인 필요")
        print(f"원인            {s['reason']}")
        print("복구 확인       09_RESUME_100_CYCLES.cmd · 기록을 초기화하지 않습니다.")
    else:
        current = f"{s['active_study_cycle']}번째 사이클" if s["active_study_cycle"] else "준비 구간"
        if s["csv_archive_pending"]:
            print(f"현재 상태       {current} 계산 완료 · CSV 압축·저장 중")
        else:
            print(f"현재 상태       {current} · {s['active_stage_label']}")
    print(f"최근 저장 SOC   {s['bms_soc_pct']:.2f}% · BMS 추정")
    print(f"마지막 저장     {s['last_checkpoint_kst']} · {s['seconds_since_checkpoint']:.0f}초 전")
    print(f"가상 경과시간   누적 {s['cumulative_simulation_days']:.3f}일 · 실제 대기시간과 다름")
    if s["seconds_since_checkpoint"] > 180 and s["status"] == "running":
        print("\n저장이 오래 갱신되지 않았습니다. 압축·절전·실행 상태를 확인하세요.")
        print("이 표시만으로 계산 프로세스가 종료됐다고 판정하지는 않습니다.")
    print()
    print("주행 → 방전 후 휴지 → 충전 → 충전 후 휴지를 마쳐야 1회입니다.")
    print("0 / 100이어도 첫 사이클을 계산 중일 수 있습니다.")
    print("이 창은 상태만 읽습니다. 닫아도 계산을 중단하지 않습니다.")
    print("재부팅·계산 중단 후에는09번으로 이어 실행하세요. 확인 창 종료: Ctrl+C")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--once", action="store_true", help="Print once without clearing the screen")
    parser.add_argument("--json", action="store_true", help="Print one machine-readable status")
    args = parser.parse_args()
    try:
        while True:
            try:
                snapshot = status_snapshot(args.output)
                if args.json:
                    print(json.dumps(snapshot, ensure_ascii=False, indent=2))
                else:
                    if not args.once:
                        os.system("cls" if os.name == "nt" else "clear")
                    render(snapshot)
            except (OSError, ValueError, sqlite3.Error, KeyError) as exc:
                print(f"상태를 읽을 수 없습니다: {exc}")
                if args.once or args.json:
                    return 1
                print("5초 후 다시 읽습니다. 계산 프로세스를 새로 실행하지 않습니다.")
            if args.once or args.json:
                return 0
            time.sleep(5)
    except KeyboardInterrupt:
        print("\n확인 창을 닫습니다. 계산은 계속됩니다.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
