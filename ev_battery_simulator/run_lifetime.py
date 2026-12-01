"""Repeat a real battery schedule with persistent state and streamed CSVs.

Every schedule is physically computed; this command does not extrapolate or
multiply one trajectory. The HTML and private detail are for the latest session;
the main public time-series CSVs contain all sessions computed in this invocation.
"""
import argparse
from copy import deepcopy
import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import sys
import uuid
import webbrowser

from evsim.config import ConfigError, ROOT, read_config, validate_config
from evsim.backend import history_db_path


_LOCAL_EVENT_FILES = {
    "thermal_energy.csv", "power_control.csv", "regen_limits.csv", "drive_events.csv",
}
_PROGRESS = re.compile(r"PROGRESS\s+(\d+(?:\.\d+)?)%")


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _merge_csv(source, target, record, *, timestamp_offset=0.0):
    """Append a source CSV without materializing it or duplicating a boundary.

    The old cutoff is frozen for the whole source, so all 216 cells at a new
    timestamp are retained. Only timestamps already emitted by a prior session
    are dropped, never other entities at the same new timestamp.
    """
    count = 0
    with source.open(encoding="utf-8-sig", newline="") as source_handle:
        reader = csv.DictReader(source_handle)
        fields = reader.fieldnames
        if not fields or "timestamp_s" not in fields:
            return False
        if record and fields != record["fields"]:
            raise ValueError(f"CSV columns changed between sessions: {source.name}")
        cutoff = record.get("last_timestamp") if record else None
        latest = cutoff
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        with target.open("a" if existed else "w", encoding="utf-8" if existed else "utf-8-sig",
                         newline="") as target_handle:
            writer = csv.DictWriter(target_handle, fieldnames=fields)
            if not existed:
                writer.writeheader()
            for row in reader:
                timestamp = float(row["timestamp_s"]) + timestamp_offset
                if cutoff is not None and timestamp <= cutoff + 1e-9:
                    continue
                row["timestamp_s"] = format(timestamp, ".12g")
                writer.writerow(row)
                count += 1
                latest = timestamp if latest is None else max(latest, timestamp)
        record.update(fields=fields, rows=record.get("rows", 0) + count,
                      last_timestamp=latest)
    return True


def _day_summary(result, day):
    rows = result["observations"]
    first, last = rows[0], rows[-1]
    lifetime = result.get("lifetime", {})
    summary = dict(
        schedule_index=day, status=result["status"],
        start_timestamp_s=first["timestamp_s"], end_timestamp_s=last["timestamp_s"],
        duration_s=result["duration_s"],
        lifetime_elapsed_days=last["timestamp_s"] / 86400,
        initial_soc_bms_pct=first["soc_bms_pct"], final_soc_bms_pct=last["soc_bms_pct"],
        soh_bms_pct=last["soh_bms_pct"],
        soh_estimation_status=(result.get("soh_estimation") or {}).get(
            "soh_estimation_status", last.get("soh_estimation_status", "unavailable")),
        total_efc=lifetime.get("total_efc"),
    )
    for name in ("odometer_km", "cumulative_charge_ah", "cumulative_discharge_ah",
                 "cumulative_charge_kwh", "cumulative_discharge_kwh"):
        summary[name] = last[name]
    return summary


def _add_report_notice(path, *, repetitions, requested, simulated_days, status):
    notice = (
        '<aside style="margin:20px;padding:16px;border:1px solid #7699a5;'
        'background:#edf7fa;color:#153d4b;border-radius:10px">'
        '<strong>장기 이력 결과</strong><br>'
        f'계산한 일정 {repetitions}/{requested}회 · 이번 실행의 실제 경과 '
        f'{simulated_days:.6g}일 · 상태 {escape(status)}<br>'
        '공개 시계열 CSV는 이번 실행의 모든 계산 구간을 포함합니다. '
        '아래 그래프·주행 부담 지표와 private 상세 파일은 마지막 세션 기준이며, '
        '각 세션의 원본 결과는 sessions 폴더에 있습니다. '
        '동일 시각의 세션 경계 표본은 통합 CSV에서 한 번만 기록합니다.'
        '</aside>'
    )
    page = path.read_text(encoding="utf-8")
    page, replacements = re.subn(r"(<body\b[^>]*>)",
                                 lambda match: match.group(1) + notice, page,
                                 count=1, flags=re.IGNORECASE)
    if not replacements:
        page = notice + page
    path.write_text(page, encoding="utf-8")


def run_lifetime(config, output, progress=print, history_db=None, *, _public_output=True):
    """Run schedule repetitions and export all observed history to one result.

    A schedule may be shorter than 24h. Its actual elapsed time is preserved and
    reported explicitly; repeat_days is a repetition count, not invented time.
    """
    c = validate_config(config)
    history_db = history_db_path(c, history_db)
    life = c.get("lifetime", {})
    if not life.get("enabled"):
        raise ConfigError("Long-term execution requires lifetime.enabled=true")
    repetitions = life["repeat_days"]
    output = Path(output).resolve()
    if output.exists():
        raise ConfigError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / (".lifetime_work_" + uuid.uuid4().hex)
    stage.mkdir(exist_ok=False)
    session_folder = stage / "sessions"
    session_folder.mkdir()
    merged_folder = stage / "merged"
    merged_folder.mkdir()
    from evsim.simulator import run_simulation
    from evsim.export import export_run

    merged, summaries = {}, []
    first_bms_soc = None
    total_duration = 0.0
    schedule_duration = sum(phase["duration_s"] for phase in c["phases"])
    completed_days = 0
    completed_repetitions = 0
    last_result = None
    try:
        for index in range(repetitions):
            progress(f"SCHEDULE {index+1}/{repetitions} | 실제 {c['battery']['model']} 계산")
            def report(message, index=index):
                text = str(message)
                found = _PROGRESS.search(text)
                if found:
                    percent = (index + min(100, max(0, float(found.group(1)))) / 100) * 100 / repetitions
                    text = _PROGRESS.sub(f"PROGRESS {int(percent)}%", text, count=1)
                progress(text)
            day_config = deepcopy(c)
            result = run_simulation(day_config, progress=report, history_db=history_db)
            last_result = result
            if first_bms_soc is None:
                first_bms_soc = result["observations"][0]["soc_bms_pct"]
            daily_output = session_folder / f"day_{index+1:04d}"
            export_run(result, daily_output)
            offset = result.get("lifetime", {}).get("start_timestamp_s", 0.0)
            for source in sorted((daily_output / "team_data").glob("*.csv")):
                with source.open(encoding="utf-8-sig", newline="") as handle:
                    fields = next(csv.reader(handle), [])
                if "timestamp_s" not in fields:
                    continue
                record = merged.setdefault(source.name, {})
                # All current simulator files share the saved battery's absolute clock.
                _merge_csv(source, merged_folder / source.name, record)
            summaries.append(_day_summary(result, index+1))
            _write_json(stage / "progress.json", {
                "requested_schedule_repetitions": repetitions,
                "computed_schedule_repetitions": len(summaries), "summaries": summaries,
                "recovery_note": "Private DB checkpoints are committed by run_simulation; daily exports are retained here."
            })
            total_duration += result["duration_s"]
            if result["status"] == "completed":
                completed_repetitions += 1
                if abs(result["duration_s"] - 86400) < 1e-6:
                    completed_days += 1
            else:
                break

        # export_run requires a new directory. Its charts and internal arrays are
        # the final detailed session; large all-session CSVs are streamed above.
        export_run(last_result, output)
        for name in merged:
            source = (merged_folder / name).resolve()
            if not source.is_relative_to(stage.resolve()) or not source.is_file():
                raise RuntimeError("Unexpected staging file path")
            source.replace(output / "team_data" / name)

        target_sessions = output / "sessions"
        if (not session_folder.resolve().is_relative_to(stage.resolve())
                or target_sessions.resolve().parent != output or target_sessions.exists()):
            raise RuntimeError("Unexpected session move target")
        session_folder.rename(target_sessions)
        (stage / "progress.json").replace(output / "lifetime_progress.json")
        # Only empty, verified directories are removed, never recursive deletion.
        merged_folder.rmdir()
        stage.rmdir()

        summary_path = output / "team_data" / "lifetime_summary.csv"
        with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)

        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        manifest.update(
            duration_s=total_duration,
            requested_duration_s=schedule_duration * repetitions,
            status=last_result["status"], stop_reason=last_result["stop_reason"],
            observation_rows=merged.get("obd_timeseries.csv", {}).get("rows", 0),
            columns=len(merged.get("obd_timeseries.csv", {}).get("fields", [])),
        )
        if "cell_vit.csv" in merged:
            manifest["cell_vit_rows"] = merged["cell_vit.csv"]["rows"]
        if "regen_limits.csv" in merged:
            manifest["regen_limit_records"] = merged["regen_limits.csv"]["rows"]
        manifest["battery_soc"]["initial_bms_pct"] = first_bms_soc
        manifest["lifetime"] = dict(
            manifest.get("lifetime", last_result.get("lifetime", {})),
            repeat_days=repetitions, completed_days=completed_days,
            completed_schedule_repetitions=completed_repetitions,
            computed_schedule_repetitions=len(summaries),
            schedule_duration_s=schedule_duration,
            simulated_elapsed_days=total_duration / 86400,
            execution_method=("each_schedule_fully_computed_DFN_with_measured_scenario_aging"
                              if c["battery"]["model"]=="DFN" else "each_schedule_fully_computed_2RC_no_extrapolation"),
        )
        manifest["lifetime_summary"] = summaries
        manifest["time_series_scope"] = "all computed sessions in this invocation; cumulative battery timestamps and counters"
        manifest["event_timestamp_origin"]="saved_battery_start"
        manifest["detailed_report_scope"] = {
            "schedule_index": len(summaries),
            "start_timestamp_s": summaries[-1]["start_timestamp_s"],
            "end_timestamp_s": summaries[-1]["end_timestamp_s"],
            "note": "HTML plots, private physical detail, driving_schedule and battery_impact describe the latest session. Earlier full exports are in sessions/."
        }
        manifest["aggregated_csv_rows"] = {name: record["rows"] for name, record in merged.items()}
        if "power_control" in manifest:
            manifest["power_control"]["scope"] = "latest_detailed_session"
        from evsim.analysis import write_observation_analysis
        manifest["analysis"] = write_observation_analysis(output/"team_data")
        _write_json(manifest_path, manifest)
        _write_json(output / "team_data" / "metadata.json", manifest)
        _add_report_notice(output / "report.html", repetitions=len(summaries),
                           requested=repetitions, simulated_days=total_duration / 86400,
                           status=last_result["status"])
        if _public_output:
            from evsim.public_output import finalize_public_output
            manifest = finalize_public_output(output)
        progress(f"PROGRESS {int(100*len(summaries)/repetitions)}% | CSV 저장 완료 | SOC={last_result['observations'][-1]['soc_bms_pct']:.6f}%")
        return manifest
    except BaseException:
        recovery = stage if stage.exists() else output
        progress(f"RECOVERY {recovery} | 계산된 세션 파일과 배터리 DB 체크포인트를 보존했습니다.")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="Persistent EV daily schedule -> lifetime OBD CSV")
    parser.add_argument("--config", default=str(ROOT / "configs/m50t_lifetime.json"))
    parser.add_argument("--output", help="New result directory; never overwritten")
    parser.add_argument("--open", action="store_true", help="Open offline latest-session report")
    args = parser.parse_args(argv)
    try:
        config = read_config(args.config)
        output = Path(args.output).resolve() if args.output else (
            ROOT / "outputs" / ("lifetime_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
        manifest = run_lifetime(config, output, progress=lambda message: print(message, flush=True))
        print(f"RESULT {output}", flush=True)
        print(f"STATUS {manifest['status']}", flush=True)
        if args.open:
            webbrowser.open((output / "report.html").as_uri())
        return 0
    except (ConfigError, ValueError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

