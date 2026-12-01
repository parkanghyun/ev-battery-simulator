"""Run independently saved EV batteries sequentially through the existing UI flow."""
import argparse
import csv
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

from evsim.config import ConfigError, ROOT
from evsim.fleet import FLEET_FILES, VEHICLE_FILES, validate_fleet, write_json_atomic
from evsim.web_config import from_web
from run_cycles import run_cycles
from evsim.public_output import combine_fleet_raw, finalize_public_output, public_contract

SUMMARY_FIELDS = (
    "vehicle_id", "vehicle_name", "battery_id", "status", "stop_reason",
    "requested_cycles", "completed_cycles", "total_completed_cycles",
    "duration_s", "total_elapsed_s", "distance_km", "total_odometer_km",
    "charge_ah", "discharge_ah", "total_efc", "initial_soc_bms_pct",
    "final_soc_bms_pct", "soh_bms_pct", "soh_estimate_valid",
    "soh_estimation_status", "soh_last_update_s", "observation_rows", "columns",
)
_PROGRESS = re.compile(r"PROGRESS\s+(\d+(?:\.\d+)?)%")
_SOC = re.compile(r"SOC=([+-]?\d+(?:\.\d+)?)%")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _tag_csv(path, identity):
    """Stream IDs into public fleet exports without altering physical values."""
    descriptor = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig",
        newline="", prefix="."+path.name+".", suffix=".tmp", dir=path.parent, delete=False)
    temporary = Path(descriptor.name)
    try:
        with path.open(encoding="utf-8-sig", newline="") as source, descriptor as target:
            reader = csv.DictReader(source)
            if not reader.fieldnames:
                raise ValueError(f"Missing CSV header: {path.name}")
            fields = list(reader.fieldnames) + [k for k in identity if k not in reader.fieldnames]
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                for key, value in identity.items():
                    if key in row and row[key] not in ("", value):
                        raise ValueError(f"Unexpected {key} in {path.name}")
                writer.writerow(dict(row, **identity))
        temporary.replace(path)
        return fields
    finally:
        if not descriptor.closed:
            descriptor.close()
        if temporary.exists():
            temporary.unlink()


def _tag_vehicle(output, vehicle, manifest):
    identity = dict(vehicle_id=vehicle["vehicle_id"], battery_id=vehicle["request"]["battery_id"])
    team = output / "team_data"
    for path in team.glob("*.csv"):
        if path.name == "signal_dictionary.csv":
            continue
        fields = _tag_csv(path, identity)
        if path.name == "obd_timeseries.csv":
            manifest["columns"] = len(fields)
    dictionary = team / "signal_dictionary.csv"
    if dictionary.exists():
        with dictionary.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields, entries = reader.fieldnames, list(reader)
        existing = {entry.get("column") for entry in entries}
        for key, description in (("vehicle_id", "가상 차량 ID"),
                                 ("battery_id", "기존 누적 상태를 저장하는 배터리 ID")):
            if key not in existing:
                entries.append(dict(column=key, unit="id", description=description))
        with dictionary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(entries)
    metadata = dict(identity, vehicle_name=vehicle["name"],
        time_basis="timestamp_s is elapsed simulated time of this battery, not a fleet UTC clock",
        note="Vehicle IDs label scenarios; they do not imply independent real measured batteries.")
    write_json_atomic(team / "vehicle_identity.json", metadata)
    manifest["fleet_identity"] = metadata
    manifest.setdefault("provenance", {}).update(
        vehicle_id="User-assigned virtual vehicle identifier",
        battery_id="Existing persistent battery identifier; unchanged by fleet grouping")
    contract_path = team / "model_contract.json"
    if contract_path.exists():
        contract = read_json(contract_path)
        contract["fleet_identity"] = metadata
        contract["evaluation_group"] = "origin_pack_id; vehicle IDs do not override the original split group"
        write_json_atomic(contract_path, contract)
    from evsim.analysis import write_observation_analysis
    manifest["analysis"] = write_observation_analysis(team)
    write_json_atomic(output / "manifest.json", manifest)
    write_json_atomic(team / "metadata.json", manifest)
    return manifest


def _empty_summary(vehicle):
    row = dict.fromkeys(SUMMARY_FIELDS)
    row.update(vehicle_id=vehicle["vehicle_id"], vehicle_name=vehicle["name"],
        battery_id=vehicle["request"]["battery_id"], status="queued", stop_reason="",
        requested_cycles=vehicle["request"]["cycle_count"])
    return row


def _summary(vehicle, output, manifest):
    row = _empty_summary(vehicle)
    protocol = manifest.get("cycle_protocol", {})
    life = manifest.get("lifetime", {})
    history = life.get("history_summary", {})
    soh = manifest.get("soh_estimation", {})
    totals = dict(distance_km=0., charge_ah=0., discharge_ah=0.)
    path = output / "team_data" / "cycle_summary.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for entry in csv.DictReader(handle):
                for key in totals:
                    totals[key] += float(entry.get(key) or 0.)
    row.update(totals)
    row.update(status=manifest["status"], stop_reason=manifest.get("stop_reason", ""),
        completed_cycles=protocol.get("completed_cycles", 0),
        total_completed_cycles=protocol.get("total_completed_cycles"),
        duration_s=manifest.get("duration_s"),
        total_elapsed_s=float(life.get("total_age_days", 0.))*86400,
        total_odometer_km=history.get("odometer_km"), total_efc=protocol.get("total_efc"),
        initial_soc_bms_pct=manifest.get("battery_soc", {}).get("initial_bms_pct"),
        final_soc_bms_pct=manifest.get("battery_soc", {}).get("final_bms_pct"),
        soh_bms_pct=soh.get("soh_bms_pct"),
        soh_estimate_valid=soh.get("soh_estimate_valid", False),
        soh_estimation_status=soh.get("soh_estimation_status", "unavailable"),
        soh_last_update_s=soh.get("soh_last_update_s"),
        observation_rows=manifest.get("observation_rows"), columns=manifest.get("columns"))
    row["analysis"] = manifest.get("analysis")
    return row


def _write_summary(output, records):
    diagnostics = output / "private" / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    with (diagnostics / "fleet_summary.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows({key:record.get(key) for key in SUMMARY_FIELDS} for record in records)


def _report(output, manifest):
    labels = {"completed":"완료", "stopped_at_limit":"미완료", "interrupted":"중단", "failed":"오류"}
    parameter_set=manifest.get("parameter_set")
    m50t=parameter_set=="M50T_COMPOSITE_DFN_RESEARCH"
    model_label=("M50T 묶음 DFN 연구용 모델" if m50t else "E78 DFN" if parameter_set=="TUM_ID3_E78_DFN"
                 else "메타데이터에 명시된 배터리 모델")
    soh_note=("M50T의 BMS SOH 추정기는 구현하지 않았습니다. 초기 참고값은 측정·추정된 SOH가 아닙니다." if m50t else
              "SOH 추정 대기는 신품 확인이 아닙니다. 품질 상태와 마지막 갱신 시점을 함께 확인하세요.")
    rows = []
    for record in manifest["vehicles"]:
        def value(key, digits=2):
            number = record.get(key)
            return "—" if number is None else f"{float(number):.{digits}f}"
        download = record.get("files", {})
        href = download.get("raw_input.csv")
        link = f'<a href="{escape(href, quote=True)}">차량 CSV</a>' if href else "결과 없음"
        quality = "추정값" if record.get("soh_estimate_valid") else "추정 대기"
        rows.append("<tr>"+"".join(f"<td>{cell}</td>" for cell in [
            escape(record["vehicle_id"]), escape(record["vehicle_name"]),
            escape(record["battery_id"]), labels.get(record["status"], escape(record["status"])),
            f'{record.get("completed_cycles") or 0}/{record["requested_cycles"]}',
            value("final_soc_bms_pct")+"%", value("total_efc", 4),
            ("— · SOH 추정 미구현" if m50t else value("soh_bms_pct")+"% · "+quality), link])+"</tr>")
    title = escape(manifest["fleet_name"])
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{title} · 실행 결과</title>
<style>body{{margin:40px;background:#09111b;color:#dbe8f4;font:15px/1.7 Arial,'Malgun Gothic',sans-serif}}
h1{{color:#bcf871}}table{{border-collapse:collapse;width:100%;margin:25px 0}}
th,td{{text-align:left;padding:12px;border-bottom:1px solid #2a3d51}}
a{{color:#bafa74}}.note{{color:#93a9bd}}.table{{overflow:auto}}</style>
<h1>{title}</h1><p>선택 {manifest["requested_vehicles"]}대 · 완료 {manifest["completed_vehicles"]}대
· 미완료 {manifest["incomplete_vehicles"]}대 · 오류 {manifest["failed_vehicles"]}대</p>
<p><a href="team_data/raw_input.csv">차량 통합 원시 입력 CSV · 팩 기준 6열</a> ·
<a href="team_data/fleet_csv.zip">차량별 CSV 모음 ZIP</a></p>
<div class="table"><table><thead><tr><th>차량 ID</th><th>이름</th><th>배터리 ID</th>
<th>상태</th><th>이번 사이클</th><th>최종 SOC</th><th>누적 EFC</th><th>BMS SOH</th><th>데이터</th>
</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="note">배터리 계산은 {escape(model_label)}입니다. 독립 계산 셀 수는 차량별 메타데이터를 확인하세요. 각 차량을 순서대로 계산했고 같은 DFN 배터리 ID는 이전 상태를 이어갑니다.
차량별 시간은 해당 배터리의 누적 가상 시간이며 차량 간 동시 운행을 의미하지 않습니다.
{escape(soh_note)}
합성 데이터이며 실차 수명 정확도나 차량 간 관리 순위를 독립 검증한 결과는 아닙니다.</p></html>"""
    (output / "report.html").write_text(html, encoding="utf-8")


def _archive(output, records):
    target = output / "team_data" / "fleet_csv.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name in ("raw_input.csv", "fleet_manifest.json"):
            path = output / "team_data" / name
            if path.is_file():
                archive.write(path, "team_data/"+name)
        for record in records:
            prefix = output / "vehicles" / record["vehicle_id"]
            for relative in sorted(VEHICLE_FILES):
                if relative == "report.html":
                    continue
                path = prefix / relative
                if path.is_file():
                    archive.write(path, "vehicles/"+record["vehicle_id"]+"/"+relative)
    return target


def run_fleet(spec, output, progress=print, history_db=None):
    spec = validate_fleet(spec)
    selected = [item for item in spec["vehicles"] if item["enabled"]]
    if not selected:
        raise ConfigError("실행할 차량을 한 대 이상 선택하세요.")
    output = Path(output).resolve()
    if output.exists():
        raise ConfigError(f"Output already exists: {output}")
    (output / "team_data").mkdir(parents=True, exist_ok=False)
    (output / "vehicles").mkdir()
    started = now()
    records = []
    parameter_sets=set()
    state = dict(kind="fleet_progress", state="running", fleet_name=spec["fleet_name"],
        started_at=started, updated_at=started, requested_vehicles=len(selected),
        current_vehicle_id=None, progress_pct=0, vehicles=[],
        message="차량별 배터리 상태를 준비합니다.")

    def save_progress():
        state["updated_at"] = now()
        write_json_atomic(output / "fleet_progress.json", state)

    save_progress()
    for index, vehicle in enumerate(selected):
        row = _empty_summary(vehicle)
        row["status"] = "running"
        state.update(current_vehicle_id=vehicle["vehicle_id"], progress_pct=100*index/len(selected),
                     vehicles=records+[dict(row)], message=f'{vehicle["vehicle_id"]} 계산 중')
        save_progress()
        vehicle_output = output / "vehicles" / vehicle["vehicle_id"]

        def reporter(message):
            message = str(message)
            match = _PROGRESS.search(message)
            fraction = min(.99, max(0.,float(match.group(1))/100)) if match else 0.
            if match:
                state["progress_pct"] = max(state["progress_pct"], 100*(index+fraction)/len(selected))
            soc = _SOC.search(message)
            if soc:
                state["vehicles"][-1]["final_soc_bms_pct"] = float(soc.group(1))
            state["message"] = vehicle["vehicle_id"]+" · "+message[-220:]
            save_progress()
            progress(f'FLEET {index+1}/{len(selected)} {vehicle["vehicle_id"]} | {message}')

        try:
            config = from_web(vehicle["request"])
            parameter_sets.add(config["battery"]["parameter_set"])
            manifest = run_cycles(config, vehicle_output, progress=reporter, history_db=history_db,
                                  _public_output=False)
            manifest = _tag_vehicle(vehicle_output, vehicle, manifest)
            row = _summary(vehicle, vehicle_output, manifest)
            row["parameter_set"]=manifest.get("parameter_set",config["battery"]["parameter_set"])
            manifest = finalize_public_output(vehicle_output, vehicle_id=vehicle["vehicle_id"])
            row["columns"] = manifest["columns"]
            row["files"] = {
                relative.removeprefix("team_data/"): "vehicles/"+vehicle["vehicle_id"]+"/"+relative
                for relative in sorted(VEHICLE_FILES) if (vehicle_output/relative).is_file()
            }
        except Exception as exc:
            row.update(status="failed", stop_reason=str(exc)[:500], files={})
            progress(f'VEHICLE_FAILED {vehicle["vehicle_id"]} | {type(exc).__name__}: {exc}')
        records.append(row)
        state.update(vehicles=list(records), progress_pct=100*(index+1)/len(selected))
        _write_summary(output, records)
        save_progress()

    completed = sum(record["status"] == "completed" for record in records)
    failed = sum(record["status"] == "failed" for record in records)
    observation_rows = combine_fleet_raw(output, records)
    manifest = dict(kind="fleet_result", schema_version=1, fleet_name=spec["fleet_name"],
        columns=6, observation_rows=observation_rows, public_export=public_contract(),
        status="completed" if completed == len(selected) else "partial",
        started_at=started, finished_at=now(), requested_vehicles=len(selected),
        completed_vehicles=completed, failed_vehicles=failed,
        incomplete_vehicles=len(selected)-completed-failed, vehicles=records,
        parameter_set=next(iter(parameter_sets)) if len(parameter_sets)==1 else "mixed_or_unknown",
        battery_parameter_sets=sorted(parameter_sets),
        execution_method="sequential_existing_cycle_runner_with_explicit_model_identity",
        time_basis="Each vehicle retains its battery elapsed simulation clock; not synchronized fleet UTC.",
        identity_policy="battery_id selects the existing saved state; vehicle_id labels exported scenarios",
        soh_policy="An unqualified or stale BMS estimate is not a measured healthy-battery label.",
        split_policy="Keep origin_pack_id groups together; five scenario names are not five independent measured packs.",
        files={name.removeprefix("team_data/"):name for name in sorted(FLEET_FILES)},
        selected_vehicle_ids=[item["vehicle_id"] for item in selected])
    write_json_atomic(output / "team_data" / "fleet_manifest.json", manifest)
    _report(output, manifest)
    _archive(output, records)
    write_json_atomic(output / "manifest.json", manifest)
    state.update(state="finished", progress_pct=100, current_vehicle_id=None,
        message=f'완료 {completed}대 · 미완료 {manifest["incomplete_vehicles"]}대 · 오류 {failed}대')
    save_progress()
    progress("PROGRESS 100% | "+state["message"])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run saved virtual EV fleet conditions")
    parser.add_argument("--config", default=str(ROOT / "history" / "fleet_profiles.json"))
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        spec = read_json(args.config)
        output = Path(args.output) if args.output else ROOT / "outputs" / (
            "fleet_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        result = run_fleet(spec, output, progress=lambda message:print(message, flush=True))
        print(f"RESULT {output.resolve()}", flush=True)
        print(f"STATUS {result['status']}", flush=True)
        return 0
    except (OSError, ValueError, ConfigError) as exc:
        print(f"Cannot run fleet: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
