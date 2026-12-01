"""Publish the six pack signals after detailed simulation/aggregation is complete.

Detailed exports remain an internal intermediate format. Never finalize a cycle
segment before the cycle/fleet runner has merged it and read its diagnostics.
"""
import csv
import json
import math
from pathlib import Path
import re
import tempfile

RAW_FIELDS = ("vehicle_id", "cycle_id", "timestamp_s", "voltage_v", "current_a", "temperature_c")
RAW_SCHEMA = "pack_raw_six_v1"
TEMPERATURE_CHANNEL = "module_01_temperature_c"


def public_contract():
    return dict(schema=RAW_SCHEMA, revision=2, file="team_data/raw_input.csv", columns=list(RAW_FIELDS),
        basis="whole_pack", temperature="fixed_module_sensor", temperature_channel_id=TEMPERATURE_CHANNEL,
        csv_encoding="utf-8", byte_order_mark=False,
        current_sign="positive_discharge_negative_charge_or_regeneration", ordinary_cycle_id=0,
        timestamp_unit="s", voltage_unit="V", current_unit="A", temperature_unit="degC",
        cycle_policy="Preserve recorded attempt IDs, including preparation 0 and partial attempts; ordinary non-cycling runs use 0.",
        completion_policy="A cycle ID does not prove completion; consult cycle_protocol in metadata.json.",
        time_basis="Preserve battery simulation seconds, including saved history; not UTC or minutes.")


def _number(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid {label} in simulation output") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite {label} in simulation output")
    return number


def _contained(path, root):
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Refusing linked or external simulation export path")


def _updated_report(html):
    added = False

    def download(match):
        nonlocal added
        if added:
            return ""
        added = True
        return '<a href="team_data/raw_input.csv">팩 원시 입력 CSV · 6열</a>'

    html = re.sub(r'<a href="team_data/[^"<>]+\.csv">[^<]*</a>', download, html)
    html = re.sub(r'(행 / )\d+(항목)', r'\g<1>6\2', html)
    html = html.replace("팩 모델에는 전체 CSV를, 단일 셀 모델에는 셀 기준 V/I/T와 매핑 설명을 사용합니다.",
        "시뮬레이션의 CSV 출력은 raw_input.csv 하나입니다. vehicle_id, cycle_id, timestamp_s, voltage_v, current_a, temperature_c 순서이며 전압·전류는 팩 전체 값입니다. 온도는 고정된 1번 모듈 센서(module_01_temperature_c) 값입니다. 방전은 +, 충전·회생은 −입니다.")
    html = html.replace("cell_vit.csv의 independent_engine_id", "내부 셀 진단의 independent_engine_id")
    html = html.replace("각 사이클 원본은 sessions/, 완료 여부는 cycle_summary.csv에서 확인하세요.",
        "내부 사이클 원본은 private/sessions/, 상세 완료 기록은 private/diagnostics/cycle_summary.csv에 보관합니다. 공개 메타데이터의 cycle_protocol에서도 완료 여부를 확인할 수 있습니다.")
    html = html.replace("각 세션의 원본 결과는 sessions 폴더에 있습니다.",
                        "각 세션의 내부 원본은 private/sessions 폴더에 있습니다.")
    return html


def _publish(output, moves, temporary, target, artifacts):
    """Stage all writes first; restore original paths on a publication exception."""
    staged, backups, moved = {}, {}, []
    sessions = output / "sessions"
    session_target = output / "private" / "sessions"
    session_moved = raw_moved = committed = False
    try:
        for path, payload in artifacts.items():
            _contained(path, output)
            with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix="."+path.name+".",
                                            suffix=".tmp", delete=False) as handle:
                staged[path] = Path(handle.name)
                handle.write(payload)
        (output / "private" / "diagnostics").mkdir(parents=True, exist_ok=True)
        for original, destination in moves:
            original.rename(destination)
            moved.append((original, destination))
        if sessions.exists():
            sessions.rename(session_target)
            session_moved = True
        temporary.rename(target)
        raw_moved = True
        for path, stage in staged.items():
            if path.exists():
                with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix="."+path.name+".",
                                                suffix=".backup", delete=False) as handle:
                    backup = Path(handle.name)
                try:
                    path.replace(backup)
                except BaseException:
                    backup.unlink()
                    raise
                backups[path] = backup
            stage.rename(path)
        committed = True
    except BaseException:
        # These renames need no free space for copying a completed simulation.
        # Keep a backup if rollback itself fails; never erase the only original.
        for path in reversed(list(staged)):
            if path in backups:
                backups[path].replace(path)
            elif not staged[path].exists() and path.exists():
                path.unlink()
        if raw_moved:
            target.rename(temporary)
        if session_moved:
            session_target.rename(sessions)
        for original, destination in reversed(moved):
            destination.rename(original)
        raise
    finally:
        for stage in staged.values():
            if stage.exists():
                try:
                    stage.unlink()
                except OSError:
                    pass  # Keep an orphan temp rather than mask the publication outcome.
        if committed:
            for backup in backups.values():
                if backup.exists():
                    try:
                        backup.unlink()
                    except OSError:
                        pass  # A completed export stays completed if backup cleanup fails.


def finalize_public_output(output, vehicle_id=None):
    """Turn a newly finished detailed run into its default six-column output.

    Projection retains every accepted observation and the exact pack V/I/time
    strings. Rich CSVs are moved, never deleted. Invalid data fails before any
    detailed files are moved or a six-column manifest is published.
    """
    output = Path(output).resolve()
    team = output / "team_data"
    source = team / "obd_timeseries.csv"
    target = team / "raw_input.csv"
    manifest_path = output / "manifest.json"
    diagnostics = output / "private" / "diagnostics"
    for path in (team, source, target, manifest_path, diagnostics, output / "sessions", output / "private" / "sessions"):
        _contained(path, output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if target.exists():
        raise ValueError("Six-column output already exists; refusing to overwrite a saved run")
    moves = [(path, diagnostics / path.name) for path in sorted(team.glob("*.csv"))]
    for original, destination in moves:
        _contained(original, output)
        _contained(destination, output)
        if destination.exists():
            raise ValueError(f"Diagnostic output already exists: {destination.name}")
    sessions = output / "sessions"
    if sessions.exists() and (output / "private" / "sessions").exists():
        raise ValueError("Private session archive already exists")
    identity = vehicle_id or manifest.get("fleet_identity", {}).get("vehicle_id")
    identity = identity or manifest.get("lifetime", {}).get("battery_id") or "EV-001"
    identity = str(identity)
    temporary = None
    try:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            required = {"timestamp_s", "pack_voltage_v", "pack_current_a"}
            if not required.issubset(fields) or TEMPERATURE_CHANNEL not in fields:
                raise ValueError("Detailed output must contain pack V/I/time and the fixed module_01 temperature sensor")
            if len(fields) != len(set(fields)):
                raise ValueError("Duplicate detailed output header")
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=team,
                                            prefix=".raw_input.", suffix=".tmp", delete=False) as raw:
                temporary = Path(raw.name)
                writer = csv.DictWriter(raw, fieldnames=RAW_FIELDS)
                writer.writeheader()
                count = 0
                last_times = {}
                first_interval = min_interval = max_interval = None
                uniform_interval = True
                for row in reader:
                    row_identity = row.get("vehicle_id") or identity
                    if row_identity != identity:
                        raise ValueError("Mixed vehicle identities in a single simulation output")
                    timestamp = _number(row.get("timestamp_s"), "timestamp_s")
                    voltage = _number(row.get("pack_voltage_v"), "pack_voltage_v")
                    _number(row.get("pack_current_a"), "pack_current_a")
                    temperature = _number(row.get(TEMPERATURE_CHANNEL), TEMPERATURE_CHANNEL)
                    cycle_id = row.get("cycle_id") or "0"
                    cycle_number = _number(cycle_id, "cycle_id")
                    if timestamp < 0 or voltage <= 0 or temperature <= -273.15 or cycle_number < 0 or not cycle_number.is_integer():
                        raise ValueError("Invalid time, pack voltage, temperature or cycle ID in simulation output")
                    group = (identity, int(cycle_number))
                    previous = last_times.get(group)
                    if previous is not None:
                        if timestamp <= previous:
                            raise ValueError("Timestamps must increase without duplicates within each vehicle/cycle")
                        interval = timestamp - previous
                        if first_interval is None:
                            first_interval = min_interval = max_interval = interval
                        else:
                            min_interval = min(min_interval, interval)
                            max_interval = max(max_interval, interval)
                            uniform_interval = uniform_interval and abs(interval - first_interval) <= 1e-9
                    last_times[group] = timestamp
                    writer.writerow(dict(vehicle_id=identity, cycle_id=cycle_id,
                        timestamp_s=row["timestamp_s"], voltage_v=row["pack_voltage_v"],
                        current_a=row["pack_current_a"], temperature_c=row[TEMPERATURE_CHANNEL]))
                    count += 1
        if not count or count != manifest.get("observation_rows"):
            raise ValueError("Observation count differs from the saved run manifest")
        contract = public_contract()
        contract.update(vehicle_id=identity,
            identity_source="explicit_vehicle_id" if vehicle_id else "saved_battery_id_or_file_scoped_EV-001",
            temperature_channels=[TEMPERATURE_CHANNEL], observation_rows=count)
        fixed_interval = first_interval if uniform_interval else None
        contract["sampling"] = dict(interval_s=fixed_interval,
            kind="fixed" if fixed_interval is not None else "variable_or_single_observation",
            min_observed_interval_s=min_interval,
            max_observed_interval_s=max_interval,
            within_vehicle_cycle_times_strictly_increasing=True,
            interpolation_performed=False)
        manifest["diagnostic_columns"] = manifest.get("columns")
        manifest["columns"] = len(RAW_FIELDS)
        manifest["public_export"] = contract
        manifest["acquisition_metadata"] = dict(schema_version="battery-raw-handoff-v1",
            purpose="Team handoff metadata; NOT a preprocessor --config file",
            measurement_scope="pack", voltage_channel_id="pack_voltage_v", current_channel_id="pack_current_a",
            temperature_channel_id=TEMPERATURE_CHANNEL, current_sign="discharge_positive",
            units=dict(timestamp_s="s",voltage_v="V",current_a="A",temperature_c="degC"),
            timestamp_origin="elapsed simulated seconds since this battery started; not UTC",
            sampling_interval_s=fixed_interval, sampling=contract["sampling"],
            cycle_definition=manifest.get("cycle_protocol",{}).get("definition",
                "Non-cycling observation segment; cycle_id=0 does not mean a completed charge/discharge cycle"),
            cycle_origin="observation-start", battery_chemistry=manifest.get("chemistry"),
            nominal_capacity_ah=manifest.get("nominal_pack_capacity_ah"),
            series_count=manifest.get("series_voltage_groups"), parallel_count=manifest.get("parallel_cells"),
            source="synthetic_pybamm_ev_plant",
            notes="Simulation attempt IDs are preserved, including preparation and partial attempts. They are not inferred EFC or automatically the consumer's driving-segment IDs. Actual preprocessor execution is not yet verified.")
        manifest["diagnostic_export"] = dict(directory="private/diagnostics", sessions="private/sessions",
            note="Detailed observations and cycle diagnostics are internal, not additional model input CSVs.")
        scope = manifest.get("detailed_report_scope")
        if isinstance(scope, dict) and isinstance(scope.get("note"), str):
            scope["note"] = scope["note"].replace("sessions/", "private/sessions/")
        analysis = manifest.get("analysis", {})
        if isinstance(analysis, dict):
            analysis["source_scope"] = "Precomputed from internal detailed observations in private/diagnostics; not from additional public input CSVs."
        if isinstance(analysis, dict) and isinstance(analysis.get("files"), dict):
            analysis["files"] = {key:value for key,value in analysis["files"].items()
                                 if not str(value).endswith(".csv")}
        soc = manifest.get("battery_soc", {})
        if isinstance(soc, dict) and isinstance(soc.get("source"), str):
            soc["source"] = soc["source"].replace("obd_timeseries.csv", "private/diagnostics/obd_timeseries.csv")
        artifacts = {}
        encode = lambda value:(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8")
        contract_path = team / "model_contract.json"
        if contract_path.exists():
            model_contract = json.loads(contract_path.read_text(encoding="utf-8-sig"))
            model_contract["public_export"] = contract
            model_contract["csv_input"] = dict(file="raw_input.csv", fields=list(RAW_FIELDS), basis="whole_pack")
            artifacts[contract_path] = encode(model_contract)
        report_path = output / "report.html"
        if report_path.exists():
            artifacts[report_path] = _updated_report(report_path.read_text(encoding="utf-8")).encode("utf-8")
        analysis_path = team / "observation_analysis.json"
        if analysis_path.exists() and isinstance(analysis, dict):
            artifacts[analysis_path] = encode(analysis)
        artifacts[team / "metadata.json"] = encode(manifest)
        artifacts[manifest_path] = encode(manifest)
        _publish(output, moves, temporary, target, artifacts)
        return manifest
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def combine_fleet_raw(output, records):
    """Concatenate only finalized vehicle CSVs; do not renumber their clocks/IDs."""
    output = Path(output).resolve()
    target = output / "team_data" / "raw_input.csv"
    if target.exists():
        raise ValueError("Fleet raw output already exists")
    count = 0
    with target.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for record in records:
            if "raw_input.csv" not in record.get("files", {}):
                continue
            source = output / "vehicles" / record["vehicle_id"] / "team_data" / "raw_input.csv"
            _contained(source, output)
            with source.open(encoding="utf-8-sig", newline="") as raw:
                reader = csv.DictReader(raw)
                if tuple(reader.fieldnames or ()) != RAW_FIELDS:
                    raise ValueError("Vehicle output does not match the six-column fleet schema")
                for row in reader:
                    if row["vehicle_id"] != record["vehicle_id"]:
                        raise ValueError("Fleet vehicle ID does not match its output folder")
                    writer.writerow(row)
                    count += 1
    return count
