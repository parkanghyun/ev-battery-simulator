"""Replay selected continuous one-second drives from the KU Leuven BEV V2 ZIP."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "ev_battery_electrochemical")]

from evsim.battery import SimulationLimit
from evsim.config import validate_config
from evsim.durable_run import DurableRunJournal
from evsim.m50t_long_rom import M50TLongROMVehiclePack
from evsim.signals import M50TObservationLayer
from evsim.simulator import run_simulation
from tools.validate_dfn_measured_replay import energy, metrics


SOURCE_MD5 = "cc2d63758b411c0f8d4b61bdaa1fff1c"
BASE_CONFIG = ROOT / "configs/m50t_dfn.json"
CHANNELS = {
    "Timestamp": "source_timestamp",
    "BattVoltage132": "pack_voltage_v",
    "RawBattCurrent132": "pack_current_a",
    "SOCave292": "soc_bms_pct",
    "BMSminPackTemperature": "battery_temp_min_c",
    "BMSmaxPackTemperature": "battery_temp_max_c",
    "DI_uiSpeed": "speed_kph",
    "VCFRONT_tempAmbient": "ambient_temperature_c",
    "BMS_kWhRegenChargeTotal": "source_regen_counter_kwh",
}
BATTERY_FIELDS = ["pack_voltage_v", "pack_current_a", "soc_bms_pct",
                  "battery_temp_min_c", "battery_temp_max_c"]
MODEL_FIELDS = ["timestamp_s", *BATTERY_FIELDS, "speed_kph", "cumulative_charge_kwh"]


def read_window(archive, member, start, seconds):
    with archive.open(member) as stream:
        columns = pd.read_csv(stream, nrows=0).columns
        names = {column.casefold(): column for column in columns}
        selected = {names[key.casefold()]: value for key, value in CHANNELS.items()}
        stream.seek(0)
        source = pd.read_csv(stream, usecols=selected).rename(columns=selected)
    frame = source.iloc[start:start + seconds + 1].copy().reset_index(drop=True)
    times = pd.to_datetime(frame.source_timestamp, utc=True, format="mixed")
    if len(frame) != seconds + 1 or not times.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all():
        raise ValueError(f"Expected {seconds} continuous one-second intervals in {member}")
    required = frame.drop(columns=["source_timestamp", "source_regen_counter_kwh"])
    if not np.isfinite(required.to_numpy(float)).all():
        raise ValueError(f"Missing or nonfinite signal in {member}")
    frame.insert(0, "timestamp_s", np.arange(seconds + 1, dtype=float))
    return frame


def configuration(frame, profile):
    first = frame.iloc[0]
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(scenario_id="ku_leuven_v2_validation", sample_period_s=1)
    config["battery"].update(initial_soc_pct=float(first.soc_bms_pct),
        initial_temperature_c=float((first.battery_temp_min_c + first.battery_temp_max_c) / 2))
    config["sensors"]["enabled"] = False
    config["lifetime"] = dict(enabled=True, repeat_days=1, battery_id="KU-V2-REPLAY")
    config["phases"] = [dict(name="ku_leuven_drive", mode="drive", profile_csv=str(profile),
        profile_time_mode="original", duration_s=float(frame.timestamp_s.iloc[-1]), sample_period_s=1,
        ambient_temperature_c=float(first.ambient_temperature_c))]
    return validate_config(config)


def replay_speed(config, directory, receipt, backend):
    journal = DurableRunJournal(directory / "runtime.sqlite3", config, source_manifest=receipt,
        origin_pack_id=directory.name, retain_diagnostics=False)
    result = run_simulation(config, lambda msg: print(msg, flush=True), durable=journal,
        pack_factory=partial(M50TLongROMVehiclePack, backend=backend))
    rows = pd.DataFrame(result["observations"])
    return rows, dict(status=result["status"], stop_reason=result["stop_reason"],
        duration_s=result["duration_s"], curtailed_intervals=int(rows.power_limited.sum()),
        regen_control=result.get("drive_regen_energy"),
        independently_integrated_states=result["cell_variation_provenance"]["independent_ROM_states"])


def replay_current(config, source, backend):
    pack = M50TLongROMVehiclePack(config, lambda msg: print(msg, flush=True), backend=backend)
    phase = dict(config["phases"][0])
    reason = None
    try:
        pack.set_mode("drive")
        observe = M50TObservationLayer(config, pack).observe
        rows = [observe(pack, 0., phase, include_series_voltages=False)]
        for previous, sample in zip(source.itertuples(), source.iloc[1:].itertuples()):
            phase["ambient_temperature_c"] = previous.ambient_temperature_c
            try:
                pack.step(1., sample.pack_current_a, previous.ambient_temperature_c, mode="drive")
            except SimulationLimit as error:
                reason = str(error)
                break
            rows.append(observe(pack, sample.timestamp_s, phase, 1., speed_kph=sample.speed_kph,
                                include_series_voltages=False))
    finally:
        pack.close()
    return pd.DataFrame(rows), dict(status="stopped_at_limit" if reason else "completed",
        stop_reason=reason, duration_s=rows[-1]["timestamp_s"])


def endpoint_energy(frame):
    power = frame.pack_voltage_v.to_numpy() * frame.pack_current_a.to_numpy()
    return energy(power[1:], np.diff(frame.timestamp_s.to_numpy()))


def regen_counter_delta(frame):
    counter = frame.dropna(subset=["source_regen_counter_kwh"])
    if len(counter) < 2:
        return None
    return dict(delta_kwh=float(counter.source_regen_counter_kwh.iloc[-1] - counter.source_regen_counter_kwh.iloc[0]),
                count=len(counter), start_s=float(counter.timestamp_s.iloc[0]), end_s=float(counter.timestamp_s.iloc[-1]),
                monotonic=bool(counter.source_regen_counter_kwh.is_monotonic_increasing))


def summarize(source, rows, label):
    # ROM retries can add subsecond endpoints. For each measured second use
    # held current from the containing interval and interpolate state values.
    native_times = rows.timestamp_s.to_numpy()
    times = source.loc[source.timestamp_s <= native_times[-1] + 1e-8, "timestamp_s"].to_numpy()
    interval_end = np.searchsorted(native_times, times - 1e-8)
    interval_end = np.minimum(interval_end, len(native_times) - 1)
    exact = np.isclose(native_times[interval_end], times, atol=1e-8, rtol=0)
    sampled = pd.DataFrame({"timestamp_s": times})
    for key in MODEL_FIELDS[1:]:
        values = rows[key].to_numpy()
        sampled[key] = values[interval_end] if key == "pack_current_a" else np.interp(times, native_times, values)
    paired = source.merge(sampled, on="timestamp_s", suffixes=("_measured", "_model"))
    if len(paired) < 2:
        return paired, dict(compared_samples=0)
    scores = paired.iloc[1:]
    result = {key: metrics(scores[f"{key}_model"], scores[f"{key}_measured"])
              for key in BATTERY_FIELDS if key != "pack_current_a" or label == "speed"}
    voltage_error = scores.pack_voltage_v_model.to_numpy() - scores.pack_voltage_v_measured.to_numpy()
    result["pack_voltage_v"]["centered_rmse"] = float(np.std(voltage_error))
    result["pack_voltage_v"]["initial_aligned_rmse"] = float(np.sqrt(np.mean(
        (voltage_error - (paired.pack_voltage_v_model.iloc[0] - paired.pack_voltage_v_measured.iloc[0]))**2)))
    if label == "speed" and not np.allclose(scores.speed_kph_model, scores.speed_kph_measured, rtol=0, atol=1e-7):
        raise ValueError("Simulator did not follow the measured speed at comparison timestamps")
    if label == "speed":
        correlation = scores.pack_current_a_measured.corr(scores.pack_current_a_model)
        result["current_correlation"] = float(correlation) if np.isfinite(correlation) else None
    if label == "current" and not np.allclose(scores.pack_current_a_model, scores.pack_current_a_measured, rtol=0, atol=1e-7):
        raise ValueError("Pack current differs from the prescribed input")
    changes = {key: dict(measured=float(paired[f"{key}_measured"].iloc[-1] - paired[f"{key}_measured"].iloc[0]),
                         model=float(paired[f"{key}_model"].iloc[-1] - paired[f"{key}_model"].iloc[0]))
               for key in ("soc_bms_pct", "battery_temp_min_c", "battery_temp_max_c")}
    bounds = {key: dict(measured=[float(scores[f"{key}_measured"].min()), float(scores[f"{key}_measured"].max())],
                        model=[float(scores[f"{key}_model"].min()), float(scores[f"{key}_model"].max())])
              for key in BATTERY_FIELDS}
    finish = paired.timestamp_s.iloc[-1]
    overlap = source.loc[source.timestamp_s <= finish]
    reference_energy = endpoint_energy(overlap)
    model_energy = endpoint_energy(sampled)
    speed = overlap.speed_kph.to_numpy()
    result.update(compared_samples=len(scores), compared_seconds=float(finish),
        distance_km=float(np.trapezoid(speed, dx=1.) / 3600), changes=changes, bounds=bounds,
        source_start_utc=str(paired.source_timestamp.iloc[0]), source_end_utc=str(paired.source_timestamp.iloc[-1]),
        measured_energy=reference_energy, model_energy=model_energy,
        measured_regen_counter=regen_counter_delta(overlap),
        model_integrated_regen_kwh=float(sampled.cumulative_charge_kwh.iloc[-1]),
        interpolated_model_endpoints=int((~exact).sum()),
        initial_voltage_error_v=float(paired.pack_voltage_v_model.iloc[0] - paired.pack_voltage_v_measured.iloc[0]))
    return paired, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("casadi", "jax_cpu"), default="casadi")
    parser.add_argument("--window", nargs=4, action="append", required=True,
                        metavar=("LABEL", "MEMBER", "ZERO_BASED_ROW", "SECONDS"))
    args = parser.parse_args()
    with args.archive.open("rb") as source:
        md5 = hashlib.file_digest(source, "md5").hexdigest()
    if md5 != SOURCE_MD5:
        parser.error("ZIP does not match the V2 publisher checksum")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(archive_md5=md5, backend=args.backend, config_sha256=hashlib.sha256(BASE_CONFIG.read_bytes()).hexdigest(),
                   comparison_scope=dict(
                       simulated_pack="M50T NMC811 virtual 108S32P pack on an ID.3 vehicle model",
                       reference_pack="KU Leuven Model Y LFP/NCA. Vehicle-specific series counts are not established here.",
                       voltage_metrics="Raw metrics compare absolute pack voltages. Centered RMSE removes mean bias "
                                       "for shape comparison only. Initial-aligned RMSE compares voltage changes "
                                       "from the first sample. Neither changes the physical output or establishes "
                                       "absolute voltage accuracy for the virtual M50T pack."),
                   windows={})
    with ZipFile(args.archive) as archive:
        for label, member, start, seconds in args.window:
            if not label.isalnum() or not (0 <= int(start) and 1 <= int(seconds) <= 600):
                parser.error("Use an alphanumeric label, nonnegative row, and 1 to 600 seconds")
            directory = output / label
            directory.mkdir()
            frame = read_window(archive, member, int(start), int(seconds))
            profile = directory / "speed_input.csv"
            frame.assign(grade_pct=0).rename(columns={"timestamp_s": "time_s"})[
                ["time_s", "speed_kph", "grade_pct", "ambient_temperature_c"]].to_csv(profile, index=False)
            config = configuration(frame, profile)
            receipt = dict(member=member, member_crc32=f"{archive.getinfo(member).CRC:08x}",
                           start_row=int(start), requested_seconds=int(seconds), source_md5=md5)
            case = dict(**receipt,
                        ambient_range_c=[float(frame.ambient_temperature_c.min()), float(frame.ambient_temperature_c.max())],
                        initial_soc_pct=config["battery"]["initial_soc_pct"],
                        initial_temperature_c=config["battery"]["initial_temperature_c"])
            summary["windows"][label] = case
            for mode in ("speed", "current"):
                print(f"{label} {mode}", flush=True)
                before = perf_counter()
                if mode == "speed":
                    rows, status = replay_speed(config, directory, receipt, args.backend)
                else:
                    rows, status = replay_current(config, frame, args.backend)
                paired, scores = summarize(frame, rows, mode)
                paired.to_csv(directory / f"{mode}_comparison.csv", index=False)
                case[mode] = dict(**status, **scores, wall_seconds=perf_counter() - before)
                (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                                allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
