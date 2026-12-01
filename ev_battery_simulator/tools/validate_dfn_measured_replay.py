"""Read-only real-vehicle trace replay of the existing E78 DFN backend.

No new fit, voltage/SOC offset, original-file edit or vehicle DB write occurs.
One homogeneous DFN represents a 108S2P pack; this is explicitly not a test of
216 independent cell states. The fixed 6400..6520 s source window was selected
before simulation for acceleration, braking and moderate BMS SOC in the old
chronological holdout. A short cold-start replay does not recover prior cell
polarization, actual cell SOH or coolant history.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from html import escape
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evsim.battery import create_pack
from evsim.config import read_config, validate_config
from evsim.signals import ObservationLayer
from evsim.simulator import run_simulation


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def metrics(predicted, measured):
    error = np.asarray(predicted, float)-np.asarray(measured, float)
    return dict(n=len(error), rmse=float(np.sqrt(np.mean(error**2))),
                mae=float(np.mean(abs(error))), bias=float(np.mean(error)),
                peak_absolute_error=float(np.max(abs(error))))


def energy(power_w, dt):
    p, t = np.asarray(power_w, float), np.asarray(dt, float)
    return dict(net_kwh=float(np.sum(p*t)/3.6e6),
                discharge_kwh=float(np.sum(np.maximum(p, 0)*t)/3.6e6),
                charge_kwh=float(-np.sum(np.minimum(p, 0)*t)/3.6e6))


def paired_rows(observations, source):
    result = []
    for row, (_, measured) in zip(observations, source.iterrows()):
        result.append(dict(timestamp_s=float(row["timestamp_s"]), source_timestamp_s=float(measured.timestamp_s),
            measured_current_a=float(measured.measured_current_a), predicted_current_a=float(row["pack_current_a"]),
            measured_pack_voltage_v=float(measured.measured_pack_voltage_v), predicted_pack_voltage_v=float(row["pack_voltage_v"]),
            measured_soc_bms_pct=float(measured.measured_soc_pct), predicted_soc_bms_pct=float(row["soc_bms_pct"]),
            measured_temperature_mean_c=float(measured.measured_temperature_c),
            predicted_temperature_mean_c=float(np.mean([row[f"module_{i:02d}_temperature_c"] for i in range(1, 10)])),
            measured_speed_kph=float(measured.speed_kph), ambient_temperature_c=float(measured.ambient_temperature_c),
            measured_auxiliary_power_w=float(measured.auxiliary_power_w)))
    return result


def current_replay(config, source, output):
    c = deepcopy(config)
    pack = create_pack(c, progress=lambda value: print("CURRENT "+str(value), flush=True))
    phase = c["phases"][0]
    pack.set_mode("drive")
    observer = ObservationLayer(c, pack)
    observations = [observer.observe(pack, 0., phase)]
    powers = []
    source_rows = list(source.to_dict("records"))
    try:
        for i, item in enumerate(source_rows[1:], 1):
            dt = float(item["timestamp_s"]-source_rows[i-1]["timestamp_s"])
            # Right-endpoint zero-order hold matches recorded endpoint current.
            # No instantaneous voltage or measured SOC feedback is applied.
            current = float(item["measured_current_a"])
            pack.step(dt, current, float(item["ambient_temperature_c"]), mode="drive")
            powers.append(current*pack.mean_voltage_v)
            observations.append(observer.observe(pack, i, phase, dt, 0, float(item["speed_kph"])))
            if i % 30 == 0:
                print(f"CURRENT {i}/{len(source_rows)-1}", flush=True)
    finally:
        pd.DataFrame(paired_rows(observations, source.iloc[:len(observations)] )).to_csv(output/"measured_current_replay.csv", index=False)
        dump(output/"measured_current_checkpoint.json", pack.checkpoint())
    return observations, powers, pack.dfn_provenance


def summarize(rows, source, powers, duration):
    frame = pd.DataFrame(rows)
    measured = source.iloc[:len(frame)]
    dt = np.diff(measured.timestamp_s.to_numpy())
    reference_power = (measured.measured_current_a*measured.measured_pack_voltage_v).to_numpy()[1:]
    measured_energy = energy(reference_power, dt)
    model_energy = energy(powers, dt)
    distance = float(np.sum((measured.speed_kph.to_numpy()[1:]+measured.speed_kph.to_numpy()[:-1])/2*dt/3600))
    # The t=0 DFN has no measured prior polarization and current=0. Report its
    # initial error separately; dynamic metrics exclude this unmatched point.
    f = frame.iloc[1:]
    return dict(completed_seconds=duration, compared_samples=len(f), distance_km=distance,
        voltage_v=metrics(f.predicted_pack_voltage_v, f.measured_pack_voltage_v),
        current_a=metrics(f.predicted_current_a, f.measured_current_a),
        soc_pp=metrics(f.predicted_soc_bms_pct, f.measured_soc_bms_pct),
        temperature_c=metrics(f.predicted_temperature_mean_c, f.measured_temperature_mean_c),
        initial_unmatched_voltage_error_v=float(frame.predicted_pack_voltage_v.iloc[0]-frame.measured_pack_voltage_v.iloc[0]),
        measured_soc_change_pp=float(frame.measured_soc_bms_pct.iloc[-1]-frame.measured_soc_bms_pct.iloc[0]),
        predicted_soc_change_pp=float(frame.predicted_soc_bms_pct.iloc[-1]-frame.predicted_soc_bms_pct.iloc[0]),
        measured_temperature_change_c=float(frame.measured_temperature_mean_c.iloc[-1]-frame.measured_temperature_mean_c.iloc[0]),
        predicted_temperature_change_c=float(frame.predicted_temperature_mean_c.iloc[-1]-frame.predicted_temperature_mean_c.iloc[0]),
        measured_discharge_peak_a=float(f.measured_current_a.max()), model_discharge_peak_a=float(f.predicted_current_a.max()),
        measured_regen_peak_a=float(f.measured_current_a.min()), model_regen_peak_a=float(f.predicted_current_a.min()),
        measured_energy=measured_energy, model_energy=model_energy,
        voltage_normalized_rmse_pct=100*metrics(f.predicted_pack_voltage_v, f.measured_pack_voltage_v)["rmse"]/float(f.measured_pack_voltage_v.mean()),
        current_shape_correlation=float(np.corrcoef(f.predicted_current_a, f.measured_current_a)[0,1]),
        discharge_energy_error_pct=100*(model_energy["discharge_kwh"]/measured_energy["discharge_kwh"]-1),
        regen_energy_error_pct=100*(model_energy["charge_kwh"]/measured_energy["charge_kwh"]-1),
        net_energy_error_pct=100*(model_energy["net_kwh"]-measured_energy["net_kwh"])/abs(measured_energy["net_kwh"]),
        measured_net_wh_per_km=measured_energy["net_kwh"]*1000/distance,
        predicted_net_wh_per_km=model_energy["net_kwh"]*1000/distance)


def native_trace_crosscheck(report, source):
    """Independent signed energy/distance arithmetic on the original100ms log."""
    raw_path = ROOT/"datasets/id3_reference/Highway_15deg.csv"
    raw = pd.read_csv(raw_path, usecols=["time", "hv_battery_current", "hv_battery_voltage_x", "vehicle_speed", "hv_aux_power"])
    raw["relative_s"] = (raw.time-raw.time.iloc[0])/1000
    start, end = report["source_window_s"]
    native = raw[(raw.relative_s >= start)&(raw.relative_s <= end)]
    nt = native.relative_s.to_numpy(); ndt = np.diff(nt)
    npower = (-native.hv_battery_current*native.hv_battery_voltage_x).to_numpy()
    dt = np.diff(source.timestamp_s.to_numpy())
    power = (source.measured_current_a*source.measured_pack_voltage_v).to_numpy()
    speed = source.speed_kph.to_numpy(); native_speed = native.vehicle_speed.to_numpy()
    vehicle = json.loads((ROOT/"calibration/id3_realistic_vehicle.json").read_text(encoding="utf-8"))
    offset = float(vehicle["auxiliary_offset_w"])
    measured = float(np.sum(power[1:]*dt)/3.6e6)
    delta = report["measured_speed"]["model_energy"]["net_kwh"]-measured
    offset_energy = offset*(end-start)/3.6e6
    return dict(source_window_s=[start,end], source_sha256=report["source"]["sha256"],
        prepared_rows=len(source), native_rows=len(native),
        native_dt_min_s=float(ndt.min()), native_dt_max_s=float(ndt.max()),
        prepared_net_energy_right_kwh=measured,
        prepared_net_energy_trapezoid_kwh=float(np.sum((power[1:]+power[:-1])/2*dt)/3.6e6),
        native_net_energy_right_kwh=float(np.sum(npower[1:]*ndt)/3.6e6),
        native_net_energy_trapezoid_kwh=float(np.sum((npower[1:]+npower[:-1])/2*ndt)/3.6e6),
        energy_sign_positive_discharge=True,
        prepared_distance_km=float(np.sum((speed[1:]+speed[:-1])/2*dt/3600)),
        native_distance_km=float(np.sum((native_speed[1:]+native_speed[:-1])/2*ndt/3600)),
        start_speed_kph=float(speed[0]), end_speed_kph=float(speed[-1]),
        assumed_vehicle_mass_kg=vehicle["mass_kg"],
        vehicle_kinetic_energy_change_kwh=float(.5*vehicle["mass_kg"]*((speed[-1]/3.6)**2-(speed[0]/3.6)**2)/3.6e6),
        retained_auxiliary_offset_w=offset, retained_auxiliary_offset_energy_kwh=offset_energy,
        model_minus_measurement_net_energy_kwh=delta,
        offset_energy_as_fraction_of_net_error=float(offset_energy/abs(delta)) if delta else None,
        native_aux_power_energy_kwh=float(np.sum(native.hv_aux_power.to_numpy()[1:]*ndt)/3.6e6),
        warning="Offset scale comparison is arithmetic only, not causal attribution or a proposed subtraction; joint calibration and unmeasured road grade/wind/auxiliary definitions remain.",
        no_gradient_or_new_coefficients_created=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/dfn_vehicle_validation_20261103/measured_replay")
    parser.add_argument("--start", type=float, default=6400, help="Source start second in the frozen last40%% holdout")
    parser.add_argument("--end", type=float, default=6520, help="Source end second; interval must be 60..180 s")
    args = parser.parse_args(argv)
    if not (6162 <= args.start < args.end and 60 <= args.end-args.start <= 180):
        parser.error("Choose 60..180 seconds wholly in the original holdout (start >=6162), before examining model errors")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trace_path = ROOT/"calibration/Highway_15deg_1s.csv"
    source = pd.read_csv(trace_path)
    source = source[(source.timestamp_s >= args.start)&(source.timestamp_s <= args.end)].reset_index(drop=True)
    duration = args.end-args.start
    if len(source) != duration+1 or not np.allclose(np.diff(source.timestamp_s), 1):
        raise ValueError("Window must match available integer-second data without gaps")
    if not 11 <= source.measured_soc_pct.iloc[0] <= 95:
        dump(output/"rejected_window.json", dict(reason="Measured initial BMS SOC is outside the unchanged DFN initialization domain11..95%", initial_soc_pct=float(source.measured_soc_pct.iloc[0])))
        raise ValueError("Measured initial SOC outside11..95%; not clipped or refitted")
    source.to_csv(output/"fixed_measured_window.csv", index=False)
    profile = source[["timestamp_s", "speed_kph", "ambient_temperature_c", "auxiliary_power_w"]].copy()
    profile["timestamp_s"] -= profile.timestamp_s.iloc[0]
    profile = profile.rename(columns={"timestamp_s":"time_s"})
    profile["grade_pct"] = 0
    profile.to_csv(output/"speed_profile.csv", index=False)
    config = read_config(ROOT/"configs/id3_dfn.json")
    config.pop("cycling", None); config.pop("cycle_context", None)
    if "lifetime" in config:
        config["lifetime"]["enabled"] = False
    config["sensors"]["enabled"] = False
    config["battery"].update(initial_soc_pct=float(source.measured_soc_pct.iloc[0]),
        initial_temperature_c=float(source.measured_temperature_c.iloc[0]), dfn_resolution="representative")
    config["scenario_id"] = f"fixed_holdout_{args.start:g}_{args.end:g}_no_new_fit"
    config["phases"] = [dict(name="fixed_real_vehicle_replay", mode="drive", duration_s=duration,
        profile_csv=str(output/"speed_profile.csv"), profile_time_mode="original", ambient_temperature_c=15)]
    config = validate_config(config)
    dump(output/"config.json", config)
    inventory = json.loads((ROOT/"datasets/tum_uds/audit/signal_inventory.json").read_text(encoding="utf-8"))
    source_provenance = json.loads((ROOT/"datasets/id3_reference/Highway_15deg.csv.source.json").read_text(encoding="utf-8"))
    raw_source_sha = hashlib.sha256((ROOT/"datasets/id3_reference/Highway_15deg.csv").read_bytes()).hexdigest()
    if raw_source_sha != source_provenance["sha256"]:
        raise ValueError("Original measured source checksum differs from the saved provenance")
    report = dict(source=source_provenance, prepared_trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        original_source_sha256_verified=True,
        source_window_s=[args.start,args.end], chronological_holdout_start_s=6162,
        selection_reason="fixed 60..180 s holdout window chosen before simulating; no model-error selection or coefficient fitting",
        topology=dict(series=108, parallel=2, modules=9, represented_physical_cells=216,
                      independently_solved_DFN_cells=1, resolution="representative", cell_variation=False),
        initialization=dict(measured_bms_soc_pct=float(source.measured_soc_pct.iloc[0]),
            measured_pack_sensor_mean_temperature_c=float(source.measured_temperature_c.iloc[0]), ambient_c=15,
            prior_polarization="unknown; freshly equilibrated DFN at measured initial SOC",
            initial_jig_temperature="same measured pack mean, coolant history not identified", actual_vehicle_soh="unknown; fresh model"),
        measured_units=dict(current="A pack; positive discharge, negative regen (raw sign inverted during prior preparation)",
            voltage="V pack 108S",soc="BMS percent, not dashboard",temperature="mean of available original pack temperature sensors degC"),
        sampling="existing prepared 1 s first-available source record; right-endpoint held current for each interval",
        measured_current_test="total measured pack current is prescribed; vehicle demand and regen predictor are bypassed",
        measured_speed_test="existing vehicle, auxiliary, cooling and regeneration controllers predict demand with flat grade",
        aging_enabled_for_this_short_replay=False,
        changed_model_coefficients=False, voltage_offset_fitted=False, user_history_databases_opened=False,
        id1_signals=[dict(value_id=x["value_id"], name=x["name"], rows=x["rows"]) for x in inventory["signals"]],
        id1_comparison_limit="ID1 inventory contains no traction pack current; it cannot independently score current or energy response",
        limitations=["Short subset only; not validation of range, full trips, extreme temperature or aging/RUL",
            "One homogeneous independent DFN represents 216 physical cells, so cell scatter/current sharing is not assessed",
            "Existing BMS mapping, vehicle and thermal coefficients used Highway first60% TRAIN; this window is in its last40% holdout",
            "No initial polarization replay, measured SOH or independently measured coolant boundary",
            "Thermal network coefficients transferred from prior 2RC fit; DFN heat generation was not newly fitted",
            "Road grade and wind are not measured in the prepared trace; retained flat-road assumptions remain",
            "Voltage/current are endpoint comparisons of 1 s held inputs; subsecond peaks are unavailable",
            "Measured SOC is quantized/recalibrated; short-window SOC change is not precision capacity ground truth"])
    dump(output/"assessment.json", report)
    for case in ("measured_current", "measured_speed"):
        started = time.perf_counter()
        try:
            if case == "measured_current":
                observations, powers, provenance = current_replay(config, source, output)
            else:
                result = run_simulation(config, progress=lambda value:print("SPEED "+str(value), flush=True))
                observations = result["observations"]
                powers = [item["actual_mean_power_w"] for item in result["power_control_events"]]
                provenance = result["dfn_provenance"]
                dump(output/"speed_checkpoint.json", result["final_checkpoint"])
            paired = paired_rows(observations, source.iloc[:len(observations)])
            pd.DataFrame(paired).to_csv(output/(case+"_replay.csv"), index=False)
            value = summarize(paired, source, powers, observations[-1]["timestamp_s"])
            value.update(status="completed", wall_s=time.perf_counter()-started, provenance=provenance)
            report[case] = value
        except Exception as error:
            report[case] = dict(status="failed", error=f"{type(error).__name__}: {error}", wall_s=time.perf_counter()-started)
            (output/(case+"_failure.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        dump(output/"assessment.json", report)
        print(case+" "+json.dumps({k:v for k,v in report[case].items() if k!="provenance"}, ensure_ascii=True), flush=True)
    if report["measured_speed"]["status"] == "completed":
        report["native_trace_arithmetic_crosscheck"] = native_trace_crosscheck(report, source)
        dump(output/"native_trace_arithmetic_crosscheck.json", report["native_trace_arithmetic_crosscheck"])
        dump(output/"assessment.json", report)
    render(output, report)
    return 0 if all(report[k]["status"] == "completed" for k in ("measured_current", "measured_speed")) else 2


def render(output, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    specs = [("pack_voltage_v", "Pack voltage / V"), ("current_a", "Pack current / A"),
             ("soc_bms_pct", "BMS SOC / %"), ("temperature_mean_c", "Pack sensor mean / degC")]
    for case, label in (("measured_current", "DFN with measured current"), ("measured_speed", "DFN with measured speed")):
        path = output/(case+"_replay.csv")
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        for ax, (field, unit) in zip(axes, specs):
            if case == "measured_current":
                ax.plot(frame.timestamp_s, frame["measured_"+field], color="black", label="Real measured", linewidth=1.5)
            ax.plot(frame.timestamp_s, frame["predicted_"+field], label=label, alpha=.85)
            ax.set_ylabel(unit); ax.grid(alpha=.25)
    axes[0].legend(); axes[-1].set_xlabel("Elapsed time / s")
    start, end = report["source_window_s"]
    figure.suptitle(f"108S2P E78 DFN / fixed real-vehicle holdout {start:g}..{end:g} s / 1 representative DFN")
    figure.tight_layout(); figure.savefig(output/"comparison.png", dpi=150); plt.close(figure)
    rows = []
    for case in ("measured_current", "measured_speed"):
        value = report[case]
        case_label = "실측 전류 입력" if case == "measured_current" else "실측 속도 입력"
        if value["status"] != "completed":
            rows.append(f"<tr><td>{case_label}</td><td colspan=8>{escape(value['error'])}</td></tr>")
        else:
            current_error = "입력값" if case == "measured_current" else f"{value['current_a']['rmse']:.3f}"
            measured_net, model_net = value["measured_energy"]["net_kwh"], value["model_energy"]["net_kwh"]
            net_error = (f"{measured_net:+.5f}→{model_net:+.5f} kWh; Δ{model_net-measured_net:+.5f}"
                         if abs(measured_net) < .1 else f"{value['net_energy_error_pct']:+.2f}%")
            rows.append("<tr>"+"".join(f"<td>{item}</td>" for item in [case_label,
                f"{value['voltage_v']['rmse']:.3f}",current_error,
                f"{value['soc_pp']['rmse']:.3f}",f"{value['temperature_c']['rmse']:.3f}",
                net_error,f"{value['discharge_energy_error_pct']:+.2f}%",f"{value['regen_energy_error_pct']:+.2f}%",
                f"{value['predicted_net_wh_per_km']:.1f} / {value['measured_net_wh_per_km']:.1f}"])+"</tr>")
    cross = report.get("native_trace_arithmetic_crosscheck")
    arithmetic = (f"<p>원본100ms 기록 독립적분: {cross['native_net_energy_trapezoid_kwh']:.5f}kWh. "
        f"시작/종료 속도 {cross['start_speed_kph']:.2f}/{cross['end_speed_kph']:.2f}km/h, "
        f"차량 운동에너지 변화 {cross['vehicle_kinetic_energy_change_kwh']:.5f}kWh. "
        "순에너지가0에 가까우면 백분율보다 절대 kWh와 소비/회수 부호를 확인하세요. "
        '<a href="native_trace_arithmetic_crosscheck.json">독립 산술검토</a></p>') if cross else ""
    html = f'''<!doctype html><meta charset="utf-8"><title>DFN 실측 재생 검증</title>
<style>body{{max-width:1150px;margin:35px auto;font:16px/1.7 Arial,sans-serif;color:#172432}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border:1px solid #bbc8d6}}img{{width:100%}}li{{margin:8px 0}}</style>
<h1>DFN 실측 재생: 짧은 실차 구간 비교</h1><p>동일한 108S2P 팩. 독립 DFN 1개가 동일한 216셀을 대표합니다. 셀 편차·장기 노화 검증은 아닙니다. 원래 측정 구간 {start:g}~{end:g}초, 새 보정과 전압 오프셋 없음.</p>
<table><tr><th>입력</th><th>전압 RMSE V</th><th>전류 RMSE A</th><th>SOC RMSE %p</th><th>온도 RMSE °C</th><th>순에너지 오차 · 실측→모델</th><th>방전에너지 오차</th><th>회생에너지 오차</th><th>모델/실측 Wh/km</th></tr>{''.join(rows)}</table>
<p>측정 전류 입력 시험의 전류는 주어진 값이므로 그 전류 오차가 0인 것은 예측 정확도 지표가 아닙니다. 초기 무부하 한 표본은 동적 오차에서 제외하고 별도 기록했습니다. 초기 SOC·온도를 실측값으로 맞춘 2분 시험이므로 작은 SOC·온도 오차를 장시간 정확도로 해석할 수 없습니다.</p>
{arithmetic}
<img src="comparison.png"><h2>해석 범위</h2><ul>{''.join('<li>'+escape(x)+'</li>' for x in report['limitations'])}</ul>
<p><a href="assessment.json">원시 검증 수치</a> · <a href="fixed_measured_window.csv">고정 측정 구간</a> · <a href="measured_current_replay.csv">전류 입력 비교</a> · <a href="measured_speed_replay.csv">속도 입력 비교</a></p>'''
    (output/"report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
