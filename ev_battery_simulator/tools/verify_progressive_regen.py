"""Independent physical-flow audit of the labelled progressive cold-regeneration policy.

Run after production edits are complete. This tool changes no simulation parameters
or output counters. It records identical synthetic driving inputs at four initial
battery/ambient temperatures and checks the actual solved currents and energy.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import html
import json
import time

import numpy as np

from evsim.config import ROOT
from evsim.web_config import from_web
from evsim.simulator import run_simulation
from evsim.export import write_csv, write_json

OUT = ROOT / "outputs/progressive_regen_validation_20261029"
TEMPERATURES = (-5, 0, 10, 25)
DISTANCE_KM = 2
EVENTS = 3


def source_hashes():
    paths = list((ROOT / "evsim").glob("*.py"))
    paths += list((ROOT / "calibration").glob("*.json"))
    paths += [ROOT / "configs/id3_calibrated.json", ROOT / "configs/id3_realistic.json"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def payload(temperature):
    return dict(interface_version=3, driving_mode="general", distance_km=DISTANCE_KM,
                speed_kph=60, park_time=0, park_unit="minutes", temperature_c=temperature,
                hard_acceleration_count=EVENTS, hard_braking_count=EVENTS, seed=42)


def case(temperature):
    folder = OUT / "cases" / f"T{temperature}"
    before = source_hashes()
    if (folder / "summary.json").exists():
        saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if saved["source_sha256"] != before:
            raise RuntimeError(f"Existing result has different production sources: {folder}")
        print("EXISTING", temperature, flush=True)
        return saved
    print("START", temperature, flush=True)
    c = from_web(payload(temperature))
    started = time.monotonic()
    result = run_simulation(c, progress=lambda _: None)
    rows = result["observations"]
    commands = result["power_control_events"]
    limits = result.get("regen_limit_events", [])
    if len(commands) != len(rows)-1 or len(limits) != len(commands):
        raise RuntimeError("Every physical interval must have power and regen-limit diagnostics")
    ts = np.array([r["timestamp_s"] for r in rows], dtype=float)
    dt = np.diff(ts)
    actual_i = np.array([r["pack_current_a"] for r in rows], dtype=float)
    charge_kwh = np.array([r["cumulative_charge_kwh"] for r in rows], dtype=float)
    discharge_kwh = np.array([r["cumulative_discharge_kwh"] for r in rows], dtype=float)
    actual_net_kwh = np.diff(discharge_kwh-charge_kwh)
    accepted_kwh = np.array([r["accepted_target_power_w"]*r["interval_s"]/3.6e6
                             for r in commands])
    requested_kwh = np.array([r["requested_power_w"]*r["interval_s"]/3.6e6
                              for r in commands])
    unlimited = np.array([not r["power_limited"] for r in commands], dtype=bool)
    allowed = np.array([r["current_limit_a"] for r in limits], dtype=float)
    actual_charge = np.maximum(-actual_i[1:], 0)
    trace = np.array([[r["timestamp_s"], r["speed_kph"], r["odometer_km"]]
                      for r in rows], dtype="<f8")
    summary = dict(
        temperature_c=temperature,
        status=result["status"], stop_reason=result["stop_reason"],
        actual_distance_km=float(rows[-1]["odometer_km"]-rows[0]["odometer_km"]),
        duration_s=float(ts[-1]), observations=len(rows),
        peak_regen_current_magnitude_a=float(max(0, -actual_i.min())),
        peak_discharge_current_a=float(actual_i.max()),
        regen_ah=float(np.sum(actual_charge*dt)/3600),
        regen_energy_kwh=float(charge_kwh[-1]-charge_kwh[0]),
        discharge_energy_kwh=float(discharge_kwh[-1]-discharge_kwh[0]),
        net_terminal_energy_kwh=float((discharge_kwh[-1]-discharge_kwh[0])-
                                      (charge_kwh[-1]-charge_kwh[0])),
        friction_brake_energy_kwh=float(sum(e["friction_brake_power_kw"]*e["interval_s"]/3600
                                             for e in result["drive_events"])),
        hard_event_summary=result["driving_event_summary"],
        accepted_energy_absolute_error_wh=float(abs(actual_net_kwh-accepted_kwh).sum()*1000),
        accepted_energy_bias_wh=float((actual_net_kwh-accepted_kwh).sum()*1000),
        unlimited_energy_absolute_error_wh=float(abs(actual_net_kwh[unlimited]-
                                                    requested_kwh[unlimited]).sum()*1000),
        maximum_charge_limit_violation_a=float(max(0, (actual_charge-allowed).max())),
        initial_charge_current_limit_a=float(limits[0]["current_limit_a"]),
        initial_temperature_soc_factor=float(limits[0]["temperature_soc_factor"]),
        initial_battery_temperature_c=float(limits[0]["battery_temperature_c"]),
        minimum_recorded_battery_temperature_c=float(min(r["battery_temp_min_c"] for r in rows)),
        initial_soh_pct=float(rows[0]["soh_bms_pct"]),
        final_soh_pct=float(rows[-1]["soh_bms_pct"]),
        executed_speed_distance_time_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
        policy_ids=sorted({r["policy_id"] for r in limits}),
        source_sha256=before,
        sources_unchanged_during_run=before == source_hashes(),
        wall_seconds=time.monotonic()-started,
    )
    actual_counts=summary["hard_event_summary"]["actual"]
    summary["passed"] = bool(summary["status"] == "completed" and
        abs(summary["actual_distance_km"]-DISTANCE_KM) < 1e-7 and
        actual_counts["hard_acceleration"] == EVENTS and actual_counts["hard_braking"] == EVENTS and
        summary["peak_regen_current_magnitude_a"] > 0 and
        summary["maximum_charge_limit_violation_a"] < 1e-6 and
        summary["accepted_energy_absolute_error_wh"] < .01 and
        summary["unlimited_energy_absolute_error_wh"] < .01 and
        summary["initial_soh_pct"] == summary["final_soh_pct"] and
        summary["sources_unchanged_during_run"])
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "summary.json", summary)
    write_json(folder / "config_snapshot.json", c)
    write_csv(folder / "obd_timeseries.csv", rows)
    write_csv(folder / "power_control.csv", commands)
    write_csv(folder / "regen_limits.csv", limits)
    write_csv(folder / "drive_events.csv", result["drive_events"])
    print("DONE", temperature, "pass", summary["passed"], "regen_A",
          round(summary["peak_regen_current_magnitude_a"], 4), "regen_kWh",
          round(summary["regen_energy_kwh"], 7), "wall_s", round(summary["wall_seconds"], 1), flush=True)
    return summary


def report():
    records = sorted([json.loads(p.read_text(encoding="utf-8"))
                      for p in (OUT / "cases").glob("*/summary.json")], key=lambda r:r["temperature_c"])
    if [r["temperature_c"] for r in records] != list(TEMPERATURES):
        raise RuntimeError("Run all four temperatures before writing final report")
    checks = {
        "all_cases_passed": all(r["passed"] for r in records),
        "identical_executed_trace": len({r["executed_speed_distance_time_sha256"] for r in records}) == 1,
        "same_production_source_hashes": all(r["source_sha256"] == records[0]["source_sha256"] for r in records),
        "subzero_regen_is_nonzero": records[0]["peak_regen_current_magnitude_a"] > 0,
        "peak_regen_magnitude_increases_with_temperature": all(
            a["peak_regen_current_magnitude_a"] < b["peak_regen_current_magnitude_a"]
            for a,b in zip(records, records[1:])),
        "regen_energy_increases_with_temperature": all(
            a["regen_energy_kwh"] <= b["regen_energy_kwh"]+1e-8
            for a,b in zip(records, records[1:])),
        "friction_energy_does_not_increase_with_temperature": all(
            a["friction_brake_energy_kwh"]+1e-8 >= b["friction_brake_energy_kwh"]
            for a,b in zip(records, records[1:])),
    }
    manifest=dict(passed=all(checks.values()), checks=checks,
        protocol=dict(distance_km=DISTANCE_KM, speed_cap_kph=60, driving_mode="general",
                      hard_acceleration_count=EVENTS, hard_braking_count=EVENTS, seed=42,
                      temperatures_c=list(TEMPERATURES), parking_minutes=0, sensor_noise=False),
        limitations=[
            "The T x SOC multipliers are explicitly assumed; this is directionality validation, not an ID3 OEM calibration.",
            "Temperature means battery state; these cases start cells and ambient at the same temperature.",
            "Negative current magnitude measures charging/regen. Positive driving current can be larger when cold.",
            "No validated degradation model or SOH/RUL trend is introduced.",
            "Bilinear policy may limit regen; actual energy comes from physical voltage/current integration.",
        ], source_sha256=records[0]["source_sha256"])
    write_json(OUT / "validation_summary.json", manifest)
    write_json(OUT / "all_results.json", records)
    fields=("temperature_c", "peak_regen_current_magnitude_a", "regen_ah", "regen_energy_kwh",
            "friction_brake_energy_kwh", "net_terminal_energy_kwh", "passed")
    write_csv(OUT / "comparison.csv", [{k:r[k] for k in fields} for r in records])
    body="".join("<tr>"+"".join(f"<td>{value}</td>" for value in (
        f'{r["temperature_c"]:g}', f'{r["peak_regen_current_magnitude_a"]:.2f}',
        f'{r["regen_ah"]:.4f}',f'{r["regen_energy_kwh"]:.5f}',
        f'{r["friction_brake_energy_kwh"]:.5f}',"통과" if r["passed"] else "확인 필요"))+"</tr>"
        for r in records)
    details="".join(f'<li>{html.escape(k)}: {"통과" if v else "실패"}</li>' for k,v in checks.items())
    page=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>저온 회생전류 경향 검증</title><style>body{{font:16px/1.65 system-ui,sans-serif;max-width:980px;margin:36px auto;padding:0 20px;color:#1b2938}}h1{{font-size:26px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid #dce2e8;text-align:right;padding:10px 8px}}th{{background:#eef4f7}}.note{{padding:14px 18px;background:#edf4fa;border-radius:8px}}a{{color:#12639a}}</style>
<h1>온도별 회생전류 검증</h1><p class="note">2 km · 최대 60 km/h · 급가속 3회 · 급제동 3회 · 같은 실제 실행 속도·거리·시간. 외기와 초기 배터리 온도만 변경했습니다.</p>
<p>영하에서도 회생을 일부 허용하며 배터리가 차가울수록 허용량을 줄이는 <b>임시 가정 지도</b>를 검증했습니다. BMW 실차 연구의 경향을 참고한 값이며 ID.3 제조사 보정 지도나 실차 정확도 검증은 아닙니다.</p>
<table><thead><tr><th>초기 온도 °C</th><th>최대 회생전류 A</th><th>회생 Ah</th><th>회생 kWh</th><th>마찰제동 kWh</th><th>실행</th></tr></thead><tbody>{body}</tbody></table>
<p>회생전류는 CSV 음수 전류의 <b>크기</b>입니다. 표의 감소 경향은 회생 충전에 해당하며, 추운 배터리의 주행 방전전류가 낮아진다는 뜻은 아닙니다. SOH는 초기값을 유지하며 노화는 계산하지 않습니다.</p>
<p><b>전체 검증: {"통과" if manifest["passed"] else "확인 필요"}</b></p><ul>{details}</ul>
<p><a href="comparison.csv">비교 CSV</a> · <a href="validation_summary.json">검증 조건·판정</a> · <a href="all_results.json">상세 결과</a></p>
</html>'''
    (OUT / "report.html").write_text(page,encoding="utf-8")
    print("REPORT", manifest["passed"], json.dumps(checks), flush=True)
    if not manifest["passed"]:
        raise RuntimeError("One or more physical-flow validation checks failed; inspect raw case files")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--temperature", type=int, choices=TEMPERATURES)
    parser.add_argument("--report-only", action="store_true")
    args=parser.parse_args()
    if args.report_only:
        report()
    elif args.temperature is not None:
        case(args.temperature)
    else:
        for temperature in TEMPERATURES:
            case(temperature)
        report()


if __name__ == "__main__":
    main()
