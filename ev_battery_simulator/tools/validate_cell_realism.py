"""Fixed-parameter real PyBaMM 216-cell reference replay, never a refit.

Only initial measured BMS SOC and mean temperature initialise the model.
Measured midpoint pack current is prescribed over each prepared 1s interval.
Temperature, voltage and SOC observations after initialisation are targets
only. This validates a battery with known current, not speed-to-current.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import os
import time
from datetime import datetime,timezone
import numpy as np
import pandas as pd
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY","true")
import pybamm
from evsim.config import ROOT,read_config
from evsim.cell_pack import CellResolvedPack
from evsim.id3 import bms_data

OUTPUT=ROOT/"calibration/cell_realism_reference_validation.json"


def metrics(pred,observed):
    pred=np.asarray(pred,dtype=float)
    observed=np.asarray(observed,dtype=float)
    good=np.isfinite(pred)&np.isfinite(observed)
    error=pred[good]-observed[good]
    if not len(error):
        return dict(n=0,mae=None,rmse=None,bias=None)
    return dict(n=int(len(error)),mae=float(np.mean(abs(error))),
        rmse=float(np.sqrt(np.mean(error*error))),bias=float(np.mean(error)))


def hashes():
    paths=["evsim/cell_pack.py","evsim/operating.py",
        "calibration/id3_realistic_thermal.json","calibration/id3_cell_variation.json",
        "calibration/id3_cell.json","calibration/id3_long_rc.json","calibration/id3_bms.json"]
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}


def replay(filename,mode,ambient_c):
    start=time.monotonic()
    path=ROOT/"calibration"/filename
    data=pd.read_csv(path)
    t=data.timestamp_s.to_numpy(dtype=float)
    measured_i=data.measured_current_a.to_numpy(dtype=float)
    config=read_config(ROOT/"configs/id3_calibrated.json")
    config["battery"].update(cell_resolved=True,cell_variation_enabled=True,
        initial_soc_pct=float(data.measured_soc_pct.iloc[0]),
        initial_temperature_c=float(data.measured_temperature_c.iloc[0]))
    pack=CellResolvedPack(config,progress=lambda msg:print(msg,flush=True))
    bms_soc=float(data.measured_soc_pct.iloc[0])
    capacity=bms_data()["usable_capacity_ah"]
    rows=[]
    status="completed"; reason=""
    max_kcl_error=0.; max_common_voltage_error=0.
    def observation(k,interval_current,interval_s):
        state=pack.state
        cell_t=np.array([x["temperature_c"] for x in state["cells"]])
        cell_soc=np.array([x["soc_pct"] for x in state["cells"]])
        cell_i=np.array([x["current_a"] for x in state["cells"]])
        # Re-evaluation changes outputs at the same state, not the ODE states.
        y=np.asarray(pack.sim.solution.y)[:,-1]
        instant_v=pack._circuit(y,float(measured_i[k]))[-1]
        thermal=pack.last_cooling_command
        rows.append(dict(timestamp_s=float(t[k]),interval_s=float(interval_s),
            interval_current_a=float(interval_current),
            measured_current_a=float(measured_i[k]),
            measured_pack_voltage_v=float(data.measured_pack_voltage_v.iloc[k]),
            predicted_pack_voltage_v=float(instant_v),
            predicted_pack_voltage_interval_current_v=float(state["pack_voltage_v"]),
            measured_soc_bms_pct=float(data.measured_soc_pct.iloc[k]),
            predicted_soc_bms_pct=float(bms_soc),
            predicted_physical_soc_mean_pct=float(np.mean(cell_soc)),
            predicted_physical_soc_min_pct=float(np.min(cell_soc)),
            predicted_physical_soc_max_pct=float(np.max(cell_soc)),
            measured_temperature_mean_c=float(data.measured_temperature_c.iloc[k]),
            predicted_temperature_mean_c=float(np.mean(cell_t)),
            predicted_temperature_min_c=float(np.min(cell_t)),
            predicted_temperature_max_c=float(np.max(cell_t)),
            predicted_jig_temperature_mean_c=float(np.mean(state["jig_temperatures_c"])),
            cooling_heat_rejection_w=float(thermal.get("pack_heat_rejection_w",0)),
            cooling_electric_power_w=float(thermal.get("cooling_electric_power_w",0)),
            physical_cell_current_min_a=float(np.min(cell_i)),
            physical_cell_current_max_a=float(np.max(cell_i)),
            split=("train" if k<int(len(data)*.6) else "holdout")
                  if filename.startswith("Highway") else "holdout"))
    observation(0,0.,0.)
    next_progress=10
    for k in range(1,len(data)):
        dt=float(t[k]-t[k-1])
        if not 0<dt<=1.001:
            raise RuntimeError("Prepared reference requires positive <=1s intervals")
        current=float((measured_i[k-1]+measured_i[k])/2)
        try:
            pack.step(dt,current,ambient_c,mode=mode)
        except Exception as exc:
            status="stopped"; reason=f"{type(exc).__name__}: {exc}"
            print("STOP",filename,k,reason,flush=True)
            break
        bms_soc-=100*current*dt/3600/capacity
        observation(k,current,dt)
        if k%100==0 or k==len(data)-1:
            cell_i=np.array([x["current_a"] for x in pack.state["cells"]]).reshape(108,2)
            cell_v=np.array([x["voltage_v"] for x in pack.state["cells"]]).reshape(108,2)
            max_kcl_error=max(max_kcl_error,float(np.max(abs(cell_i.sum(axis=1)-current))))
            max_common_voltage_error=max(max_common_voltage_error,float(np.max(abs(cell_v[:,0]-cell_v[:,1]))))
        percent=int(100*k/(len(data)-1))
        if percent>=next_progress:
            print(f"REFERENCE {filename}: {percent}% t={t[k]:g}s "
                  f"wall={time.monotonic()-start:.1f}s",flush=True)
            next_progress+=10
    out=pd.DataFrame(rows)
    target=ROOT/"calibration"/("cell_realism_"+filename.replace(".csv","_comparison.csv"))
    out.to_csv(target,index=False)
    results={}
    for split in ["whole","train","holdout"]:
        sub=out if split=="whole" else out[out.split==split]
        if not len(sub):
            continue
        results[split]=dict(
            temperature_mean_c=metrics(sub.predicted_temperature_mean_c,sub.measured_temperature_mean_c),
            pack_voltage_v=metrics(sub.predicted_pack_voltage_v,sub.measured_pack_voltage_v),
            pack_voltage_interval_current_v=metrics(sub.predicted_pack_voltage_interval_current_v,sub.measured_pack_voltage_v),
            soc_bms_pp=metrics(sub.predicted_soc_bms_pct,sub.measured_soc_bms_pct))
    values=dict(filename=filename,mode=mode,status=status,stop_reason=reason,
        seed=config["seed"],series_groups=108,parallel_cells=2,modules=9,physical_cells=216,
        expected_rows=len(data),actual_rows=len(out),actual_duration_s=float(out.timestamp_s.iloc[-1]),
        expected_duration_s=float(t[-1]),wall_seconds=time.monotonic()-start,
        reference_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        output_file=target.relative_to(ROOT).as_posix(),
        output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        initial_bms_soc_pct=config["battery"]["initial_soc_pct"],
        initial_cell_temperature_c=config["battery"]["initial_temperature_c"],
        ambient_temperature_c=ambient_c,
        cell_capacity_min_ah=float(np.min(pack.capacities_ah)),
        cell_capacity_max_ah=float(np.max(pack.capacities_ah)),
        cell_capacity_mean_ah=float(np.mean(pack.capacities_ah)),
        max_temperature_spread_c=float(np.max(out.predicted_temperature_max_c-out.predicted_temperature_min_c)),
        final_physical_soc_spread_pp=float(out.predicted_physical_soc_max_pct.iloc[-1]-out.predicted_physical_soc_min_pct.iloc[-1]),
        max_kcl_error_a=max_kcl_error,max_parallel_voltage_mismatch_v=max_common_voltage_error,
        variation_provenance=pack.variation_provenance,
        physical_cell_parameters=pack.cell_parameters,
        thermal_parameters=pack.thermal_parameters,
        metrics=results)
    print("RESULT",filename,json.dumps(results,ensure_ascii=False),flush=True)
    return values


def main():
    started=datetime.now(timezone.utc).isoformat()
    initial_hashes=hashes()
    result=dict(schema_version=1,created_at_utc=started,pybamm_version=pybamm.__version__,
        model="Actual PyBaMM CellResolvedPack 108S2P,216 evolving physical cell states",
        input_method="Measured midpoint pack current held for each1s prepared interval",
        temperature_target="Mean of original available pack temperature sensors vs mean216 simulated physical cell temperatures",
        voltage_target="End-state circuit evaluated at observed sample current; interval-current voltage also reported",
        bms_soc_method="Initial measured BMS SOC then measured pack Ah /148.53082069872406Ah; separate from physical cell SOC",
        no_later_observation_feedback=True,no_refitting=True,
        source_sha256=initial_hashes,
        limitations=[
            "Battery validation with known current; speed-to-current and parked consumption are outside this test.",
            "Initial physical cells all start at the measured pack mean temperature; true sensor spatial offsets are not identified.",
            "Simulated physical cell min/max temperatures are reported, not compared to mean-sensor observations as if identical quantities.",
            "Measured24-cell relative scatter is reassigned to generated216-cell pack; no claim that these are this vehicle's actual cells.",
            "Same Highway file split after6162rows; charge40-80 is a separate reference file.",
            "Previously examined holdout files are diagnostic checks, not a new blind external evaluation.",
            "Thermal fitted from TRAIN only; this tool does not adjust coefficients based on comparison results."],
        references={})
    for name,mode,ambient in [("Highway_15deg_1s.csv","drive",15),
            ("Fast_charging_40-80_VW_warm_1s.csv","charge",25)]:
        result["references"][name]=replay(name,mode,ambient)
        result["source_hashes_unchanged"]=initial_hashes==hashes()
        OUTPUT.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    result["completed_at_utc"]=datetime.now(timezone.utc).isoformat()
    result["all_references_completed"]=all(x["status"]=="completed" for x in result["references"].values())
    OUTPUT.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    lines=["","## 실제216셀 PyBaMM 고정 전류 검증","",
        "새 계수와24셀 상대 편차를 고정한 뒤 실제CellResolvedPack으로1초 간격 재생했다.",
        "초기SOC와 평균온도만 실측으로 초기화했으며 이후 온도·전압·SOC 관측값은 되먹임하지 않았다.",
        "전류는 실측이므로 속도→전류·주차 전력 정확도의 검증이 아니다.",
        "측정센서 평균과216셀 온도 평균을 비교하며, 셀 최고·최저는 별도 출력했다.","",
        "| 보류 구간 | 실제216셀 평균온도MAE°C | 팩 전압MAE V | BMS SOC MAE%p |","|---|---:|---:|---:|"]
    for name,v in result["references"].items():
        h=v["metrics"]["holdout"]
        lines.append(f"| {name} | {h['temperature_mean_c']['mae']:.4f} | {h['pack_voltage_v']['mae']:.4f} | {h['soc_bms_pp']['mae']:.4f} |")
    lines+=["","고정된 열·편차 파일 해시,216개 셀 파라미터, 완료 범위, 전류합 검사는 cell_realism_reference_validation.json에 저장했다.",
        "코드 변경 없이 전방 검증했으며 기존 참고 오차를 이 새 모델의 결과로 덮어쓰지 않았다."]
    with (ROOT/"docs/THERMAL_RECALIBRATION.md").open("a",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print("VALIDATION COMPLETE",result["all_references_completed"],flush=True)


if __name__=="__main__":
    main()
