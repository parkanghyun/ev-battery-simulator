"""Short full-size DFN circuit/thermal integration check, not vehicle validation.

Uses the existing public pack factory and held-current interface. It does not
exercise the vehicle's regenerative-braking permission map or infer lifetime.
No HistoryStore or user battery identifier is opened. Every artifact is isolated
under the supplied --output and existing evidence is never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from evsim.battery import create_pack
from evsim.config import read_config


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def numeric_finite(value):
    if isinstance(value, dict):
        return all(numeric_finite(v) for v in value.values())
    if isinstance(value, (tuple,list)):
        return all(numeric_finite(v) for v in value)
    return not isinstance(value,(float,int)) or math.isfinite(value)


def source_hashes():
    paths = [ROOT/"evsim/dfn_pack.py", ROOT/"evsim/battery.py", ROOT/"evsim/operating.py",
             ROOT/"configs/id3_dfn.json", ROOT/"calibration/id3_realistic_thermal.json",
             ROOT.parent/"ev_battery_electrochemical/echem/pack.py",
             ROOT.parent/"ev_battery_electrochemical/echem/engine.py",
             ROOT.parent/"ev_battery_electrochemical/echem/shared_engine.py",
             Path(__file__).resolve()]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def observe(pack, case, stage, expected_time, requested_current):
    state=pack.state
    cells=state["cells"]
    assert numeric_finite(state), "Non-finite public or diagnostic state"
    assert len(cells)==216 and len(pack.inner.engines)==216
    assert len({cell["independent_engine_id"] for cell in cells})==216
    assert len({id(e._accepted_solution) for e in pack.inner.engines})==216
    assert all(abs(e.state["time_s"]-expected_time)<1e-9 for e in pack.inner.engines)
    assert abs(state["time_s"]-expected_time)<1e-9
    assert abs(state["pack_current_a"]-requested_current)<1e-12
    current_error,parallel_error=0.,0.
    for group in range(108):
        pair=cells[group*2:group*2+2]
        current_error=max(current_error,abs(sum(c["current_a"] for c in pair)-requested_current))
        parallel_error=max(parallel_error,abs(pair[0]["voltage_v"]-pair[1]["voltage_v"]))
    voltage_error=abs(sum(state["group_voltages_v"])-requested_current*pack.inner.bus_resistance_ohm-state["pack_voltage_v"])
    assert current_error<1e-8
    assert parallel_error<=1.00001e-6
    assert voltage_error<1e-9
    assert all(2.4<c["voltage_v"]<4.3 for c in cells)
    counters=[e.state["counters"] for e in pack.inner.engines]
    min_v=min(c["voltage_v"] for c in cells);max_v=max(c["voltage_v"] for c in cells)
    summary={"case":case,"stage":stage,"time_s":state["time_s"],
        "pack_current_a":state["pack_current_a"],"pack_voltage_v":state["pack_voltage_v"],
        "instantaneous_pack_power_w":state["pack_current_a"]*state["pack_voltage_v"],
        "mean_interval_voltage_v":pack.mean_voltage_v,
        "soc_reference_pct":state["soc_reference_pct"],"soc_bms_pct":state["soc_bms_pct"],
        "cell_temperature_min_c":min(c["temperature_c"] for c in cells),
        "cell_temperature_max_c":max(c["temperature_c"] for c in cells),
        "cell_voltage_min_v":min_v,"cell_voltage_max_v":max_v,
        "cell_soc_min_pct":min(c["soc_pct"] for c in cells),
        "cell_soc_max_pct":max(c["soc_pct"] for c in cells),
        "cumulative_discharge_ah":state["cumulative_discharge_ah"],
        "cumulative_charge_ah":state["cumulative_charge_ah"],
        "cell_discharge_ah_sum":sum(c["discharge_ah"] for c in counters),
        "cell_charge_ah_sum":sum(c["charge_ah"] for c in counters),
        "maximum_group_kcl_error_a":current_error,
        "maximum_parallel_voltage_difference_v":parallel_error,
        "pack_voltage_sum_error_v":voltage_error,
        "independent_solutions":216,"shared_processed_graphs":len({id(e.simulation.built_model) for e in pack.inner.engines}),
        "all_finite":True,"all_216_times_synchronized":True,
        "within_hard_model_voltage_limits":True,
        "within_configured_operating_voltage_guards":min_v>=pack.config["voltage_guard_low_v"] and max_v<=pack.config["voltage_guard_high_v"],
        "dynamic_pulse_operating_range":state["dynamic_pulse_operating_range"],
        "whole_trajectory_validated":state["whole_trajectory_validated"],
        "soh_estimation_status":state["soh_estimation_status"],
        "bms_soh_pct":state["bms_soh_pct"],
        "aging_in_domain":state["aging_in_domain"],
        "thermal_balance":pack.last_thermal_balance,
        "jig_temperatures_c":pack.jig.tolist()}
    if pack.last_thermal_balance:
        assert abs(pack.last_thermal_balance["energy_residual_j"])<1e-6
    return summary,[dict(case=case,stage=stage,time_s=state["time_s"],**c,
                         net_discharge_ah=pack.inner.engines[c["independent_engine_id"]-1]._counters["net_discharge_ah"])
                    for c in cells]


def run_case(base, temperature):
    name="warm_20C" if temperature==20 else "cold_minus5C"
    output=base/name
    output.mkdir()
    config=read_config(ROOT/"configs/id3_dfn.json")
    config["battery"].update(initial_soc_pct=60, initial_temperature_c=temperature,dfn_resolution="full")
    config["lifetime"]={"enabled":True,"battery_id":f"isolated_full216_{name}","repeat_days":1}
    write_json(output/"config.json",config)
    started=time.perf_counter()
    pack=create_pack(config,progress=lambda _:None)
    build_wall=time.perf_counter()-started
    assert pack.series==108 and pack.parallel==2 and pack.nmodules==9
    for previous,current in zip(pack.inner.engines,pack.inner.engines[1:]):
        assert not np.shares_memory(np.asarray(previous._accepted_solution.all_ys[-1]),
                                    np.asarray(current._accepted_solution.all_ys[-1]))
    rows,cell_rows=[],[]
    row,raw=observe(pack,name,"initial",0.,0.)
    rows.append(row);cell_rows.extend(raw)
    elapsed=0.
    # Fixed-current pulses isolate circuit/state/thermal behavior. These are not
    # a road drive or a test of BMS regenerative-charging acceptance permission.
    segments=[("moderate_discharge",4.,80.,"drive"),
              ("low_charge_regen_equivalent",3.,-10.,"drive"),
              ("park_auxiliary_equivalent",3.,.05,"rest")]
    for stage,dt,current,mode in segments:
        before=rows[-1];t=time.perf_counter()
        pack.step(dt,current,temperature,mode=mode)
        elapsed+=dt
        row,raw=observe(pack,name,stage,elapsed,current)
        row["wall_s"]=time.perf_counter()-t
        row["interval_s"]=dt
        expected_discharge=before["cumulative_discharge_ah"]+max(current,0.)*dt/3600
        expected_charge=before["cumulative_charge_ah"]+max(-current,0.)*dt/3600
        assert abs(row["cumulative_discharge_ah"]-expected_discharge)<1e-12
        assert abs(row["cumulative_charge_ah"]-expected_charge)<1e-12
        assert abs(row["cell_discharge_ah_sum"]-108*expected_discharge)<1e-9
        assert abs(row["cell_charge_ah_sum"]-108*expected_charge)<1e-9
        if current>1:assert row["soc_reference_pct"]<before["soc_reference_pct"]
        if current<0:assert row["soc_reference_pct"]>before["soc_reference_pct"]
        rows.append(row);cell_rows.extend(raw)
        write_json(output/"progress.json",{"completed_segments":len(rows)-1,"simulated_s":elapsed,
                                           "wall_s":time.perf_counter()-started,"last":row})
        print(f"{name}: {stage} complete, t={elapsed}s, wall={row['wall_s']:.2f}s",flush=True)
    with (output/"cell_endpoint_observations.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(cell_rows[0]));writer.writeheader();writer.writerows(cell_rows)
    write_json(output/"pack_endpoints.json",rows)
    write_json(output/"provenance.json",pack.dfn_provenance)
    write_json(output/"final_checkpoint.json",pack.checkpoint())
    result={"status":"passed","case":name,"initial_temperature_c":temperature,
        "initial_bms_soc_pct":60,"topology":"108S2P / 9 modules / 216 independent DFN states",
        "build_wall_s":build_wall,"wall_s":time.perf_counter()-started,"simulated_s":elapsed,
        "completed_segments":3,"endpoint_rows":len(rows),"cell_endpoint_rows":len(cell_rows),
        "maximum_group_kcl_error_a":max(r["maximum_group_kcl_error_a"] for r in rows),
        "maximum_parallel_voltage_difference_v":max(r["maximum_parallel_voltage_difference_v"] for r in rows),
        "maximum_pack_voltage_sum_error_v":max(r["pack_voltage_sum_error_v"] for r in rows),
        "all_finite":True,"direction_and_Ah_checks_passed":True,
        "max_thermal_energy_residual_j":max(abs(r["thermal_balance"].get("energy_residual_j",0.)) for r in rows),
        "no_user_history_database_opened":True,
        "scope":"short held-current numerical/circuit/thermal integration, not measured vehicle accuracy or whole-trajectory validation"}
    write_json(output/"assessment.json",result)
    del pack
    gc.collect()
    return result,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/dfn_vehicle_validation_20261103/full216")
    args=parser.parse_args()
    base=args.output.resolve()
    if base.exists():raise RuntimeError("Evidence directory exists; choose a new --output")
    base.mkdir(parents=True)
    hashes=source_hashes();write_json(base/"source_sha256.json",hashes)
    try:
        warm,warm_rows=run_case(base,20.)
        cold,cold_rows=run_case(base,-5.)
        assert source_hashes()==hashes,"Model sources changed during the evidence run"
        comparison={"initial_pack_voltage_difference_cold_minus_warm_v":cold_rows[0]["pack_voltage_v"]-warm_rows[0]["pack_voltage_v"],
            "warm_discharge_voltage_drop_v":warm_rows[0]["pack_voltage_v"]-warm_rows[1]["pack_voltage_v"],
            "cold_discharge_voltage_drop_v":cold_rows[0]["pack_voltage_v"]-cold_rows[1]["pack_voltage_v"],
            "warm_discharge_temperature_rise_max_c":warm_rows[1]["cell_temperature_max_c"]-20,
            "cold_discharge_temperature_rise_max_c":cold_rows[1]["cell_temperature_max_c"]+5,
            "cold_outside_20C_calibration_flagged":not cold_rows[1]["dynamic_pulse_operating_range"] and not cold_rows[1]["aging_in_domain"],
            "not_a_regen_acceptance_policy_test":True}
        result={"status":"passed","cases":[warm,cold],"comparison":comparison,
                "limitations":["Only 10 simulated seconds per condition; no road distance or lifetime claim.",
                    "The public fixed-current pack interface bypasses vehicle/BMS current permission policies.",
                    "Cold response is an extrapolation beyond the 20C pulse/aging evidence scope.",
                    "Thermal coefficients were transferred from the existing model; no new vehicle thermal validation."]}
        write_json(base/"assessment.json",result)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    except BaseException as error:
        write_json(base/"failure.json",{"status":"failed","type":type(error).__name__,"error":str(error),
                    "saved_partial_evidence_preserved":True})
        raise


if __name__=="__main__":main()
