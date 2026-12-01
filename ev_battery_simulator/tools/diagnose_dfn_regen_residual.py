"""Decompose regenerative-energy residual on the frozen 15 C TRAIN prefix.

This is a diagnostic, not a fit or an OEM charge-acceptance map. Only the
first 60,000 original 100 ms rows (0 <= t < 6000 s) are read. The algebraic
policy counterfactuals condition on measured SOC/T/available group V;
they are not a new dynamic DFN replay and cannot prove its counterfactual
temperatures, voltages, or saved energy. No production coefficient is edited.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evsim.vehicle import drive_demand
from calibrate_dfn_vehicle_load import measured_temperature_conditioned_cooling

OUT = ROOT / "outputs/dfn_voltage_soc_regen_20261104/regen_train"
RAW = ROOT / "datasets/id3_reference/Highway_15deg.csv"
BEFORE = ROOT / "backups/dfn_before_voltage_soc_regen_20261104/ev_battery_simulator"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kwh(power):
    return float(np.sum(power)/3.6e6)


def energy(power):
    p = np.asarray(power, float)
    return dict(net_kwh=kwh(p), discharge_kwh=kwh(np.maximum(p, 0)),
                regen_kwh=kwh(np.maximum(-p, 0)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_header = pd.read_csv(RAW, nrows=0).columns
    groups = [v for v in source_header if v.startswith("cell_voltage_")]
    temperatures = [v for v in source_header if v.startswith("pack_temp_")]
    columns = ["time", "hv_battery_current", "hv_battery_voltage_x", "hv_soc", "vehicle_speed", "hv_aux_power", *groups, *temperatures]
    raw = pd.read_csv(RAW, nrows=60000, usecols=columns)
    t = (raw.time.to_numpy(float)-float(raw.time.iloc[0]))/1000
    assert len(raw) == 60000 and t[0] == 0 and np.allclose(np.diff(t), .1) and t[-1] < 6000
    assert len(groups) == 108 and len(temperatures) == 19
    # Keep the diagnosed source frozen after production adopts the replacement
    # policy. Importing a qualified package name preserves .config resolution;
    # pass the frozen JSON explicitly so the old loader never reads a new file.
    frozen_operating=BEFORE/"evsim/operating.py"
    spec=importlib.util.spec_from_file_location("evsim._regen_diagnosis_before_change",frozen_operating)
    old_operating=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_operating)
    regen_charge_limit=old_operating.regen_charge_limit
    config = json.loads((BEFORE/"configs/id3_dfn.json").read_text(encoding="utf-8"))
    policy = json.loads((BEFORE/"calibration/dfn_regen_charge_policy.json").read_text(encoding="utf-8"))
    assert policy["policy_id"]=="dfn_separate_regen_soc_guard_v1"
    vehicle = config["vehicle"]
    current = -raw.hv_battery_current.to_numpy(float)
    voltage = raw.hv_battery_voltage_x.to_numpy(float)
    power = current*voltage
    cooling, _, _, _ = measured_temperature_conditioned_cooling(raw)
    # Each outgoing interval is [i,i+1 s], using only existing TRAIN samples.
    starts = np.arange(0, 59990, 10)
    ends = starts+10
    average = lambda values: np.trapezoid(np.asarray(values)[starts[:, None]+np.arange(11)], dx=.1, axis=1)
    measured_power = average(power)
    measured_regen = average(np.maximum(-power, 0))
    measured_discharge = average(np.maximum(power, 0))
    measured_current = average(current)
    vmean = average(voltage)
    aux = average(raw.hv_aux_power.to_numpy(float))
    cool = average(cooling)
    speed = raw.vehicle_speed.to_numpy(float)
    # CAN group voltages are staggered: max 30 / 108 are present per raw row.
    # Forward fill only; never use a future value to initialize a group.
    group_values = raw[groups].ffill()
    row_number = np.arange(len(raw), dtype=float)
    last_update = pd.DataFrame(np.where(raw[groups].notna(), row_number[:, None], np.nan)).ffill()
    max_age = np.max(row_number[:, None]-last_update.to_numpy(), axis=1)*.1
    # The full scan takes around80 s. Its held maximum/sum are NOT a valid
    # instantaneous pack maximum. Use the currently present subset only. This
    # maximum is a lower bound on the unknown true simultaneous group maximum;
    # the resulting voltage permission is optimistic, making contradictions of
    # the proportional guard conservative. Rows with no present group are out.
    high_v = raw[groups].max(axis=1).to_numpy(float)
    group_sum = group_values.sum(axis=1, min_count=108).to_numpy(float)
    complete = group_values.notna().all(axis=1).to_numpy()
    fresh = raw[groups].notna().any(axis=1).to_numpy()
    temp_min = raw[temperatures].ffill().min(axis=1).to_numpy(float)
    soc = raw.hv_soc.to_numpy(float)
    limits = [regen_charge_limit(config, float(temp_min[i]), float(soc[i]),
                                float(high_v[i]) if np.isfinite(high_v[i]) else 4.18, policy=policy)
              for i in starts]
    factors = {name: np.array([v[name] for v in limits]) for name in
               ("temperature_soc_factor", "soc_guard_factor", "voltage_guard_factor")}
    valid = fresh[starts] & np.isfinite(vmean)
    baseline = np.zeros(len(starts))
    wheel = np.zeros(len(starts))
    no_cap = np.zeros(len(starts))
    eta_one = np.zeros(len(starts))
    no_residual = np.zeros(len(starts))
    for j, (i, end) in enumerate(zip(starts, ends)):
        v = deepcopy(vehicle)
        v["auxiliary_power_w"] = float(aux[j]+vehicle.get("auxiliary_offset_w", 0))
        d = drive_demand(v, float(speed[i]), float(speed[end]), 0, 1.)
        wheel[j] = d["wheel_power_w"]
        baseline[j] = d["requested_battery_power_w"]+cool[j]
        v["max_regen_kw"] = 1e9
        no_cap[j] = drive_demand(v, float(speed[i]), float(speed[end]), 0, 1.)["requested_battery_power_w"]+cool[j]
        v["max_regen_kw"] = vehicle["max_regen_kw"]
        v["regen_efficiency"] = 1.
        eta_one[j] = drive_demand(v, float(speed[i]), float(speed[end]), 0, 1.)["requested_battery_power_w"]+cool[j]
        no_residual[j] = baseline[j]-vehicle.get("auxiliary_offset_w", 0)
    maximum_a = config["battery"]["pack_max_charge_a"]
    names = list(factors)
    def accepted(enabled):
        product = np.minimum.reduce([np.ones(len(starts)), *(factors[n] for n in enabled)])
        return np.maximum(baseline, -vmean*maximum_a*product)
    full = accepted(names)
    # Exact Shapley attribution of interactions among the three policy factors,
    # conditional on measured states. Contributions sum to joint guard loss.
    contribution = {n: 0. for n in names}
    for order in permutations(names):
        enabled = []
        previous = energy(accepted(enabled)[valid])["regen_kwh"]
        for name in order:
            enabled.append(name)
            following = energy(accepted(enabled)[valid])["regen_kwh"]
            contribution[name] += (previous-following)/6
            previous = following
    base_energy = energy(baseline[valid])
    capped_energy = energy(accepted([])[valid])
    joint_loss = capped_energy["regen_kwh"]-energy(full[valid])["regen_kwh"]
    assert abs(sum(contribution.values())-joint_loss) < 1e-10
    mask_regen = measured_regen > 200
    observed_charge_a = np.maximum(-measured_current, 0)
    permission_a = maximum_a*np.minimum.reduce([factors[n] for n in names])
    incompatible = valid & mask_regen & (observed_charge_a > permission_a+5.)
    endpoint_max = high_v[ends]
    rows = pd.DataFrame(dict(timestamp_start_s=t[starts], interval_s=1.,
        measured_mean_current_a=measured_current, measured_mean_pack_power_w=measured_power,
        measured_discharge_w=measured_discharge, measured_regen_w=measured_regen,
        wheel_power_flat_w=wheel, predicted_requested_pack_power_w=baseline,
        predicted_no_motor_power_cap_w=no_cap, predicted_eta_regen_one_w=eta_one,
        predicted_zero_residual_aux_w=no_residual, measured_aux_w=aux, fixed_cooling_proxy_w=cool,
        measured_start_soc_pct=soc[starts], measured_start_temperature_min_c=temp_min[starts],
        measured_start_available_group_voltage_max_lower_bound_v=high_v[starts],
        measured_end_available_group_voltage_max_lower_bound_v=endpoint_max,
        measured_mean_pack_voltage_v=vmean, group_readout_max_age_s=max_age[starts],
        available_group_count=raw[groups].notna().sum(axis=1).to_numpy()[starts],
        available_group_voltage_subset_valid=valid,
        measured_pack_minus_stale_held_group_sum_v_not_synchronous=voltage[starts]-group_sum[starts],
        **factors, measured_state_policy_limit_a=permission_a,
        measured_state_proxy_accepted_power_w=full, measurement_exceeds_proxy_permission_by_5a=incompatible))
    rows.to_csv(OUT/"train_interval_diagnosis.csv", index=False, float_format="%.12g")
    examples = rows.loc[incompatible].sort_values("measured_mean_current_a").head(25)
    examples.to_csv(OUT/"guard_conflict_examples.csv", index=False, float_format="%.12g")
    # These bounds do not change production auxiliary loads or efficiencies.
    variants = {"requested_no_current_guards":baseline, "measured_state_all_current_guards":full,
                "only_pack_current_cap_300a":accepted([]), "no_motor_regen_cap":no_cap,
                "regen_efficiency_upper_bound_one":eta_one, "zero_unidentified_aux_residual_bound":no_residual}
    cf = {n: energy(p[valid]) for n,p in variants.items()}
    measured_energy = dict(net_kwh=kwh(measured_power[valid]), discharge_kwh=kwh(measured_discharge[valid]),
                           regen_kwh=kwh(measured_regen[valid]))
    measured_interval_sign_energy=energy(measured_power[valid])
    braking=valid & (wheel < -5000) & mask_regen
    equivalent_efficiency = np.divide(measured_regen+aux+vehicle.get("auxiliary_offset_w",0)+cool,
                                     -wheel,out=np.zeros(len(wheel)),where=wheel < -5000)
    above_one = braking & (equivalent_efficiency > 1.05)
    resolution_audit=[]
    for sample_step in (1,2,5,10):
        ii=np.arange(0,59990,sample_step);jj=ii+sample_step;dt=sample_step*.1
        v0=speed[ii]/3.6;v1=speed[jj]/3.6;vm=(v0+v1)/2;kmh=vm*3.6
        wp=(.5*vehicle["mass_kg"]*vehicle["power_model"]["effective_mass_factor"]*(v1*v1-v0*v0)/dt
            +(vehicle["road_load_f0_n"]+vehicle["road_load_f1_n_per_kph"]*kmh
              +vehicle["road_load_f2_n_per_kph2"]*kmh*kmh)*vm)
        indices=ii[:,None]+np.arange(sample_step+1)
        mean=lambda a:np.trapezoid(a[indices],dx=.1,axis=1)/dt
        bp=np.where(wp>=0,wp/vehicle["drivetrain_efficiency"],
                    np.maximum(wp*vehicle["regen_efficiency"],-vehicle["max_regen_kw"]*1000))
        bp+=mean(raw.hv_aux_power.to_numpy(float))+vehicle.get("auxiliary_offset_w",0)+mean(cooling)
        acceleration=(v1-v0)/dt
        resolution_audit.append(dict(interval_s=dt,intervals=len(ii),duration_s=float(len(ii)*dt),
            no_current_guard_energy=energy(bp*dt),
            peak_absolute_finite_difference_acceleration_m_s2=float(abs(acceleration).max()),
            acceleration_samples_above_0p3g=int(np.sum(abs(acceleration)>.3*9.80665)),
            total_flat_road_negative_wheel_energy_kwh=kwh(np.maximum(-wp,0)*dt),
            non_oem_cap_clipping_energy_kwh=kwh(np.maximum(-wp*vehicle["regen_efficiency"]-vehicle["max_regen_kw"]*1000,0)*dt)))
    assert abs(resolution_audit[-1]["no_current_guard_energy"]["regen_kwh"]-base_energy["regen_kwh"])<1e-10
    binned=[]
    for low,high in [(0,80),(80,85),(85,90),(90,95),(95,100.0001)]:
        m=valid & mask_regen & (soc[starts]>=low) & (soc[starts]<high)
        if not np.any(m):continue
        binned.append(dict(soc_min=low,soc_max=high,intervals=int(m.sum()),
            measured_regen_kwh=kwh(measured_regen[m]),requested_regen_kwh=energy(baseline[m])["regen_kwh"],
            proxy_accepted_regen_kwh=energy(full[m])["regen_kwh"],
            maximum_observed_charge_a=float(observed_charge_a[m].max()),
            maximum_observed_start_group_voltage_v=float(high_v[starts][m].max()),
            maximum_observed_end_group_voltage_v=float(endpoint_max[m].max()),
            permission_conflict_intervals=int(incompatible[m].sum())))
    result = dict(status="diagnosis_complete_not_a_calibration", source_sha256=sha(RAW),
        source_rows_read=len(raw),read_relative_range_s=[float(t[0]),float(t[-1])],
        later_source_values_read=False,source_30C_read=False,production_parameters_changed=False,
        compared_intervals=int(valid.sum()),excluded_missing_group_subset_intervals=int((~valid).sum()),
        configuration_sha256=sha(BEFORE/"configs/id3_dfn.json"),
        frozen_before_change_source=str(BEFORE),
        frozen_operating_sha256=sha(frozen_operating),
        vehicle_calibration_sha256=sha(ROOT/"calibration/dfn_vehicle_load.json"),
        regen_policy_sha256=sha(BEFORE/"calibration/dfn_regen_charge_policy.json"),
        group_voltage_readout=dict(channels=len(groups),maximum_simultaneous_raw_channels=int(raw[groups].notna().sum(axis=1).max()),
            causal_forward_fill_for_staleness_audit_only=True,future_backfill=False,
            full_108_scan_minimum_worst_age_s=float(np.nanmin(max_age[starts][complete[starts]])),
            full_108_scan_maximum_worst_age_s=float(np.nanmax(max_age[starts][complete[starts]])),
            selected_guard_voltage="Available groups in the current raw row: optimistic lower bound on simultaneous full-pack maximum, not a complete108group maximum",
            asynchronous_measurement_not_instantaneous_true_max=True),
        measured_energy_native100ms=measured_energy,
        measured_energy_after_one_second_netting=measured_interval_sign_energy,
        native_vs_net_interval_regen_difference_kwh=measured_energy["regen_kwh"]-measured_interval_sign_energy["regen_kwh"],
        algebraic_counterfactuals=cf,
        pure_power_cap_loss_kwh=base_energy["regen_kwh"]-capped_energy["regen_kwh"],
        policy_factor_shapley_regen_loss_kwh=contribution,joint_policy_guard_loss_kwh=joint_loss,
        individual_guard_leave_one_out_regen_gain_kwh={n:energy(accepted([v for v in names if v!=n])[valid])["regen_kwh"]-cf["measured_state_all_current_guards"]["regen_kwh"] for n in names},
        permission_conflicts=dict(intervals=int(incompatible.sum()),
            measured_regen_energy_kwh_in_conflicts=kwh(measured_regen[incompatible]),
            max_observed_charge_a=float(np.max(observed_charge_a[valid])),
            raw_group_voltage_max_v=float(raw[groups].max().max()),
            conflicts_with_available_endpoint_group_voltage_at_most_4p2=int(np.sum(incompatible & (endpoint_max<=4.2))),
            full_pack_simultaneous_endpoint_voltage_safe_not_established=True,
            scope="Measured-state proxy contradicts observed demand acceptance, not an identified OEM acceptance envelope"),
        implied_flat_road_regen_efficiency_above_1p05=dict(intervals=int(above_one.sum()),
            measured_regen_kwh=kwh(measured_regen[above_one]),
            interpretation="Unobserved grade/wind/rotational inertia, CAN phase, auxiliary boundary or simplified road force remain confounded. Do not fit efficiency > 1."),
        frozen_parameter_speed_resolution_audit=resolution_audit,
        speed_resolution_caution="Algebra only; finite-difference100ms speed may amplify CAN resolution/latency/noise and can hit artificial power caps. Do not adopt the smallest interval solely because aggregate energy is nearer measured.",
        soc_bins=binned,
        limitations=["No physical counterfactual was simulated; measured state is not a future DFN state.",
            "Power/current cap interactions depend on voltage/SOC mapping and prior polarization; this proxy cannot attribute dynamic DFN losses exactly.",
            "No brake pedal, friction allocation, road grade or wind ground truth was available to identify an OEM regen map.",
            "Cooling proxy retains preexisting thermal coefficients previously fit through6162 s; this task does not refit them.",
            "100 ms positive/negative integration differs from netted one-second commands near sign crossings.",
            "Do not apply diagnostic guard bypass to production or claim it is safe."])
    dump(OUT/"assessment.json",result)
    proposal=dict(status="engineering_proposal_not_implemented",training_data_scope="Highway15C original0<=t<6000 s only",
        numerical_parameters_fitted=False,
        recommendation="Replace proportional voltage headroom current multiplier by trial-step cell-terminal-voltage feasibility with rollback and bounded current search; retain hard current limits and native4.2V DFN events.",
        forbidden_shortcuts=["Do not raise cell upper voltage above4.2V to reduce validation error.","Do not fit regen efficiency above1 or negative auxiliary power.","Do not use post6000s or new30C holdout error to choose parameters."],
        unvalidated_rules_remaining=["SOC95..100 taper","temperature-by-SOC factor grid","pack_max_charge300A","motor110kW is a TRAIN observed-demand rounded lower-bound, not OEM acceptance limit"],
        source_urls=["https://uploads.vw-mms.de/system/production/files/vwn/016/185/file/a22d2c891d2a3fb4edb2510a8cb63b4aef305cb0/The_new_ID_3_-_International_Media_Drive.pdf?1595402445=",
            "https://docs.pybamm.org/en/pybamm-v26.10.0.0/source/examples/notebooks/simulations_and_experiments/custom-experiments.html"],
        safety="A 4.2V full-cell constraint is necessary but does not identify E78 plating-safe charging; anode-potential limits cannot be claimed quantitative without validated electrode priors.")
    dump(OUT/"regen_policy_proposal.json",proposal)
    dump(OUT/"primary_source_review.json", dict(reviewed_at="2026-11-04", sources=[
        dict(url=proposal["source_urls"][0],origin="Volkswagen AG official July2020 ID.3 media document",
             supported_fact="ID.3 uses coasting inD and generator braking inB/with brake pedal; motor-only deceleration reaches about0.3g.",
             unsupported_inference="Does not identify this car's300A limit,110kW cap, SOC95..100 taper, temperature-current map or0.15V voltage multiplier."),
        dict(url=proposal["source_urls"][1],origin="Official PyBaMM v26.10 DFN custom-experiment documentation",
             supported_fact="DFN can use a cell-voltage termination and separate anode-potential termination; the documented example combines4.2V with an anode potential margin.",
             unsupported_inference="Chen2020 example is not E78 OEM plating-safe numeric calibration; no universal admissible E78 current follows."),
        dict(url="https://mediatum.ub.tum.de/1656314",origin="Author's2022 component-to-vehicle measurement archive",
             supported_fact="Source catalogue for the exact Highway15deg file; source URL and SHA are stored beside the raw file.",
             unsupported_inference="Highway2022 CAN trace is not the separate2025 UDS field dataset; its sensor timing cannot be assumed from that other dataset's channel catalogue."),
        dict(url="https://doi.org/10.1149/1945-7111/ac4e11",origin="Gunter and Wassiliadis2022 original E78 teardown paper",
             supported_fact="An actual78Ah ID.3 cell was characterized; anode charge acceptance can be limiting.",
             unsupported_inference="The explicitly searchable4.2V occurrence in this paper is a cathode half-cell test boundary. Do not cite that occurrence as a verified OEM full-cell charge limit.")],
        recommendations_korean=["0.15V 선형 감산을 숫자만 좁혀 맞추지 말고, 시험 적분한 모든 DFN 셀 전압의 상한을 만족하는 전류를 찾고 실패 시 상태를 되돌릴 것.",
            "온도맵과 SOC taper는 별도 미검증 정책으로 계속 표시하고 저온에서 회생을 임의로 늘리지 말 것.",
            "회생 가드를 고쳐도 차량 수요식 자체의 회생 부족은 남으므로 경사나 효율을 꾸며서 없애지 말 것.",
            "출력1초와 내부 주행 입력 해상도는 구별하되, 더 작은 적분 간격을 오차가 줄어든다는 이유만으로 선택하지 말 것."]))
    print(json.dumps({"output":str(OUT),"measured":measured_energy,"counterfactuals":cf,
        "shapley_losses_kwh":contribution,"conflicts":result["permission_conflicts"],"soc_bins":binned},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
