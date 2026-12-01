"""TRAIN-only demand candidate with the paper's measured road load.

1970 kg and factor 1.03 restore the paper's energy-analysis assumptions;
they are not a claim that Highway_15deg's dynamometer inertia is documented.
No production artifact is modified and no held-out measurement is read.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/dfn_paper_load_20261104/train"
PREVIOUS = ROOT / "calibration/dfn_vehicle_load.json"
MASS = 1970.0
ROTATION = 1.03
F0, F1, F2 = 121.7, 4.62 / 3.6, .275 / 3.6**2
MODELS = ["constant_efficiency", "speed_dependent_motor_loss", "low_speed_regen_blend"]
# Same bounds as the previous declared model family. Efficiencies are <= 1.
BOUNDS = {"drivetrain_efficiency": [.75, .99], "regen_efficiency": [.5, .98],
          "auxiliary_offset_w": [0., 1500.], "motor_loss_w_at_100kph": [0., 2000.],
          "regen_full_efficiency_speed_kph": [5., 30.]}
PAPER_URL = ("https://www.hub-edrive.de/fileadmin/media/Publikation/"
             "Quantifying_the_state_of_the_art_of_electric_powertrains_in_battery_electric_vehicles__"
             "Range__efficiency__and_lifetime_from_component_to_system_level_of_the_Volkswagen_ID.3.pdf")


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keys_for(index):
    return list(BOUNDS)[:3] + (["motor_loss_w_at_100kph"] if index > 0 else []) + (
        ["regen_full_efficiency_speed_kph"] if index > 1 else [])


def predict(t, p, index, cap):
    drive, regen, residual = p[:3]
    wheel = ROTATION * t["kinetic"] + t["road"]
    loss = p[3] * (t["speed"] / 100)**2 if index > 0 else 0.
    blend = np.minimum(t["speed"] / p[4], 1.) if index > 1 else 1.
    traction = np.where(wheel >= 0, wheel / drive, np.maximum(wheel * regen * blend, -cap))
    return traction + t["aux"] + residual + loss + t["cooling"]


def fit(t, mask, index, cap, start=None):
    keys = keys_for(index)
    x0 = [.94, .88, 300.] + ([100.] if index > 0 else []) + ([15.] if index > 1 else [])
    if start is not None:
        x0 = start
    result = least_squares(lambda p: (predict(t, p, index, cap)[mask] - t["target"][mask]) / 1000,
                           x0, bounds=([BOUNDS[k][0] for k in keys], [BOUNDS[k][1] for k in keys]),
                           loss="soft_l1", f_scale=1., max_nfev=100)
    return result, keys


def previous_prediction(t, previous):
    # Reconstruct the released model using the same measured interval means.
    v = t["speed"] / 3.6
    old_kinetic = t["kinetic"] * previous["mass_kg"] / MASS
    old_road = (previous["road_load_f0_n"] + previous["road_load_f1_n_per_kph"] * t["speed"] +
                previous["road_load_f2_n_per_kph2"] * t["speed"]**2) * v
    wheel = previous["effective_mass_factor"] * old_kinetic + old_road
    full_speed = previous["regen_full_efficiency_speed_kph"]
    blend = np.minimum(t["speed"] / full_speed, 1.) if full_speed else 1.
    return (np.where(wheel >= 0, wheel / previous["drivetrain_efficiency"],
                     np.maximum(wheel * previous["regen_efficiency"] * blend, -1000 * previous["max_regen_kw"]))
            + t["aux"] + previous["auxiliary_offset_w"] + t["cooling"]
            + previous["motor_loss_w_at_100kph"] * (t["speed"] / 100)**2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "candidate.json").exists():
        raise FileExistsError("Frozen candidate exists; do not overwrite a candidate after independent validation")
    spec = importlib.util.spec_from_file_location("original_train_preparation", ROOT / "tools/calibrate_dfn_vehicle_load.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.OUT = OUT
    # This preparation reads only the first 60000 original 100 ms samples.
    # Its full-file hash is provenance, not measurement input to fitting.
    terms, fit_mask, dev_mask, full_mask, proof, aux_audit = original.prepare()
    old_term_kinetic = terms["kinetic"].copy()
    terms["kinetic"] *= MASS / 1820.
    terms["road"] = (F0 + F1 * terms["speed"] + F2 * terms["speed"]**2) * terms["speed"] / 3.6
    proof.update(parameter_bounds=BOUNDS, models_declared=MODELS, model_family_changed_only_by_fixed_paper_basis=True,
        frozen_road_load=dict(mass_kg=MASS, effective_mass_factor=ROTATION, f0_n=F0,
                             f1_n_per_kph=F1, f2_n_per_kph2=F2, grade_pct=0),
        paper_reference=dict(url=PAPER_URL, doi="10.1016/j.etran.2022.100167",
            unloaded_mass="p3 section2.1: unloaded measured mass1820kg",
            road_load="p6 section2.4.6 Eq2: measured coast-down F=121.7+4.62*v_mps+0.275*v_mps^2",
            loaded_inertia="p15 section4.6 after Eq9:150kg occupants and1.03 rotational factor are energy-analysis assumptions",
            critical_qualification="1970kg and1.03 restore paper analysis assumptions; actual Highway dynamometer inertia/payload is not independently established",
            appendix_c_excluded="AppendixC54.1/3.48/0.295 is imposed dyno resistance after subtracting vehicle resistance, not total wheel resistance"),
        same_original_train_rows_as_previous=True, selected_using_heldout=False,
        battery_voltage_soc_or_aging_fitted=False,
        optimizer=dict(method="bounded robust soft-L1 least squares", f_scale_kw=1., max_nfev=100),
        bounds_policy="Same .75..99/.5..98 efficiency bounds as previous; mass/rotation/road load no longer fitted",
        code_sha256=sha(Path(__file__)))
    dump(OUT / "sourcesplitproof.json", proof)  # Protocol recorded before any candidate fitting.
    pd.DataFrame(terms).to_csv(OUT / "train_interval_terms.csv", index=False)
    cap_fit = original.cap_from(terms, fit_mask)
    entries = []
    for index, name in enumerate(MODELS):
        result, keys = fit(terms, fit_mask, index, cap_fit)
        pred = predict(terms, result.x, index, cap_fit)
        entries.append(dict(model=name, index=index, parameters=dict(zip(keys, map(float, result.x))),
            fit=original.stats(pred[fit_mask], terms["target"][fit_mask]),
            development=original.stats(pred[dev_mask], terms["target"][dev_mask]),
            success=bool(result.success), nfev=int(result.nfev), cap_fit_kw=cap_fit / 1000))
    chosen = 0
    for index in range(1, len(MODELS)):
        if entries[index]["development"]["rmse_w"] <= .98 * entries[chosen]["development"]["rmse_w"]:
            chosen = index
    cap_full = original.cap_from(terms, full_mask)
    result, keys = fit(terms, full_mask, chosen, cap_full, list(entries[chosen]["parameters"].values()))
    params = dict(zip(keys, map(float, result.x)))
    pred = predict(terms, result.x, chosen, cap_full)
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    prev = previous_prediction(terms, previous)
    # A no-refit diagnostic separates the direct physics-basis change from refit.
    carry = [previous["drivetrain_efficiency"], previous["regen_efficiency"], previous["auxiliary_offset_w"]]
    unchanged_coeff_new_basis = predict(terms, carry, 0, previous["max_regen_kw"] * 1000)
    assessment = dict(protocol=proof, candidate_models=entries, selected_index=chosen, selected_model=MODELS[chosen],
        complexity_rule="At least2% development RMSE improvement required for added complexity",
        final_refit_parameters=params, final_refit_regen_cap_kw=cap_full / 1000,
        final_train=original.stats(pred[full_mask], terms["target"][full_mask]),
        previous_frozen_model_fit=original.stats(prev[fit_mask], terms["target"][fit_mask]),
        previous_frozen_model_development=original.stats(prev[dev_mask], terms["target"][dev_mask]),
        previous_frozen_model_full_train=original.stats(prev[full_mask], terms["target"][full_mask]),
        paper_basis_without_refit_development=original.stats(unchanged_coeff_new_basis[dev_mask], terms["target"][dev_mask]),
        previous_artifact_sha256=sha(PREVIOUS), holdout_read=False, holdout_evaluated=False,
        final_success=bool(result.success), final_nfev=int(result.nfev),
        bound_hits=[k for k, value in params.items() if min(abs(value - BOUNDS[k][0]), abs(value - BOUNDS[k][1])) < 1.e-4],
        kinetic_rescale_max_error_w=float(abs(terms["kinetic"] - old_term_kinetic * MASS / 1820).max()),
        auxiliary_audit=aux_audit)
    for scope in ("final_train", "previous_frozen_model_full_train"):
        record = assessment[scope]
        record["discharge_energy_error_pct"] = 100 * (record["predicted_discharge_kwh"] / record["measured_discharge_kwh"] - 1)
        record["regen_energy_error_pct"] = 100 * (record["predicted_regen_kwh"] / record["measured_regen_kwh"] - 1)
    artifact = dict(schema_version=1, status="candidate_frozen_for_independent_validation", accepted=False,
        model_id="id3_interval_power_v1", selected_model=MODELS[chosen], mass_kg=MASS, effective_mass_factor=ROTATION,
        road_load_f0_n=F0, road_load_f1_n_per_kph=F1, road_load_f2_n_per_kph2=F2,
        drivetrain_efficiency=params["drivetrain_efficiency"], regen_efficiency=params["regen_efficiency"],
        auxiliary_offset_w=params["auxiliary_offset_w"], max_regen_kw=cap_full / 1000,
        motor_loss_w_at_100kph=params.get("motor_loss_w_at_100kph", 0.),
        regen_full_efficiency_speed_kph=params.get("regen_full_efficiency_speed_kph", 0.),
        default_measured_component_auxiliary_w=300., auxiliary_default_w=300 + params["auxiliary_offset_w"],
        source_sha256=proof["source_sha256"], source_fit_limit_s=6000, selection_fit_end_s=4000,
        selection_development_end_s=6000, source_split_proof=str((OUT / "sourcesplitproof.json").relative_to(ROOT)),
        equation="wheel=1.03*deltaKE(1970kg)/dt+paperRoad(vmean); wheel>=0:wheel/etaD, else:max(wheel*etaR*blend,-cap); add measuredAux+residual+motorLoss+cooling once",
        mass_scope=proof["paper_reference"]["critical_qualification"],
        road_load_scope="Direct paper coast-down measurement, Eq2, converted from m/s to kph coefficients exactly",
        cooling_electric_policy="Same explicit measured-temperature-conditioned proxy, added once; not measured cooling power",
        measured_auxiliary_profile="Original interval-mean measured HVaux only; residual added once by caller",
        default_auxiliary_scope="300W TRAIN median at15C/HVAC off; not an all-weather HVAC model",
        limitations=["1970kg and1.03 are documented energy-analysis assumptions, not independently verified actual test inertia",
            "Measured trace is a chassis-dynamometer replay, not an outdoor road with unobserved grade; mapping these coefficients to other user scenarios does not identify wind, road grade or payload",
            "Effective regeneration efficiency includes control/braking and CAN timing effects, not intrinsic motor efficiency",
            "Speed-squared loss is an effective demand term, not independently measured motor loss; chronological fit reaches its2000W bound even though final refit does not",
            "Measured HVaux component boundary is unverified; residual must not be added twice",
            "Explicit cooling proxy uses measured TRAIN temperature; production DFN thermal feedback differs",
            "Fixed thermal prior previously used0..6162s and charging data; no new thermal fitting or heldout demand fitting here",
            "110kW cap is rounded observed TRAIN recuperation, not OEM rated maximum",
            "Battery voltage, SOC, capacity, OCV and aging coefficients are unchanged",
            "New final independent holdout must judge this frozen candidate; TRAIN fit is not validation"])
    artifact["vehicle_overrides"] = {key: artifact[key] for key in (
        "mass_kg", "road_load_f0_n", "road_load_f1_n_per_kph", "road_load_f2_n_per_kph2",
        "drivetrain_efficiency", "regen_efficiency", "max_regen_kw", "auxiliary_offset_w")}
    non_drive = json.loads((ROOT / "calibration/id3_realistic_vehicle.json").read_text(encoding="utf-8"))["vehicle_overrides"]["auxiliary_power_w"]
    artifact["vehicle_overrides"].update(auxiliary_power_w=artifact["auxiliary_default_w"], power_model=dict(
        model_id=artifact["model_id"], effective_mass_factor=ROTATION,
        regen_full_efficiency_speed_kph=artifact["regen_full_efficiency_speed_kph"],
        motor_loss_w_at_100kph=artifact["motor_loss_w_at_100kph"], non_drive_auxiliary_power_w=non_drive))
    dump(OUT / "candidate.json", artifact)
    candidate_hash = sha(OUT / "candidate.json")
    assessment["candidate_sha256"] = candidate_hash
    dump(OUT / "assessment.json", assessment)
    dump(OUT / "candidate_freeze.json", dict(candidate_sha256=candidate_hash, source_sha256=proof["source_sha256"],
        generator_sha256=sha(Path(__file__)), holdout_read_before_freeze=False,
        production_files_modified=False, frozen_model=artifact["vehicle_overrides"]))
    pd.DataFrame(dict(timestamp_s=terms["t"], measured_mean_pack_power_w=terms["target"],
        previous_frozen_model_power_w=prev, paper_basis_same_coefficients_power_w=unchanged_coeff_new_basis,
        candidate_final_train_power_w=pred, paper_wheel_power_w=ROTATION * terms["kinetic"] + terms["road"],
        measured_aux_w=terms["aux"], explicit_cooling_proxy_w=terms["cooling"], speed_kph=terms["speed"],
        scope=np.where(fit_mask, "fit", np.where(dev_mask, "development", "excluded_boundary"))
    )).to_csv(OUT / "train_power_comparison.csv", index=False)
    rows = "".join(f"<tr><td>{e['model']}</td><td>{e['fit']['rmse_w']/1000:.3f}</td>"
        f"<td>{e['development']['rmse_w']/1000:.3f}</td><td>{e['development']['net_energy_error_pct']:+.2f}%</td></tr>" for e in entries)
    (OUT / "report.html").write_text(f'''<!doctype html><meta charset="utf-8"><title>논문 기준 차량부하 TRAIN 후보</title>
<style>body{{font:16px/1.7 Arial,sans-serif;max-width:1100px;margin:30px auto}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:9px}}</style>
<h1>원논문 물리 기준을 반영한 TRAIN 후보</h1>
<p>도로저항은 논문 p6의 실측 coast-down 식입니다. 질량1970kg(무적재1820+탑승자150), 회전관성1.03은 p15 에너지 분석 가정을 복원한 값입니다. 실제 로그의 시험장비 관성 설정까지 확인됐다는 뜻은 아닙니다.</p>
<p>0~4000초로 효율·비음수 보조부하만 맞추고4000~6000초로 단순성을 선택했습니다. 새 독립 검증 데이터는 읽지 않았습니다. 전압·SOC·노화 계수는 바꾸지 않았습니다.</p>
<table><tr><th>후보</th><th>TRAIN RMSE kW</th><th>DEV RMSE kW</th><th>DEV 순에너지 오차</th></tr>{rows}</table>
<p>선택: {MODELS[chosen]}. 최종0~6000초 재적합: 구동효율 {params['drivetrain_efficiency']:.6f}, 회생 유효효율 {params['regen_efficiency']:.6f}, 보조부하 잔차 {params['auxiliary_offset_w']:.2f}W. 상한·하한 접촉: {assessment['bound_hits']}.</p>
<p>최종 TRAIN 회생전력량 {assessment['final_train']['measured_regen_kwh']:.4f} → {assessment['final_train']['predicted_regen_kwh']:.4f}kWh. 이는 실차 검증이 아니라 학습 범위 재적합 결과입니다.</p>
<p>냉각은 기존 측정 온도 조건부 추정이며 실제 측정 냉각 전력이 아닙니다. 기존 열 사전계수는 과거6162초까지 사용한 자료 기반입니다. 보조전력과 냉각은 각각 한 번만 더했지만 구성요소 경계는 불확실합니다.</p>
<p>후보SHA256: {candidate_hash}</p><p><a href="assessment.json">수치</a> · <a href="candidate.json">후보</a> · <a href="sourcesplitproof.json">분리와 원문 근거</a></p>''', encoding="utf-8")
    print(json.dumps(dict(candidate_sha256=candidate_hash, selected_model=MODELS[chosen], parameters=params,
        selected_fit=entries[chosen]["fit"], selected_development=entries[chosen]["development"],
        previous_development=assessment["previous_frozen_model_development"],
        final_train=assessment["final_train"], bounds=assessment["bound_hits"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
