"""All photo requirements -> public CSVs; internal plant states -> private/."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pybamm
from .report import write_report
from .impact import battery_impact,METRICS


# Base photo/OBD fields are required for both ordinary and cycling runs.
# Cycle bookkeeping is conditional and must not expand the ordinary contract.
CYCLE_SIGNALS = {
    "interval_s":("s","해당 행 전류를 유지한 직전 계산 구간 길이; 사이클 초기 표본은 0초"),
    "cycle_id":("id","저장 배터리의 충방전 시도 번호; 0은 초기 정렬, 완료 여부는 cycle_summary.csv 확인"),
    "cycle_stage":("enum","conditioning/discharge/rest_after_discharge/charge/rest_after_charge"),
}

BASE_SIGNALS = {
    "timestamp_s": ("s", "시뮬레이션 시작 후 경과 시간"),
    "scenario_id": ("id", "주행·충전 시나리오 ID"),
    "origin_pack_id": ("id", "원본 가상 팩 ID; 학습/시험 그룹 분리 기준"),
    "phase": ("name", "운전 구간 이름"),
    "mode": ("enum", "drive/rest/charge"),
    "pack_voltage_v": ("V", "버스 저항 전압 강하를 포함한 팩 단자 전압"),
    "pack_current_a": ("A", "팩 전류; 방전 +, 충전/회생 -"),
    "pack_power_kw": ("kW", "팩 전압 × 팩 전류; 방전 +"),
    "soc_bms_pct": ("%", "초기 추정값과 전류 적분에 의한 BMS SOC"),
    "soc_display_pct": ("%", "상하 여유 구간 매핑과 지연 필터를 적용한 표시 SOC"),
    "battery_temp_max_c": ("degC", "모듈 온도 센서 중 최고 온도"),
    "battery_temp_min_c": ("degC", "모듈 온도 센서 중 최저 온도"),
    "cell_voltage_max_v": ("V", "시리즈 전압 측정 그룹 중 최고 전압"),
    "cell_voltage_min_v": ("V", "시리즈 전압 측정 그룹 중 최저 전압"),
    "cell_voltage_max_id": ("1-based group id", "최고 전압 그룹 번호; 동률은 첫 번호"),
    "cell_voltage_min_id": ("1-based group id", "최저 전압 그룹 번호; 동률은 첫 번호"),
    "soh_bms_pct": ("%", "초기 진단 SOH 추정값 유지; 온라인 재추정 미구현"),
    "cumulative_charge_ah": ("Ah", "세션 시작부터 누적된 충전 전하량; 회생 포함"),
    "cumulative_discharge_ah": ("Ah", "세션 시작부터 누적된 방전 전하량"),
    "cumulative_charge_kwh": ("kWh", "팩 단자에서 누적된 충전 에너지; 회생 포함"),
    "cumulative_discharge_kwh": ("kWh", "팩 단자에서 누적된 방전 에너지"),
    "charger_connected": ("0/1", "외부 충전기 연결 여부"),
    "is_charging": ("0/1", "외부 충전기 연결 상태에서 실제로 배터리를 충전 중"),
    "charge_type": ("enum", "none/AC/DC"),
    "charge_category": ("enum", "none/slow_ac/fast_dc; 본 예제에서 정한 충전기 분류"),
    "is_regenerating": ("0/1", "주행 중 음의 팩 전류가 흐르는지"),
    "speed_kph": ("km/h", "주행 프로파일의 구간 종료 속도"),
    "odometer_km": ("km", "초기 주행거리 + 속도의 사다리꼴 적분"),
    "ambient_temperature_c": ("degC", "외기온/수동 열전달 경계 온도"),
    "requested_pack_power_kw": ("kW", "구동/충전/보조부하에서 요청한 배터리 전력"),
    "friction_brake_power_kw": ("kW", "회생으로 받지 못해 마찰제동으로 처리하는 기계적 전력"),
    "power_limited": ("0/1", "회생/충전 요청이 전류·SOC·전압 제한으로 줄어들었는지"),
}


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def physical_cell_vit(result):
    """Stream independent representative diagnostics with explicit weights.

    The historical filename is retained privately, but a row is not a newly
    observed physical cell. Physical-to-state expansion is a separate mapping.
    """
    from .backend import is_m50t
    if not is_m50t(result["config"]):
        raise ValueError("Only M50T representative diagnostics are supported")
    b=result["config"]["battery"]
    parameters=result["cell_parameters"]
    for row,values in zip(result["observations"],result["cell_samples"],strict=True):
        if len(values)!=len(parameters):
            raise ValueError("M50T representative samples and parameter mapping disagree")
        for index,((voltage,current,temperature,_),mapping) in enumerate(zip(values,parameters,strict=True)):
            parallel=mapping["parallel_multiplicity"]
            series=mapping["series_multiplicity"]
            represented=mapping["represented_physical_cells"]
            if (type(parallel) is not int or parallel<1 or type(series) is not int or series<1
                    or represented!=parallel*series):
                raise ValueError("M50T representative mapping has inconsistent physical-cell weights")
            series_ids=mapping.get("physical_series_group_ids")
            if series_ids is None and series==1:
                series_ids=[mapping["series_group"]]
            if not isinstance(series_ids,list) or len(series_ids)!=series or len(set(series_ids))!=series:
                raise ValueError("M50T representative diagnostics require explicit physical series membership")
            yield dict(timestamp_s=row["timestamp_s"],scenario_id=row["scenario_id"],
                **({key:row[key] for key in ("cycle_id","cycle_stage","interval_s")} if "cycle_id" in row else {}),
                origin_pack_id=row["origin_pack_id"],
                origin_cell_id=f"{row['origin_pack_id']}_representative_{index+1:04d}",
                representative_id=index+1, independent_engine_id=mapping["independent_engine_id"],
                module_id=mapping["module_id"], series_group_id=mapping.get("source_physical_series_group_id",mapping["series_group"]),
                physical_series_group_ids=json.dumps(series_ids,separators=(",",":")),
                parallel_representative_id=mapping["parallel_branch"],
                state_basis="weighted_series_parallel_representative_not_independent_physical_cell",
                voltage_v=float(voltage),current_a=float(current),temperature_c=float(temperature),
                current_basis="per_represented_cell; group_current_equals_current_times_parallel_multiplicity",
                parallel_group_current_a=float(current)*parallel,
                current_source=result.get("dfn_provenance",{}).get("parallel_coupling","DFN_weighted_parallel_solution"),
                parallel_multiplicity=parallel, series_multiplicity=series,
                represented_physical_cells=represented,
                represented_series_groups=series,parallel_cells_per_group=b["parallel_cells"])


def export_run(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    team = output / "team_data"
    rows, c = result["observations"], result["config"]
    is_dfn=c["battery"]["model"]=="DFN"
    from .backend import is_m50t
    m50t = is_m50t(c)
    if not m50t or not is_dfn:
        raise ValueError("Only M50T research exports are supported; legacy battery runs are not relabelled")
    write_csv(team / "obd_timeseries.csv", rows)
    dictionary = []
    for column in rows[0]:
        if column in BASE_SIGNALS:
            unit, description = BASE_SIGNALS[column]
        elif c.get("cycling") and column in CYCLE_SIGNALS:
            unit, description = CYCLE_SIGNALS[column]
        elif column.startswith("module_"):
            unit, description = "degC", ("물리 셀 온도의 모듈 평균" if result.get("cell_samples") else "모듈 대표 셀의 온도 센서 값")
        elif column.startswith("cell_"):
            unit, description = "V", (f"동일 {c['battery']['parallel_cells']}P 단자전압을 공유하는 직렬 그룹 전압" if result.get("cell_samples") else "시리즈 그룹 전압; 모듈 내 동일 셀 가정")
        else:
            raise RuntimeError(f"Missing signal description: {column}")
        dictionary.append({"column": column, "unit": unit, "description": description})
    if result.get("lifetime"):
        for entry in dictionary:
            if entry["column"]=="soh_bms_pct" and not m50t:
                entry["description"]="측정 전압·전류·온도와 독립 휴지 OCV 두 지점으로 추정한 용량 SOH; 유효성은 soh_estimation.csv 확인"
            elif entry["column"]=="timestamp_s":
                entry["description"]="같은 저장 배터리의 최초 실행부터 누적된 시뮬레이션 시간"
            elif entry["column"].startswith("cumulative_"):
                entry["description"]=entry["description"].replace("세션 시작부터","저장 배터리의 최초 실행부터")
    write_csv(team / "signal_dictionary.csv", dictionary)
    vit = []
    nseries = c["battery"]["series_groups"] // c["battery"]["modules"]
    for row in ([] if result.get("cell_samples") else rows):
        for module in range(1, c["battery"]["modules"]+1):
            first_group = (module-1)*nseries+1
            vit.append({
                "timestamp_s": row["timestamp_s"], "scenario_id": row["scenario_id"],
                "origin_pack_id": row["origin_pack_id"],
                "origin_cell_id": f"{row['origin_pack_id']}_module_{module:02d}_representative",
                "module_id": module, "voltage_v": row[f"cell_{first_group:03d}_voltage_v"],
                "current_a": row["pack_current_a"]/c["battery"]["parallel_cells"],
                "temperature_c": row[f"module_{module:02d}_temperature_c"],
                "current_source": "pack_current_div_Np_equal_share",
                "represented_series_groups": nseries,
                "parallel_cells_per_group": c["battery"]["parallel_cells"],
            })
    if result.get("cell_samples"):
        cells=physical_cell_vit(result)
        first=next(cells)
        from itertools import chain
        write_csv(team/"cell_vit.csv",chain([first],cells),list(first))
        write_json(output/"private/cell_parameters.json",result["cell_parameters"])
        soc_fields=["timestamp_s"]+[f"representative_{i+1:04d}_soc_pct" for i in range(len(result["cell_samples"][0]))]
        write_csv(output/"private/cell_soc.csv",(
            dict(zip(soc_fields,[r["timestamp_s"]]+[float(x[3]) for x in values]))
            for r,values in zip(rows,result["cell_samples"])),soc_fields)
        write_csv(team/"thermal_energy.csv",result["thermal_events"]) if result["thermal_events"] else None
    else:
        write_csv(team / "cell_vit.csv", vit)
    if result.get("driving_schedule"):
        write_csv(team/"driving_schedule.csv",result["driving_schedule"])
    if result.get("power_control_events"):
        write_csv(team/"power_control.csv",result["power_control_events"])
    if result.get("regen_limit_events"):
        write_csv(team/"regen_limits.csv",result["regen_limit_events"])
    if result.get("drive_events"):
        write_csv(team/"drive_events.csv",result["drive_events"])
        impact=battery_impact(result)
        write_csv(team/"battery_impact.csv",[
            dict(metric=k,label=label,value=impact[k],unit=unit,interpretation=note)
            for k,label,unit,note in METRICS])
    if result.get("lifetime"):
        from .history import PUBLIC_SUMMARY_FIELDS
        history_rows=[]
        for item in result.get("lifetime_history",[]):
            record={k:v for k,v in item.items() if k!="summary"}
            record.update({k:v for k,v in item["summary"].items() if k in PUBLIC_SUMMARY_FIELDS})
            record["origin_pack_id"]=result["lifetime"]["origin_pack_id"]
            history_rows.append(record)
        if history_rows:
            fields=list(dict.fromkeys(key for row in history_rows for key in row))
            write_csv(team/"lifetime_history.csv",history_rows,fields)
        if result.get("soh_records"):
            write_csv(team/"soh_estimation.csv",result["soh_records"])
        write_json(output/"private/final_checkpoint.json",result["final_checkpoint"])
        write_json(output/"private/aging_truth.json",result["aging_truth"])
        contract={
            "schema_version":1,"role":"synthetic_EV_observation_generator_and_test_plant",
            "independence_limit":"Shared DFN priors or calibration data with a twin do not constitute independent real-vehicle validation.",
            "chemistry":"LG_M50T_NMC811_graphite_SiOx","cell_capacity_new_ah":result["nominal_cell_capacity_ah"],
            "pack_configuration":{"series":c["battery"]["series_groups"],"parallel":c["battery"]["parallel_cells"]},
            "time_basis":"absolute_seconds_since_this_saved_battery_started",
            "current_sign":"positive_discharge_negative_charge_or_regeneration",
            "public_efc":{"definition":"cumulative_observed_discharge_Ah / fixed_new_pack_Ah",
                          "fixed_new_pack_ah":result["nominal_pack_capacity_ah"]},
            "aging_internal_exposure":"source-specific conditioned charge+discharge Ah/(2*source fresh reference Ah); see M50T metadata",
            "bms_soh":"unvalidated_initial_prior_only; hidden retention is never substituted",
            "private_truth":"model capacity/resistance and checkpoint; never predictor inputs",
            "rul_label":{"available":False,"right_censored":True,
                         "reason":"No independently verified EOL at the observation cutoff; do not fabricate remaining life"},
            "evaluation_group":"origin_pack_id; all continuations and clones stay in one split",
            "transfer_compatibility":{"Stanford_LFP_1p1Ah":"not directly compatible; requires retraining and independent validation",
                                      "LG_M50_OKane2022":"different cell and model; no direct current/capacity/RUL substitution"},
            "fusion_requirements":["same chemistry and battery identity","same observation cutoff",
                                   "same EOL definition","same RUL unit and future usage assumptions"],
            "frontend_role":"offline driver guidance and analysis; no command to a real BMS",
            "event_timestamp_basis":"absolute_seconds_since_this_saved_battery_started"}
        write_json(team/"model_contract.json",contract)
    write_csv(output / "private" / "plant_states.csv", result["private_truth"])
    write_json(output / "private" / "module_parameters.json", result["module_parameters"])
    write_json(output / "config_snapshot.json", c)
    profiles = {}
    for profile in result.get("generated_profiles",[]):
        target=output/"reproducibility"/profile["name"]
        write_csv(target,profile["rows"])
        profiles[target.name]=hashlib.sha256(target.read_bytes()).hexdigest()
    for i, filename in enumerate(result["profile_paths"], 1):
        source = Path(filename)
        target = output / "reproducibility" / f"profile_{i:02d}_{source.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = source.read_bytes()
        target.write_bytes(payload)
        profiles[target.name] = hashlib.sha256(payload).hexdigest()
    manifest = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "synthetic_pybamm_ev_plant", "pybamm_version": pybamm.__version__,
        "status": result["status"], "stop_reason": result["stop_reason"],
        "duration_s": result["duration_s"], "requested_duration_s": result["requested_duration_s"],
        "observation_rows": len(rows), "columns": len(rows[0]),
        "battery_soc": {
            "initial_bms_pct": rows[0]["soc_bms_pct"],
            "final_bms_pct": rows[-1]["soc_bms_pct"],
            "source": "simulated BMS SOC; same values as obd_timeseries.csv"},
        "parameter_set": c["battery"]["parameter_set"], "chemistry": "LG_M50T_NMC811_graphite_SiOx",
        "series_voltage_groups": c["battery"]["series_groups"],
        "parallel_cells": c["battery"]["parallel_cells"], "modules": c["battery"]["modules"],
        "physical_cell_count": c["battery"]["series_groups"]*c["battery"]["parallel_cells"],
        "independent_pybamm_models": c["battery"]["modules"],
        "nominal_cell_capacity_ah": result["nominal_cell_capacity_ah"],
        "nominal_pack_capacity_ah": result["nominal_pack_capacity_ah"],
        "current_sign": "positive_discharge_negative_charge_or_regeneration",
        "counter_origin": "session_start; initial odometer is configurable",
        "profile_sha256": profiles,
        "battery_impact":battery_impact(result),
        "impact_interpretation":"Short-term state and exposure only; not SOH loss, damage percentage or RUL.",
        "sampling_policy":"Per-phase maximum time interval; custom route adds exact acceleration/braking boundaries.",
        "driving_event_summary":result.get("driving_event_summary",{}),
        "driving_provenance":result.get("driving_provenance",[]),
        "assumptions": [],
    }
    if any("drive_plan" in p for p in c["phases"]):
        from .config import ROOT
        source=ROOT/"calibration/driving_dynamics.json"
        target=output/"reproducibility/driving_dynamics.json"
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source.read_bytes())
        manifest["driving_dynamics_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
        manifest["assumptions"].extend([
            "Custom routes are synthetic, distance-exact stop-to-stop segments using empirical TRAIN acceleration quantiles.",
            "Requested top speed, stops and distance are held; time follows from acceleration, braking and planned power.",
            "Per-phase parked electrical load is a user assumption, not calibrated key-off vehicle consumption."
        ])
    if result.get("driving_provenance"):
        from .config import ROOT
        for name in ("drive_catalog.json","driving_dynamics.json"):
            source=ROOT/"calibration"/name
            target=output/"reproducibility"/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(source.read_bytes())
            manifest[name.replace(".json","")+"_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
        write_json(team/"driving_provenance.json",result["driving_provenance"])
        manifest.setdefault("provenance",{})["operating_inputs"]="Synthetic TRAIN-pattern recombination with controlled added maneuvers; not raw road replay."
        manifest["assumptions"].extend([
            "Urban/highway ID1 classifications are heuristic; template source files/times are recorded.",
            "Observed speed anchors are normalized to the requested maximum and retimed to exact distance.",
            "Ordinary ramps are capped below hard-event thresholds; requested extra maneuvers are audited separately.",
            "A hard event is a continuous acceleration>=1.5m/s2 or acceleration<=-1.3m/s2 interval; these are simulator definitions.",
            "Early battery-limit stops may execute fewer hard events; actual counts are reported.",
            "Road grade is fixed to zero; no OEM road or full vehicle fidelity claim."
        ])
    if result.get("regen_charge_policy"):
        # Export the exact policy loaded at run start, including its provenance.
        policy=result["regen_charge_policy"]
        snapshot=output/"reproducibility"/("dfn_regen_charge_policy.json" if is_dfn else "regen_charge_policy.json")
        write_json(snapshot,policy)
        manifest["cold_regen_policy"]=policy
        manifest["regen_charge_policy_sha256"]=hashlib.sha256(snapshot.read_bytes()).hexdigest()
        manifest["regen_limit_records"]=len(result.get("regen_limit_events",[]))
        if is_dfn:
            manifest["dfn_regen_control"]=_dfn_regen_control_metadata(result,policy,snapshot,output)
    if is_dfn:
        _apply_dfn_metadata(result, manifest, output)
    if c.get("cycling"):
        manifest["cycling"]=c["cycling"]
        manifest["phase_terminations"]=result.get("phase_terminations",[])
        manifest["cycle_completed"]=result.get("cycle_completed",False)
        manifest["cycle_context"]=c.get("cycle_context",{})
        contract_path=team/"model_contract.json"
        if contract_path.exists():
            contract=json.loads(contract_path.read_text(encoding="utf-8"))
            contract.update(cycle_definition={
                "discharge_stop_mode":c["cycling"]["discharge_stop_mode"],
                "upper_bms_soc_pct":c["cycling"]["upper_soc_pct"],
                "lower_bms_soc_pct":c["cycling"]["lower_soc_pct"],
                "completion":"driving discharge, optional parking, recharge to upper SOC, optional post-charge rest",
                "endpoint_tolerance_pp":.05,
                "current_integration":"sum(current_a * interval_s)/3600; current is the held interval value at its right endpoint",
                "boundary_samples":"Each cycle preserves its own initial zero-interval sample, including equal-time boundaries",
                "conditioning_cycle_id":0,
                "attempt_id":"monotonic across saved battery; incomplete attempts keep their ID but are not completed cycles",
                "full_equivalent_cycle":"reported independently from count of partial protocol cycles",
                "feature_extraction":"not performed; team preprocessor groups observed V/I/T by cycle_id",
                "stanford_transfer":"Cycle definitions/chemistry differ; same input shape is not equivalence."})
            write_json(contract_path,contract)
    from .analysis import write_observation_analysis
    manifest["analysis"] = write_observation_analysis(team)
    write_json(output / "manifest.json", manifest)
    write_json(team / "metadata.json", manifest)
    write_report(output / "report.html", result, manifest)
    return output


def _dfn_regen_control_metadata(result,policy,snapshot,output):
    """Distinguish a declared trial constraint from actual interval evidence."""
    control=policy.get("drive_voltage_control")
    required=bool(control and control.get("method")=="DFN_trial_endpoint_ceiling")
    commands=[v for v in result.get("power_control_events",[]) if v.get("mode")=="drive"]
    protected=[v for v in commands if v.get("voltage_ceiling_v") is not None]
    return {
        "policy_id":policy["policy_id"],"snapshot":str(snapshot.relative_to(output)).replace("\\","/"),
        "sha256":hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "evidence_status":policy.get("evidence_status","unavailable"),
        "drive_soc_guard":policy.get("drive_soc_guard"),
        "drive_voltage_control":control,"trial_voltage_constraint_required":required,
        "voltage_factor_one_is_unconstrained_permission":False if required else "not_applicable",
        "drive_control_records":len(commands),"drive_trial_voltage_records":len(protected),
        "drive_charging_records_missing_trial_voltage_constraint":sum(
            v.get("requested_power_w",0)<0 and v.get("voltage_ceiling_v") is None for v in commands),
        "execution_evidence_scope":"Counts report logged commands; the policy declaration alone is not evidence that a physical trial was executed",
        "limitations":control.get("plating_scope") if control else "Historical proportional voltage-current guard; predictive trial constraint not declared",
        "external_charge_target_applies_to_drive_regen":False if policy.get("drive_soc_guard") else "unavailable"}


def _dfn_initialization_metadata(result,manifest,output):
    """Keep hidden initialization states private and publish derived quality only."""
    initialization=result.get("state_initialization")
    if not isinstance(initialization,dict):
        manifest["initialization_method"]="unavailable_in_this_run"
        return
    write_json(output/"private/state_initialization.json",initialization)
    manifest["initialization_method"]=initialization.get("method","unavailable_in_this_run")
    allowed=("first_anchor_timestamp_s","first_anchor_bms_soc_pct","past_input_start_s",
        "history_start_s","history_end_s","evaluation_start_s","eval_start_s","warmup_s",
        "history_horizon_s","past_signed_ah","signed_pack_ah","signed_ah_before_warmup",
        "signed_ah_during_warmup","latest_reported_bms_ignored_as_physical_soc",
        "latest_reported_bms_not_reinjected_as_physical_soc_when_history_exists",
        "measured_eval_voltage_not_fed_to_model","no_state_reset_after_warmup",
        "history_first_timestamp_s","observation_cutoff_s","warmup_start_s","warmup_end_s",
        "warmup_simulated_s","signed_history_ah","signed_polarization_window_ah",
        "physical_clock_offset_s","public_window_clock_start_s","clock_contract","counter_contract",
        "source_id","history_input_sha256","voltage_targets_used","future_observations_used",
        "quality_flags","provenance","source_sha256","initialization_scope","scope")
    public={k:initialization[k] for k in allowed if k in initialization}
    if isinstance(public.get("provenance"),dict):
        # A provenance object must not become an indirect route for hidden
        # seed arrays or a measurement voltage target into public metadata.
        public["provenance"]={k:v for k,v in public["provenance"].items() if k in (
            "source","source_url","source_sha256","source_path","data_scope",
            "future_inputs_used","measurement_inputs","method_reference")}
    if public:
        manifest["measurement_replay_initialization"]=public
    manifest["state_initialization_diagnostics"]="private/state_initialization.json; hidden cell states are not predictor inputs"


def _apply_dfn_metadata(result, manifest, output):
    """Validate the M50T physical-to-representative mapping and private scope."""
    from .backend import is_m50t
    if not is_m50t(result["config"]):
        raise ValueError("Legacy DFN export is unsupported; use the M50T research preset")
    info=result.get("dfn_provenance") or {}
    count=info.get("independently_solved_cells")
    if not isinstance(count,int) or count<1:
        raise ValueError("DFN export requires the actual independently solved cell count")
    mapping=result.get("dfn_cell_mapping", [])
    physical_count=manifest["physical_cell_count"]
    if (len(mapping)!=physical_count or
            {item.get("cell_id") for item in mapping}!=set(range(1,physical_count+1)) or
            len({item.get("independent_engine_id") for item in mapping})!=count):
        raise ValueError("DFN cell mapping must match represented cells and actual independent states")
    write_json(output/"private/dfn_provenance.json",info)
    write_json(output/"private/dfn_aging_diagnostics.json",result.get("dfn_aging_diagnostics") or {})
    _dfn_initialization_metadata(result,manifest,output)
    return _apply_m50t_metadata(result,manifest,output,info,count)


def _apply_m50t_metadata(result, manifest, output, info, count):
    """Publish actual grouped-state scope without E78/BMS calibration claims."""
    from .config import ROOT
    from .m50t_reference import CHEMISTRY, REFERENCE_USABLE_CELL_AH, series_layout
    b = result["config"]["battery"]
    layout=series_layout(result["config"])
    guarded=layout["series_grouping"]=="guarded_module3"
    if count != layout["resolved_series_zones"] * b["dfn_parallel_representatives"]:
        raise ValueError("M50T DFN state count disagrees with the declared grouping")
    usable = REFERENCE_USABLE_CELL_AH * b["parallel_cells"]
    source=ROOT.parent/"ev_battery_electrochemical/datasets/m50t_cycling/cycling_loss_table.json"
    reference=b.get("m50t_aging_reference_cell", "Expt4_E")
    curve=next(item for item in json.loads(source.read_text(encoding="utf-8"))["curves"] if item["cell_id"]==reference)
    source_condition={key:curve[key] for key in ("cell_id", "temperature_setpoint_c", "soc_low_pct",
        "soc_high_pct", "charge_c_rate", "discharge_profile") if key in curve}
    manifest.update(
        model="PyBaMM grouped M50T composite DFN/P2D research candidate",
        chemistry=CHEMISTRY, independent_pybamm_models=count,
        electrical_cell_states=count, dfn_provenance=info,
        series_coarsening={"physical_series_groups":b["series_groups"],
            "series_grouping":layout["series_grouping"],
            "independent_series_zones":layout["resolved_series_zones"],
            "configured_physical_series_groups":layout["configured_physical_series_groups"],
            "serial_coarsening_applied":guarded,
            "series_groups_per_zone":layout["series_groups_per_zone"],
            "series_group_count_distribution":layout["series_group_count_distribution"],
            "physical_series_membership":info.get("physical_series_membership",[]),
            "parallel_representatives_per_zone":b["dfn_parallel_representatives"],
            "thermal_strategy":layout["thermal_strategy"],
            "guard_selection_scope":"initial population only; future weakest group may change" if guarded else "every physical series group independently resolved",
            "full_pack_grouping_validated":False},
        parallel_current_model=info.get("parallel_coupling", "weighted common-voltage parallel-group solution"),
        cell_vit_rows=len(result["observations"]) * count,
        cell_variation_provenance=result.get("cell_variation_provenance", {}),
        bms_soc_observation_capacity_ah=usable,
        rated_cell_capacity_ah=5.0,
        reference_usable_cell_capacity_ah=REFERENCE_USABLE_CELL_AH,
        reference_usable_capacity_basis="frozen calibrated fresh C/10 model reference; distinct from rated 5Ah and not a measured pack SOH",
        soh_estimation={"enabled":False,"status":"unvalidated_initial_prior",
                        "hidden_capacity_retention_used_as_BMS_SOH":False},
        aging={"model_id":"M50T_conditioned_measured_trajectory_projection",
            "enabled":bool(result["config"].get("lifetime", {}).get("enabled",False)),
            "reference_cell":reference,"measured_source_condition":source_condition,
            "runtime_condition_is_not_source_replay":True,
            "calendar_and_cycling_losses_added":False,
            "native_sei_plating_added":False,
            "resistance_growth_added":False,
            "resistance_scope":"Fresh measured cohort DCIR spread only; ageing resistance growth is not identified separately from effective area loss",
            "independent_vehicle_lifetime_validated":False,
            "role":"conditional internal plant capacity trajectory; not BMS estimation or RUL truth",
            "runtime_diagnostics":"private/dfn_aging_diagnostics.json"},
        provenance={"operating_inputs":"Existing drive/charge/parking controls retained; vehicle demand is transferred from the ID.3 fit, not identified for an OEM M50T vehicle",
            "pack_voltage_current_temperature":"Grouped DFN solutions; synthetic virtual-pack observations",
            "cell_voltage_and_module_temperature":"Representative diagnostic rows carry explicit multiplicity and independent_engine_id; no3456 independent physical-cell values are fabricated",
            "soc_display":"Current-counted SOC on fixed fresh usable Ah; illustrative identity reserve mapping/filter, no ID.3 BMS map",
            "soh_bms_pct":"Unvalidated initial prior only; omitted from public six-column CSV"},
        assumptions=[
            ("Virtual 108S32P M50T research pack: 3456 physical cells; experimental27 series zones x8 parallel representatives =216 DFNs. Each12S module keeps two initially selected singleton guard groups and a normal medoid representing10 groups." if guarded else
             "Virtual 108S32P M50T research pack: 3456 physical cells, 108 independently resolved series groups and 8 parallel representatives per group (864 DFNs)."),
            ("Nonuniform series multiplicities1/1/10 and explicit physical memberships are preserved. Ten normal groups share one evolving medoid; unresolved normal-series voltage, temperature and ageing divergence are omitted. Initial guard selection does not guarantee the future weakest-cell identity." if guarded else
             "No series averaging is applied: all108 series groups have independent states. Within-cluster parallel-cell variation is still omitted."),
            "Representative groups preserve selected weak/thermal strata and measured fresh capacity/DCIR spread, not every physical cell history.",
            "A 19-cell measured cohort is resampled into a virtual population; repetitions are not new cell measurements.",
            "Rated 5Ah/cell (160Ah pack) is distinct from the fresh usable-capacity reference used for SOC counting.",
            "Conditional measured calendar or cycling trajectories are evidence projections; they are never added together as independently identified damage terms.",
            "Native SEI/plating loss is disabled; no validated lithium-plating, electrolyte or future RUL ground truth is generated.",
            "M50T BMS SOH remains an unvalidated initial prior. Internal ageing parameters are private and are not predictor inputs.",
            "The existing vehicle-load, driving-pattern and parking assumptions are transferred; this is not an identified production M50T vehicle.",
            ("A weak-series-cell counterexample rejected contiguous four-series averaging. This explicit optional guarded approximation is a separate battery identity and requires reference comparison; long-term full-pack degradation remains unvalidated." if guarded else
             "A weak-series-cell counterexample rejected four-series-group averaging. Only32-to8 parallel grouping is retained; long-term full-pack degradation remains unvalidated."),
            "Only the M50T battery is executable; legacy battery configurations and checkpoints are rejected explicitly.",
            "Public raw_input.csv contains exactly vehicle_id, cycle_id, timestamp_s, voltage_v, current_a, temperature_c.",
            "No independent EOL/RUL label is generated; keep all descendants of one origin_pack_id in one evaluation split."])
    if result.get("lifetime"):
        manifest.update(lifetime=result["lifetime"],
                        lifetime_history_rows=len(result.get("lifetime_history", [])),
                        counter_origin="saved_M50T_battery_start",
                        observation_timestamp_origin="saved_battery_start", event_timestamp_origin="saved_battery_start")
    _dfn_vehicle_metadata(result, manifest, output, ROOT)
    commands=result.get("power_control_events", [])
    if commands:
        manifest["power_control"]={
            "method":info.get("power_control", "DFN interval-mean terminal-power iteration"),
            "energy_counters_adjusted":False,"intervals":len(commands),
            "maximum_accepted_power_error_w":max(abs(p["actual_mean_power_w"]-p["accepted_target_power_w"]) for p in commands),
            "maximum_request_power_gap_w":max(abs(p["actual_mean_power_w"]-p["requested_power_w"]) for p in commands),
            "accepted_target_energy_kwh":sum(p["accepted_target_power_w"]*p["interval_s"] for p in commands)/3.6e6,
            "actual_terminal_energy_kwh":sum(p["actual_mean_power_w"]*p["interval_s"] for p in commands)/3.6e6,
            "duration_s":sum(p["interval_s"] for p in commands)}
    contract_path = output / "team_data/model_contract.json"
    if contract_path.is_file():
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        contract.update(chemistry=CHEMISTRY, plant_model="grouped_M50T_DFN/P2D_research",
            independently_solved_cells=count, represented_physical_cells=manifest["physical_cell_count"],
            serial_coarsening=manifest["series_coarsening"],
            aging_internal_exposure="Source-specific conditioned measurement axes; diagnostic/cycle/EFC definitions are not interchangeable",
            bms_soh="unvalidated_initial_prior_only; not a calibrated SOH estimator",
            private_diagnostics="private/dfn_aging_diagnostics.json; never predictor inputs",
            transfer_compatibility={"same_M50T_cell_identity":"required but insufficient; validate scaling, cutoff, units and protocol separately",
                                    "E78_or_LFP":"different chemistry/capacity; no direct substitution"})
        write_json(contract_path, contract)


def _dfn_vehicle_metadata(result,manifest,output,root):
    """Snapshot selected demand calibration; never pretend a missing fit exists."""
    from .vehicle_calibration import vehicle_calibration_path

    vehicle=result["config"].get("vehicle",{})
    model=vehicle.get("power_model",{})
    selected=model.get("model_id") if isinstance(model,dict) else None
    declared_sha=model.get("calibration_sha256") if isinstance(model,dict) else None
    source=vehicle_calibration_path(root, selected)
    metadata={"model_id":selected or "legacy_vehicle_demand_config",
              "artifact_status":"unavailable" if selected else "not_selected",
              "runtime_vehicle_parameters":vehicle,
              "auxiliary_scope":"unavailable; no selected DFN demand calibration artifact",
              "configured_calibration_sha256":declared_sha,
              "calibration_snapshot":None,"calibration_sha256":None}
    if selected and source.is_file():
        payload=source.read_bytes()
        artifact=json.loads(payload)
        artifact_sha=hashlib.sha256(payload).hexdigest()
        if declared_sha and declared_sha!=artifact_sha:
            metadata.update(artifact_status="declared_hash_mismatch",current_source_sha256=artifact_sha)
        elif artifact.get("model_id")==selected:
            target=output/"reproducibility/dfn_vehicle_load.json"
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
            reference=artifact.get("vehicle_overrides",{})
            metadata.update(artifact_status="selected_artifact_snapshot",
                calibration_snapshot="reproducibility/dfn_vehicle_load.json",
                calibration_sha256=artifact_sha,
                calibration_status=artifact.get("status","unavailable"),
                auxiliary_scope=artifact.get("default_auxiliary_scope","unavailable"),
                measured_auxiliary_profile=artifact.get("measured_auxiliary_profile","unavailable"),
                cooling_electric_boundary=artifact.get("cooling_electric_policy","unavailable"),
                training_source_fit_limit_s=artifact.get("source_fit_limit_s"),
                runtime_parameter_overrides={k:v for k,v in vehicle.items() if k in reference and
                    ({a:b for a,b in v.items() if a!="calibration_sha256"} if k=="power_model" and isinstance(v,dict) else v)!=reference[k]},
                limitations=artifact.get("limitations",[]))
        else:
            metadata["artifact_status"]="model_identity_mismatch"
    elif not selected:
        metadata["auxiliary_scope"]="Retained legacy auxiliary parameters; not the new DFN demand calibration"
    manifest["dfn_vehicle_demand"]=metadata
