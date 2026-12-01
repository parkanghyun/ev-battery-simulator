"""Validated, versioned simulation configuration."""
from copy import deepcopy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CYCLE_STAGES={"conditioning","discharge","rest_after_discharge","charge","rest_after_charge"}
M50T_DEMAND_MODEL_ID = "id3_interval_power_m50t_regen_v2"
TWIN_ADVISORY_FIELDS = {"charge_current_limit_a": (0, 600),
                       "discharge_current_limit_a": (0, 600),
                       "cooling_setpoint_c": (0, 60)}


class ConfigError(ValueError):
    pass


def numeric(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name}: numeric value required")
    if not math.isfinite(value) or not low <= value <= high:
        raise ConfigError(f"{name}: expected {low}..{high}")
    return value


def read_config(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return validate_config(json.load(handle))


def validate_config(value, *, live_drive=False):
    if not isinstance(value, dict):
        raise ConfigError("Config must be a JSON object")
    c = deepcopy(value)
    required = {"schema_version", "scenario_id", "seed", "sample_period_s",
                "battery", "vehicle", "bms", "sensors", "phases"}
    if not required <= set(c) or set(c)-required-{"lifetime","cycling","cycle_context","twin_advisory"} or type(c["schema_version"]) is not int or c["schema_version"] != 1:
        raise ConfigError("Unexpected fields or schema_version; use configs/default.json")
    if "twin_advisory" in c:
        advisory = c["twin_advisory"]
        if (not isinstance(advisory, dict) or set(advisory)-{"source"}-TWIN_ADVISORY_FIELDS.keys()
                or not isinstance(advisory.get("source"), str) or not advisory["source"].strip()
                or not set(advisory).intersection(TWIN_ADVISORY_FIELDS)):
            raise ConfigError("twin_advisory requires a source and at least one virtual pack limit")
        for name, (low, high) in TWIN_ADVISORY_FIELDS.items():
            if name in advisory:
                numeric(advisory[name], f"twin_advisory.{name}", low, high)
    if not isinstance(c["scenario_id"], str) or not c["scenario_id"].strip():
        raise ConfigError("scenario_id must be a nonempty string")
    if type(c["seed"]) is not int or not 0 <= c["seed"] <= 2**32 - 1:
        raise ConfigError("seed must be an integer in [0, 2**32-1]")
    numeric(c["sample_period_s"], "sample_period_s", 1, 30)
    rules = {
        "battery": {
            "series_groups": (1, 192), "parallel_cells": (1, 100), "modules": (1, 24),
            "initial_soc_pct": (5, 95), "initial_temperature_c": (-5, 45),
            "initial_soh_estimate_pct": (50, 100), "initial_soc_spread_pct": (0, 2),
            "initial_temperature_spread_c": (0, 3), "heat_transfer_w_m2k": (1, 100),
            "bus_resistance_ohm": (0, 0.1), "pack_max_discharge_a": (1, 600),
            "pack_max_charge_a": (1, 600), "charge_target_soc_pct": (10, 95),
            "minimum_soc_pct": (1, 30), "voltage_guard_low_v": (2.5, 3.3),
            "voltage_guard_high_v": (3.8, 4.19),
        },
        "vehicle": {
            "mass_kg": (500, 5000), "drag_coefficient": (0.1, 0.8),
            "frontal_area_m2": (1, 6), "rolling_resistance": (0.001, 0.05),
            "drivetrain_efficiency": (0.5, 1), "regen_efficiency": (0, 1),
            "max_regen_kw": (0, 150), "auxiliary_power_w": (0, 10000),
            "initial_odometer_km": (0, 1e7),
        },
        "bms": {
            "soc_initial_bias_pct": (-5, 5), "soh_initial_bias_pct": (-10, 10),
            "display_reserve_low_pct": (0, 20), "display_reserve_high_pct": (80, 100),
            "display_filter_tau_s": (0, 120),
        },
        "sensors": {
            "pack_voltage_std_v": (0, 2), "current_std_a": (0, 2),
            "module_temperature_std_c": (0, 2), "cell_voltage_std_v": (0, 0.01),
        },
    }
    extra_keys = {"battery": {"parameter_set", "model", "enable_sei"},
                  "sensors": {"enabled"}}
    vehicle_optional={"road_load_f0_n":(0,1000),"road_load_f1_n_per_kph":(0,10),
        "road_load_f2_n_per_kph2":(0,.2),"auxiliary_offset_w":(-500,5000)}
    for section, fields in rules.items():
        obj = c[section]
        allowed=set(fields) | extra_keys.get(section,set())
        optional=(set(vehicle_optional)|{"power_model"}) if section=="vehicle" else {"cell_variation_enabled", "dfn_resolution", "dfn_parallel_workers", "dfn_solver_compile", "dfn_native_batch", "dfn_series_zones", "dfn_parallel_representatives", "m50t_aging_reference_cell", "dfn_power_tolerance_relative", "dfn_mesh_profile", "dfn_series_grouping"} if section=="battery" else set()
        if not isinstance(obj,dict) or not allowed <= set(obj) or set(obj)-allowed-optional:
            raise ConfigError(f"{section}: use the fields from configs/default.json")
        for key, (low, high) in fields.items():
            numeric(obj[key], f"{section}.{key}", low, high)
        if section=="vehicle":
            present=set(obj)&set(vehicle_optional)
            if present and present!=set(vehicle_optional):
                raise ConfigError("All calibrated road-load fields are required together")
            for key in present:
                numeric(obj[key],key,*vehicle_optional[key])
            if "power_model" in obj:
                power=obj["power_model"]
                fields={"model_id","effective_mass_factor","regen_full_efficiency_speed_kph","motor_loss_w_at_100kph"}
                if (not isinstance(power,dict) or not fields<=set(power)
                        or set(power)-fields-{"calibration_sha256","non_drive_auxiliary_power_w"}
                        or power["model_id"] not in ("id3_interval_power_v1", M50T_DEMAND_MODEL_ID)
                        or c["battery"]["model"]!="DFN"):
                    raise ConfigError("The interval power model requires its explicit DFN configuration")
                numeric(power["effective_mass_factor"],"Effective rotational mass factor",1,1.3)
                numeric(power["regen_full_efficiency_speed_kph"],"Low-speed regen blend",0,50)
                numeric(power["motor_loss_w_at_100kph"],"Speed-dependent motor loss",0,5000)
                if "non_drive_auxiliary_power_w" in power:
                    numeric(power["non_drive_auxiliary_power_w"],"Unchanged non-driving auxiliary baseline",0,10000)
                if "calibration_sha256" in power:
                    import re
                    if not isinstance(power["calibration_sha256"],str) or not re.fullmatch(r"[0-9a-f]{64}",power["calibration_sha256"]):
                        raise ConfigError("Vehicle calibration hash is invalid")
    b = c["battery"]
    if "dfn_power_tolerance_relative" in b:
        numeric(b["dfn_power_tolerance_relative"], "battery.dfn_power_tolerance_relative", 1e-6, 1e-3)
    if b.get("dfn_mesh_profile", "reference") not in ("reference", "fast"):
        raise ConfigError("battery.dfn_mesh_profile must be reference or fast")
    grouping=b.get("dfn_series_grouping", "independent")
    if not isinstance(grouping,str) or grouping not in ("independent", "guarded_module3"):
        raise ConfigError("battery.dfn_series_grouping must be independent or guarded_module3")
    if (b["model"], b["parameter_set"]) != ("DFN", "M50T_COMPOSITE_DFN_RESEARCH"):
        raise ConfigError("Only M50T_COMPOSITE_DFN_RESEARCH/DFN is supported. Legacy battery configurations cannot be converted silently; use configs/m50t_dfn.json")
    if type(b.get("cell_variation_enabled")) is not bool or not b["cell_variation_enabled"]:
        raise ConfigError("M50T requires cell_variation_enabled=true for its pack observation interface")
    workers=b.get("dfn_parallel_workers", 1)
    compile_policy=b.get("dfn_solver_compile", "auto")
    if type(b.get("dfn_native_batch", True)) is not bool:
        raise ConfigError("battery.dfn_native_batch must be true or false")
    if type(compile_policy) is not bool and compile_policy != "auto":
        raise ConfigError("battery.dfn_solver_compile must be true, false or auto")
    if (b["series_groups"] != 108 or b["parallel_cells"] != 32 or b["modules"] != 9
            or b.get("dfn_series_zones") != 108 or b.get("dfn_parallel_representatives") != 8
            or type(workers) is not int or not 1<=workers<=32 or b.get("dfn_resolution") != "grouped"):
        raise ConfigError("M50T research preset requires physical108S32P, 9 modules, configured108 physical series groups, 8 parallel representatives and1..32 execution workers; guarded grouping is an explicit separate option")
    if any(type(b.get(key)) is not int for key in ("dfn_series_zones", "dfn_parallel_representatives")):
        raise ConfigError("M50T group counts must be integers")
    reference=b.setdefault("m50t_aging_reference_cell", "Expt4_E")
    source=ROOT.parent/"ev_battery_electrochemical/datasets/m50t_cycling/cycling_loss_table.json"
    curves=json.loads(source.read_text(encoding="utf-8"))["curves"]
    if not isinstance(reference,str) or reference not in {curve["cell_id"] for curve in curves}:
        raise ConfigError("M50T ageing reference must name a measured cycling trajectory")
    if b["enable_sei"]:
        raise ConfigError("M50T measured ageing must not double-count native SEI/plating losses")
    for key in ("series_groups", "parallel_cells", "modules"):
        if type(b[key]) is not int:
            raise ConfigError(f"battery.{key} must be integer")
    if b["series_groups"] % b["modules"]:
        raise ConfigError("series_groups must be divisible by modules")
    if b["initial_soc_pct"] + b["initial_soc_spread_pct"] >= 100:
        raise ConfigError("Module initial SOC exceeds 100%")
    if b["initial_soc_pct"] - b["initial_soc_spread_pct"] <= b["minimum_soc_pct"]:
        raise ConfigError("Initial module SOC must exceed minimum_soc_pct")
    if "lifetime" in c:
        import re
        life=c["lifetime"]
        if (not isinstance(life,dict) or set(life)!={"enabled","battery_id","repeat_days"}
                or type(life["enabled"]) is not bool):
            raise ConfigError("lifetime requires enabled, battery_id, repeat_days")
        if not isinstance(life["battery_id"],str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",life["battery_id"]):
            raise ConfigError("Battery ID: use 1..64 English letters, numbers, '_' or '-'")
        if type(life["repeat_days"]) is not int or not 1<=life["repeat_days"]<=3650:
            raise ConfigError("repeat_days must be an integer in 1..3650")
    if "cycling" in c:
        protocol=c["cycling"]
        fields={"cycle_count","discharge_stop_mode","upper_soc_pct","lower_soc_pct",
                "post_charge_rest_s","max_stage_duration_s"}
        if not isinstance(protocol,dict) or set(protocol)!=fields:
            raise ConfigError("Invalid cycling protocol fields")
        if not c.get("lifetime",{}).get("enabled",False):
            raise ConfigError("Cycle operation requires persistent battery history")
        if type(protocol["cycle_count"]) is not int or not 1<=protocol["cycle_count"]<=10000:
            raise ConfigError("Cycle count must be an integer in 1..10000")
        if protocol["discharge_stop_mode"] not in ("soc","distance"):
            raise ConfigError("Discharge ending must be SOC or distance")
        numeric(protocol["upper_soc_pct"],"충전 상한 BMS SOC",12,95)
        numeric(protocol["lower_soc_pct"],"방전 하한 BMS SOC",11,94)
        if protocol["discharge_stop_mode"]=="soc" and (
                protocol["upper_soc_pct"]-protocol["lower_soc_pct"]<1 or
                protocol["lower_soc_pct"]<=b["minimum_soc_pct"]):
            raise ConfigError("SOC cycle needs a lower limit above the guard and at least a 1 percentage-point range")
        numeric(protocol["post_charge_rest_s"],"충전 후 휴지 시간",0,86400)
        numeric(protocol["max_stage_duration_s"],"단계별 최대 계산 시간",1,86400)
        if abs(b["charge_target_soc_pct"]-protocol["upper_soc_pct"])>1e-9:
            raise ConfigError("Charge controller target must match cycle upper SOC")
    if "cycle_context" in c:
        ctx=c["cycle_context"]
        if ("cycling" not in c or not isinstance(ctx,dict) or
                set(ctx)!={"cycle_id","cycle_stage","complete_cycle_on_success"} or
                type(ctx["cycle_id"]) is not int or ctx["cycle_id"]<0 or
                ctx["cycle_stage"] not in CYCLE_STAGES or
                type(ctx["complete_cycle_on_success"]) is not bool or
                (ctx["cycle_id"]==0 and ctx["complete_cycle_on_success"])):
            raise ConfigError("Invalid cycle identity/stage/completion context")
    if type(b["enable_sei"]) is not bool or type(c["sensors"]["enabled"]) is not bool:
        raise ConfigError("enable_sei and sensors.enabled must be boolean")
    phases = c["phases"]
    if not isinstance(phases, list) or not phases or len(phases) > 20:
        raise ConfigError("phases must contain 1..20 entries")
    if live_drive and (len(phases) != 1 or not isinstance(phases[0], dict)
            or phases[0].get("mode") != "drive" or c["sample_period_s"] != 1
            or set(c) & {"lifetime", "cycling", "cycle_context"}):
        raise ConfigError("Live input requires one fresh 1 Hz drive phase")
    for phase in phases:
        if not isinstance(phase, dict) or phase.get("mode") not in ("drive", "rest", "charge"):
            raise ConfigError("phase mode must be drive, rest, or charge")
        base = {"name", "mode", "duration_s", "ambient_temperature_c"}
        mode = phase["mode"]
        extras = {"drive": (set() if live_drive else {"data_drive"} if "data_drive" in phase else {"drive_plan"} if "drive_plan" in phase else {"profile_csv"}), "rest": set(),
                  "charge": {"charger_type", "charger_power_kw", "charger_efficiency"}}[mode]
        optional={"sample_period_s"}|({"profile_time_mode"} if mode=="drive" else set())|({"park_power_w"} if mode=="rest" else set())
        if "cycling" in c:
            optional|={"cycle_stage","stop_soc_pct","stop_when","repeat_profile"}
        if not (base|extras) <= set(phase) or set(phase)-base-extras-optional or not isinstance(phase["name"],str) or not phase["name"]:
            raise ConfigError("Invalid phase fields/name")
        numeric(phase["duration_s"], "duration_s", 1, 86400)
        if live_drive and (int(phase["duration_s"]) != phase["duration_s"]
                or phase.get("sample_period_s", 1) != 1 or "profile_time_mode" in phase):
            raise ConfigError("Live drive requires whole seconds and a 1 s observation period")
        if "sample_period_s" in phase:
            numeric(phase["sample_period_s"],"phase sample_period_s",1,300)
        if "park_power_w" in phase:
            numeric(phase["park_power_w"],"주차 소비전력 W",0,1000)
        numeric(phase["ambient_temperature_c"], "ambient_temperature_c", -5, 45)
        if "cycle_stage" in phase and phase["cycle_stage"] not in CYCLE_STAGES:
            raise ConfigError("Invalid cycle phase label")
        if ("stop_when" in phase)!=("stop_soc_pct" in phase):
            raise ConfigError("SOC termination requires stop_when and stop_soc_pct together")
        if "stop_soc_pct" in phase:
            numeric(phase["stop_soc_pct"],"SOC 종료값",11,95)
            if (phase["stop_when"],mode) not in (("below","drive"),("above","charge")):
                raise ConfigError("SOC termination must discharge below or charge above")
        if "repeat_profile" in phase:
            if type(phase["repeat_profile"]) is not bool or mode!="drive":
                raise ConfigError("Only driving profiles may repeat")
            if phase["repeat_profile"] and phase.get("stop_when")!="below":
                raise ConfigError("Repeated driving requires a lower SOC endpoint")
        if mode == "charge":
            if phase["charger_type"] not in ("AC", "DC"):
                raise ConfigError("charger_type must be AC or DC")
            numeric(phase["charger_power_kw"], "charger_power_kw", 0.1, 150)
            numeric(phase["charger_efficiency"], "charger_efficiency", 0.5, 1)
        if mode == "drive" and not live_drive:
            if phase.get("profile_time_mode","scaled") not in ("scaled","original"):
                raise ConfigError("profile_time_mode must be scaled/original")
            if "data_drive" in phase:
                from .data_drive import DataDriveProfile
                route=DataDriveProfile(phase["data_drive"],c["vehicle"],c["seed"])
                if not phase.get("repeat_profile",False) and abs(phase["duration_s"]-route.duration_s)>1e-6:
                    raise ConfigError("패턴과 주행 시간이 다릅니다. 화면에서 다시 생성하세요.")
                if phase.get("sample_period_s",c["sample_period_s"])>1:
                    raise ConfigError("데이터 기반 주행은 최대 1초 기록 간격을 사용하세요.")
            elif "drive_plan" in phase:
                from .route import RouteProfile
                route=RouteProfile(phase["drive_plan"],c["vehicle"])
                if abs(phase["duration_s"]-route.duration_s)>1e-6:
                    raise ConfigError("주행 계획과 duration_s가 다릅니다. 화면에서 계획을 다시 생성하세요.")
                if phase.get("sample_period_s",c["sample_period_s"])>1:
                    raise ConfigError("맞춤 주행은 피크 기록을 위해 1초 간격을 사용하세요.")
            elif not isinstance(phase["profile_csv"], str) or not phase["profile_csv"]:
                raise ConfigError("profile_csv required")
    if "cycling" not in c and sum(p["duration_s"] for p in phases) > 86400:
        raise ConfigError("MVP run duration must be <= 24 hours")
    return c
