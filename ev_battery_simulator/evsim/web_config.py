"""Small, explicit set of condition controls exposed by the local web UI."""
import json
import re
from .config import ConfigError, ROOT, numeric, read_config, validate_config


def _use_requested_vehicle(config, overrides):
    if overrides is not None:
        config["vehicle"].update(overrides)


def _legacy_from_web(payload, dfn_vehicle=None):
    expected = {"drive_profile", "drive_seconds", "rest_seconds", "charge_seconds",
                "charger_type", "charge_kw", "ambient_c", "initial_soc_pct",
                "sample_period_s", "seed", "sensor_noise"}
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ConfigError("Unexpected condition fields")
    p = payload
    if p["drive_profile"] not in ("city", "highway","id1_real") or p["charger_type"] not in ("AC", "DC"):
        raise ConfigError("Select city/highway/id1_real and AC/DC")
    for name in ("drive_seconds", "rest_seconds", "charge_seconds"):
        numeric(p[name], name, 0, 3600)
    if p["drive_seconds"] + p["charge_seconds"] <= 0:
        raise ConfigError("Driving or charging duration must be positive")
    numeric(p["charge_kw"], "charge_kw", 0.1, 150)
    if type(p["sensor_noise"]) is not bool:
        raise ConfigError("sensor_noise must be boolean")
    real=p["drive_profile"]=="id1_real"
    c = read_config(ROOT / "configs/m50t_dfn.json")
    _use_requested_vehicle(c,dfn_vehicle)
    if real and p["drive_seconds"]>1650:
        raise ConfigError("ID1 original-time trace is 1650s; choose 0..1650s")
    c["scenario_id"] = f"ui_{p['drive_profile']}_{p['charger_type'].lower()}"
    c["sample_period_s"], c["seed"] = p["sample_period_s"], p["seed"]
    c["battery"]["initial_soc_pct"] = p["initial_soc_pct"]
    if not real:
        c["battery"]["initial_temperature_c"] = p["ambient_c"]
    c["sensors"]["enabled"] = p["sensor_noise"]
    phases = []
    for mode, name in (("drive", "drive_seconds"), ("rest", "rest_seconds"), ("charge", "charge_seconds")):
        if p[name] == 0:
            continue
        phase = {"name": mode, "mode": mode, "duration_s": p[name],
                 "ambient_temperature_c": p["ambient_c"]}
        if mode == "drive":
            phase["profile_csv"] = f"profiles/{p['drive_profile']}.csv"
            if real:
                phase["profile_time_mode"]="original"
        if mode == "charge":
            phase.update(charger_type=p["charger_type"], charger_power_kw=p["charge_kw"],
                         charger_efficiency=0.93 if p["charger_type"] == "AC" else 0.96)
        phases.append(phase)
    c["phases"] = phases
    return validate_config(c)


def time_seconds(value,unit,label):
    numeric(value,label,0,86400)
    if unit not in ("minutes","hours"):
        raise ConfigError("시간 단위는 분 또는 시간입니다.")
    seconds=value*(60 if unit=="minutes" else 3600)
    numeric(seconds,label+" 환산",0,86400)
    return seconds


def _from_web_request(payload, dfn_vehicle=None):
    if isinstance(payload,dict) and payload.get("interface_version")==4:
        return from_cycle_web(payload,dfn_vehicle)
    if isinstance(payload,dict) and payload.get("interface_version")==3:
        return from_simple_web(payload,dfn_vehicle)
    if not isinstance(payload,dict) or "interface_version" not in payload:
        return _legacy_from_web(payload,dfn_vehicle)
    expected={"interface_version","drive_profile","drive_time","drive_time_unit",
        "rest_time","rest_time_unit","charge_time","charge_time_unit","charger_type",
        "charge_kw","ambient_c","initial_soc_pct","sample_period_s","seed","sensor_noise",
        "segments","park_power_w","compare_driving"}
    if set(payload)!=expected or type(payload["interface_version"]) is not int or payload["interface_version"]!=2:
        raise ConfigError("조건 입력 항목을 확인하고 화면을 새로고침하세요.")
    p=payload
    if type(p["compare_driving"]) is not bool or (p["compare_driving"] and p["drive_profile"]!="custom"):
        raise ConfigError("운전 방식 비교는 맞춤 주행에서 사용할 수 있습니다.")
    if p["drive_profile"] not in ("custom","city","highway","id1_real"):
        raise ConfigError("주행 방식을 선택하세요.")
    if p["charger_type"] not in ("AC","DC") or type(p["sensor_noise"]) is not bool:
        raise ConfigError("충전기·센서 옵션을 확인하세요.")
    numeric(p["charge_kw"],"충전 전력",.1,150)
    numeric(p["sample_period_s"],"기록 간격",1,30)
    numeric(p["park_power_w"],"주차 소비전력",0,1000)
    drive=time_seconds(p["drive_time"],p["drive_time_unit"],"주행 시간")
    rest=time_seconds(p["rest_time"],p["rest_time_unit"],"주차 시간")
    charge=time_seconds(p["charge_time"],p["charge_time_unit"],"충전 시간")
    real=p["drive_profile"]=="id1_real"
    c=read_config(ROOT/"configs/m50t_dfn.json")
    _use_requested_vehicle(c,dfn_vehicle)
    c["scenario_id"]=f"ui_{p['drive_profile']}_{p['charger_type'].lower()}"
    c["sample_period_s"],c["seed"]=p["sample_period_s"],p["seed"]
    c["battery"]["initial_soc_pct"]=p["initial_soc_pct"]
    if not real:
        c["battery"]["initial_temperature_c"]=p["ambient_c"]
    c["sensors"]["enabled"]=p["sensor_noise"]
    phases=[]
    if p["drive_profile"]=="custom":
        from .route import RouteProfile
        route=RouteProfile(p["segments"],c["vehicle"])
        phases.append(dict(name="custom_drive",mode="drive",duration_s=route.duration_s,
            ambient_temperature_c=p["ambient_c"],drive_plan=p["segments"],sample_period_s=1))
    elif drive>0:
        if real and drive>1650:
            raise ConfigError("ID1 기록은 27.5분입니다. 27.5분 이내로 입력하세요.")
        phase=dict(name="drive",mode="drive",duration_s=drive,ambient_temperature_c=p["ambient_c"],
                   profile_csv=f"profiles/{p['drive_profile']}.csv")
        if real:
            phase["profile_time_mode"]="original"
        phases.append(phase)
    if rest>0:
        phases.append(dict(name="park",mode="rest",duration_s=rest,
            ambient_temperature_c=p["ambient_c"],park_power_w=p["park_power_w"],sample_period_s=30))
    if charge>0:
        phases.append(dict(name="charge",mode="charge",duration_s=charge,
            ambient_temperature_c=p["ambient_c"],charger_type=p["charger_type"],
            charger_power_kw=p["charge_kw"],charger_efficiency=.93 if p["charger_type"]=="AC" else .96,
            sample_period_s=30))
    c["phases"]=phases
    return validate_config(c)


def from_simple_web(p, dfn_vehicle=None):
    fields={"interface_version","driving_mode","distance_km","speed_kph","park_time","park_unit",
        "temperature_c","hard_acceleration_count","hard_braking_count","seed"}
    lifetime_fields={"battery_id","repeat_days","charge_minutes","charge_kw","charger_type"}
    optional={"initial_soc_pct","lifetime_enabled"}|lifetime_fields
    if not fields<=set(p) or set(p)-fields-optional or type(p["interface_version"]) is not int:
        raise ConfigError("화면을 새로고침하고 조건을 다시 입력하세요.")
    lifetime_enabled=p.get("lifetime_enabled",False)
    if type(lifetime_enabled) is not bool:
        raise ConfigError("장기 운행 옵션을 확인하세요.")
    if not lifetime_enabled and set(p)&lifetime_fields:
        raise ConfigError("장기 운행을 켠 뒤 배터리 이력·충전 조건을 입력하세요.")
    if lifetime_enabled:
        if not lifetime_fields<=set(p):
            raise ConfigError("장기 운행의 배터리 이름·반복 일수·충전 조건을 입력하세요.")
        if not isinstance(p["battery_id"],str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",p["battery_id"],flags=re.ASCII):
            raise ConfigError("배터리 이름은 영문·숫자·밑줄·하이픈 1~64자로 입력하세요.")
        if type(p["repeat_days"]) is not int or not 1<=p["repeat_days"]<=3650:
            raise ConfigError("반복 일수는 1~3650 사이의 정수입니다.")
        numeric(p["charge_minutes"],"하루 충전 시간 분",0,600)
        numeric(p["charge_kw"],"충전 전력 kW",.1,150)
        if p["charger_type"] not in ("AC","DC"):
            raise ConfigError("충전기는 AC 또는 DC를 선택하세요.")
    from .data_drive import DataDriveProfile
    c=read_config(ROOT/"configs/m50t_dfn.json")
    vehicle_path=ROOT/"calibration/id3_realistic_vehicle.json"
    if vehicle_path.exists():
        vehicle_record=json.loads(vehicle_path.read_text(encoding="utf-8"))
        if vehicle_record.get("accepted",False):
            c["vehicle"].update(vehicle_record["vehicle_overrides"])
    _use_requested_vehicle(c,dfn_vehicle)
    if type(p["seed"]) is not int or not 0<=p["seed"]<=2**32-1:
        raise ConfigError("주행 패턴 시드가 올바르지 않습니다.")
    numeric(p["temperature_c"],"온도 °C",-5,45)
    initial_soc=p.get("initial_soc_pct",c["battery"]["initial_soc_pct"])
    # Preserve older v3 payloads while routing an explicit SOC into the plant.
    # The current driving guard is10%, and the configured upper bound is95%.
    numeric(initial_soc,"초기 SOC %",11,95)
    spec=dict(mode=p["driving_mode"],distance_km=p["distance_km"],max_speed_kph=p["speed_kph"],
        hard_acceleration_count=p["hard_acceleration_count"],hard_braking_count=p["hard_braking_count"])
    route=DataDriveProfile(spec,c["vehicle"],p["seed"])
    c["seed"]=p["seed"]
    c["scenario_id"]=f"dataset_{p['driving_mode']}_a{p['hard_acceleration_count']}_b{p['hard_braking_count']}"
    c["sample_period_s"]=1
    c["battery"]["cell_variation_enabled"]=True
    c["battery"]["initial_soc_pct"]=initial_soc
    c["battery"]["initial_temperature_c"]=p["temperature_c"]
    c["sensors"]["enabled"]=False
    c["phases"]=[dict(name=p["driving_mode"]+"_drive",mode="drive",duration_s=route.duration_s,
        ambient_temperature_c=p["temperature_c"],data_drive=spec,sample_period_s=1)]
    park=time_seconds(p["park_time"],p["park_unit"],"주차 시간")
    if park>0:
        from .operating import parking_power_w
        c["phases"].append(dict(name="park",mode="rest",duration_s=park,
            ambient_temperature_c=p["temperature_c"],park_power_w=parking_power_w(c),sample_period_s=30))
    if lifetime_enabled:
        from .operating import parking_power_w
        c["lifetime"]={"enabled":True,"battery_id":p["battery_id"],"repeat_days":p["repeat_days"]}
        c["battery"]["charge_target_soc_pct"]=80
        charge_s=p["charge_minutes"]*60
        if charge_s>0:
            c["phases"].append(dict(name="daily_charge",mode="charge",duration_s=charge_s,
                ambient_temperature_c=p["temperature_c"],charger_type=p["charger_type"],
                charger_power_kw=p["charge_kw"],charger_efficiency=.93 if p["charger_type"]=="AC" else .96,
                sample_period_s=30))
        used_s=sum(phase["duration_s"] for phase in c["phases"])
        if used_s>86400:
            raise ConfigError("주행·주차·충전의 합이 하루 24시간을 넘습니다. 시간을 줄여 주세요.")
        remaining_s=86400-used_s
        if 0<remaining_s<1:
            # Do not stretch a recorded drive trace to fill a sub-second gap.
            non_drive=next((phase for phase in reversed(c["phases"]) if phase["mode"]!="drive"),None)
            if non_drive is not None:
                non_drive["duration_s"]+=remaining_s
        elif remaining_s>=1:
            c["phases"].append(dict(name="overnight_park",mode="rest",duration_s=remaining_s,
                ambient_temperature_c=p["temperature_c"],park_power_w=parking_power_w(c),sample_period_s=300))
    return validate_config(c)


def from_cycle_web(p, dfn_vehicle=None):
    """Build an endpoint-controlled partial cycle; never pad to a calendar day."""
    base_fields={"interface_version","driving_mode","distance_km","speed_kph","park_time","park_unit",
                 "temperature_c","hard_acceleration_count","hard_braking_count","seed"}
    protocol_fields={"lifetime_enabled","battery_id","cycle_count","discharge_stop_mode",
                     "upper_soc_pct","lower_soc_pct","post_charge_rest_minutes","charge_kw","charger_type"}
    if (not isinstance(p,dict) or not base_fields|protocol_fields<=set(p)
            or set(p)-base_fields-protocol_fields-{"initial_soc_pct"}
            or type(p["interface_version"]) is not int or p["interface_version"]!=4):
        raise ConfigError("사이클 입력 항목을 확인하고 화면을 새로고침하세요.")
    if p["lifetime_enabled"] is not True:
        raise ConfigError("사이클 운전과 배터리 이력 저장을 켜 주세요.")
    if not isinstance(p["battery_id"],str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",p["battery_id"],flags=re.ASCII):
        raise ConfigError("배터리 이름은 영문·숫자·밑줄·하이픈 1~64자로 입력하세요.")
    if type(p["cycle_count"]) is not int or not 1<=p["cycle_count"]<=10000:
        raise ConfigError("반복 사이클 수는 1~10000 사이의 정수입니다.")
    if p["discharge_stop_mode"] not in ("soc","distance"):
        raise ConfigError("방전 종료 기준은 SOC 또는 거리를 선택하세요.")
    numeric(p["upper_soc_pct"],"충전 목표 BMS SOC",12,95)
    numeric(p["lower_soc_pct"],"방전 종료 BMS SOC",11,94)
    if p["discharge_stop_mode"]=="soc" and p["upper_soc_pct"]-p["lower_soc_pct"]<1:
        raise ConfigError("충전 목표와 방전 종료 SOC의 차이는 1%p 이상이어야 합니다.")
    numeric(p["post_charge_rest_minutes"],"충전 후 휴지 분",0,1440)
    post_rest_s=p["post_charge_rest_minutes"]*60
    if 0<post_rest_s<1:
        raise ConfigError("충전 후 휴지는 0 또는 1초 이상으로 입력하세요.")
    numeric(p["charge_kw"],"충전 전력 kW",.1,150)
    if p["charger_type"] not in ("AC","DC"):
        raise ConfigError("충전기는 AC 또는 DC를 선택하세요.")
    # Reuse all measured vehicle/route/initial-SOC checks from ordinary driving.
    # Parking is appended after enabling cycling, so no artificial 24-hour cap
    # or overnight filler from the retired UI schedule is applied.
    ordinary={key:p[key] for key in base_fields}
    ordinary["interface_version"]=3
    ordinary["park_time"]=0
    if "initial_soc_pct" in p:
        ordinary["initial_soc_pct"]=p["initial_soc_pct"]
    c=from_simple_web(ordinary,dfn_vehicle)
    c["lifetime"]={"enabled":True,"battery_id":p["battery_id"],"repeat_days":1}
    c["cycling"]={"cycle_count":p["cycle_count"],"discharge_stop_mode":p["discharge_stop_mode"],
        "upper_soc_pct":p["upper_soc_pct"],"lower_soc_pct":p["lower_soc_pct"],
        "post_charge_rest_s":post_rest_s,"max_stage_duration_s":43200}
    c["battery"]["charge_target_soc_pct"]=p["upper_soc_pct"]
    efficiency=.93 if p["charger_type"]=="AC" else .96
    from .vehicle_calibration import auxiliary_power_for_mode
    if p["charge_kw"]*1000*efficiency<=auxiliary_power_for_mode(c["vehicle"],"charge"):
        raise ConfigError("충전 전력이 보조 소비전력보다 작거나 같습니다. 배터리에 전력이 들어가도록 충전 출력을 높여 주세요.")
    drive=c["phases"][0]
    drive["cycle_stage"]="discharge"
    if p["discharge_stop_mode"]=="soc":
        drive.update(stop_soc_pct=p["lower_soc_pct"],stop_when="below",repeat_profile=True,duration_s=43200)
    park_s=time_seconds(p["park_time"],p["park_unit"],"방전 후 휴지")
    from .operating import parking_power_w
    if park_s:
        c["phases"].append(dict(name="rest_after_discharge",mode="rest",duration_s=park_s,
            ambient_temperature_c=p["temperature_c"],park_power_w=parking_power_w(c),
            sample_period_s=30,cycle_stage="rest_after_discharge"))
    c["phases"].append(dict(name="cycle_charge",mode="charge",duration_s=43200,
        ambient_temperature_c=p["temperature_c"],charger_type=p["charger_type"],
        charger_power_kw=p["charge_kw"],charger_efficiency=efficiency,
        sample_period_s=30,stop_soc_pct=p["upper_soc_pct"],stop_when="above",cycle_stage="charge"))
    if post_rest_s:
        c["phases"].append(dict(name="rest_after_charge",mode="rest",duration_s=post_rest_s,
            ambient_temperature_c=p["temperature_c"],park_power_w=parking_power_w(c),
            sample_period_s=30 if post_rest_s<3600 else 300,cycle_stage="rest_after_charge"))
    return validate_config(c)


def preview(payload):
    c=from_web(payload)
    result=dict(initial_soc_pct=c["battery"]["initial_soc_pct"],
        duration_s=sum(p["duration_s"] for p in c["phases"]),
        phases=[dict(name=p["name"],duration_s=p["duration_s"],mode=p["mode"]) for p in c["phases"]])
    b=c["battery"]
    guarded=b.get("dfn_series_grouping", "independent")=="guarded_module3"
    actual_zones=3*b["modules"] if guarded else b.get("dfn_series_zones",b["series_groups"])
    result["battery_model"]={"parameter_set":b["parameter_set"],"series":b["series_groups"],
        "parallel":b["parallel_cells"],"physical_cells":b["series_groups"]*b["parallel_cells"],
        "independent_dfn_states":actual_zones*b.get("dfn_parallel_representatives",b["parallel_cells"]),
        "independent_series_zones":actual_zones,
        "series_grouping":b.get("dfn_series_grouping", "independent"),
        "mesh_profile":b.get("dfn_mesh_profile", "reference"),
        "serial_coarsening":actual_zones < b["series_groups"]}
    if "cycling" in c:
        protocol=c["cycling"]
        result["lifetime"]={"enabled":True,"battery_id":c["lifetime"]["battery_id"]}
        result["cycle_protocol"]={"requested_cycles":protocol["cycle_count"],
            "discharge_stop_mode":protocol["discharge_stop_mode"],
            "upper_soc_pct":protocol["upper_soc_pct"],"lower_soc_pct":protocol["lower_soc_pct"],
            "post_charge_rest_s":protocol["post_charge_rest_s"],
            "termination_tolerance_pct":.05,
            "preparation_cycle_id":0,"preparation_counted_as_cycle":False,
            "cycle_is_not_efc":True,
            "duration_policy":"SOC stages end at observed BMS SOC; duration_s is a safety timeout, not an estimate"}
        result["maximum_cycle_duration_s"]=result["duration_s"]
        result["estimated_cycle_duration_s"]=None
    elif c.get("lifetime",{}).get("enabled"):
        result["lifetime"]=dict(c["lifetime"],daily_duration_s=result["duration_s"],
            total_requested_duration_s=result["duration_s"]*c["lifetime"]["repeat_days"])
    for p in c["phases"]:
        if "data_drive" in p:
            from .data_drive import DataDriveProfile
            route=DataDriveProfile(p["data_drive"],c["vehicle"],c["seed"])
            result.update(distance_km=route.distance_km,drive_duration_s=route.duration_s,
                driving_event_summary=route.event_summary,driving_mode=p["data_drive"]["mode"])
        elif "drive_plan" in p:
            from .route import RouteProfile,driving_dynamics
            route=RouteProfile(p["drive_plan"],c["vehicle"])
            result.update(distance_km=route.distance_km,drive_duration_s=route.duration_s,
                legs=route.legs,dynamics=driving_dynamics())
    return result


def from_web(payload):
    """Keep the existing request/UI contract; replace only the physical plant.

    Stored JSON configurations still explicitly select their historical model.
    New requests use the M50T grouped DFN research preset and a separate
    ledger. Legacy battery configurations are rejected explicitly.
    """
    from .vehicle_calibration import calibrated_vehicle_overrides
    if not isinstance(payload,dict):
        raise ConfigError("조건 입력 항목을 확인하세요.")
    c = _from_web_request(payload,calibrated_vehicle_overrides(required=True))
    defaults = read_config(ROOT / "configs/m50t_dfn.json")
    for key in ("model", "parameter_set", "enable_sei", "cell_variation_enabled",
                "series_groups", "parallel_cells", "modules", "dfn_resolution",
                "dfn_parallel_workers", "dfn_series_zones", "dfn_parallel_representatives",
                "dfn_series_grouping", "dfn_mesh_profile", "dfn_power_tolerance_relative",
                "m50t_aging_reference_cell",
                "pack_max_discharge_a", "pack_max_charge_a", "voltage_guard_low_v",
                "voltage_guard_high_v", "heat_transfer_w_m2k", "bus_resistance_ohm"):
        c["battery"][key] = defaults["battery"][key]
    # Identity SOC display avoids transferring the OEM ID.3 reserve map.
    c["bms"].update(display_reserve_low_pct=0, display_reserve_high_pct=100)
    return validate_config(c)
