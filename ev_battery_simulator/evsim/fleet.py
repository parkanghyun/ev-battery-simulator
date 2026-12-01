"""Saved fleet scenarios; physical state stays in the existing battery ledger."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile

from .config import ConfigError, ROOT
from .web_config import from_web

MAX_VEHICLES = 100
PROFILE_PATH = ROOT / "history" / "fleet_profiles.json"
VEHICLE_FILES = frozenset({
    "report.html", "team_data/raw_input.csv", "team_data/metadata.json",
    "team_data/model_contract.json", "team_data/vehicle_identity.json",
    "team_data/observation_analysis.json",
})
FLEET_FILES = frozenset({
    "report.html", "team_data/raw_input.csv",
    "team_data/fleet_manifest.json", "team_data/fleet_csv.zip",
})
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}", re.ASCII)
_RESERVED = re.compile(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", re.I)


def identifier(value, label):
    if not isinstance(value, str) or not _ID.fullmatch(value) or _RESERVED.fullmatch(value):
        raise ConfigError(f"{label}: 영문·숫자·밑줄·하이픈 1~64자를 사용하세요.")
    return value


def validate_fleet(spec):
    if not isinstance(spec, dict) or set(spec) != {"kind", "schema_version", "fleet_name", "vehicles"}:
        raise ConfigError("플릿 설정 형식이 올바르지 않습니다.")
    if spec["kind"] != "fleet_request" or type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ConfigError("지원하지 않는 플릿 설정 버전입니다.")
    name = spec["fleet_name"]
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise ConfigError("플릿 이름은 1~80자로 입력하세요.")
    vehicles = spec["vehicles"]
    if not isinstance(vehicles, list) or not 1 <= len(vehicles) <= MAX_VEHICLES:
        raise ConfigError(f"플릿에는 1~{MAX_VEHICLES}대의 차량을 등록할 수 있습니다.")
    ids, batteries = set(), set()
    for index, item in enumerate(vehicles, 1):
        if not isinstance(item, dict) or set(item) != {"vehicle_id", "name", "enabled", "request"}:
            raise ConfigError(f"{index}번 차량 설정 형식이 올바르지 않습니다.")
        identity = identifier(item["vehicle_id"], "차량 ID")
        if identity.casefold() in ids:
            raise ConfigError("차량 ID가 중복됩니다. 각 차량에 다른 ID를 지정하세요.")
        ids.add(identity.casefold())
        if not isinstance(item["name"], str) or not 1 <= len(item["name"].strip()) <= 60:
            raise ConfigError(f"{identity}: 차량 이름은 1~60자로 입력하세요.")
        if type(item["enabled"]) is not bool:
            raise ConfigError(f"{identity}: 실행 선택값이 올바르지 않습니다.")
        request = item["request"]
        if not isinstance(request, dict) or request.get("interface_version") != 4:
            raise ConfigError(f"{identity}: 사이클 운전 조건을 입력하세요.")
        config = from_web(request)
        if not config.get("cycling") or not config.get("lifetime", {}).get("enabled"):
            raise ConfigError(f"{identity}: 차량별 이력 저장을 켜야 합니다.")
        battery = identifier(config["lifetime"]["battery_id"], "배터리 ID")
        if battery.casefold() in batteries:
            raise ConfigError("배터리 ID가 중복됩니다. 차량별 이력이 섞이지 않도록 다른 이름을 사용하세요.")
        batteries.add(battery.casefold())
    clean = deepcopy(spec)
    clean["fleet_name"] = name.strip()
    for item in clean["vehicles"]:
        item["name"] = item["name"].strip()
    return clean


def default_fleet():
    base = dict(interface_version=4, driving_mode="urban", distance_km=10,
        speed_kph=50, park_time=0, park_unit="minutes", temperature_c=25,
        initial_soc_pct=60, hard_acceleration_count=0, hard_braking_count=0,
        seed=42, lifetime_enabled=True, cycle_count=1, discharge_stop_mode="distance",
        lower_soc_pct=20, upper_soc_pct=60, post_charge_rest_minutes=0,
        charge_kw=7, charger_type="AC")
    examples = [
        ("도심 기본", {}),
        ("고속도로", dict(driving_mode="highway", distance_km=20, speed_kph=90,
                           charge_kw=30, charger_type="DC")),
        ("급가감속", dict(driving_mode="general", speed_kph=70,
                           hard_acceleration_count=3, hard_braking_count=4)),
        ("고온 주차", dict(distance_km=8, temperature_c=35, park_time=120)),
        ("저온 운행", dict(driving_mode="general", distance_km=12, speed_kph=60,
                           temperature_c=5, park_time=30, charge_kw=20, charger_type="DC")),
    ]
    vehicles = []
    for index, (name, overrides) in enumerate(examples, 1):
        request = dict(base, **overrides, battery_id=f"fleet_ev_{index:03d}")
        vehicles.append(dict(vehicle_id=f"EV-{index:03d}", name=name, enabled=True, request=request))
    return validate_fleet(dict(kind="fleet_request", schema_version=1,
                               fleet_name="뽀삐 가상 플릿", vehicles=vehicles))


def default_studio_fleet():
    """Start with one vehicle; retain the five-example factory for references."""
    spec = default_fleet()
    spec["vehicles"] = spec["vehicles"][:1]
    spec["vehicles"][0]["name"] = "차량 1"
    return spec


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="."+path.name+".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.isfile(temporary):
            os.unlink(temporary)


class FleetProfiles:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else PROFILE_PATH

    def load(self):
        if not self.path.exists():
            return default_studio_fleet()
        try:
            return validate_fleet(json.loads(self.path.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError, TypeError) as exc:
            raise ConfigError(f"저장된 플릿 설정을 읽지 못했습니다: {exc}") from exc

    def save(self, spec):
        clean = validate_fleet(spec)
        write_json_atomic(self.path, clean)
        return clean


def public_fleet_file(relative):
    """Only exact public artifacts; never expose checkpoints, configs or paths."""
    if relative in FLEET_FILES:
        return True
    parts = relative.split("/")
    if len(parts) < 3 or parts[0] != "vehicles":
        return False
    try:
        identifier(parts[1], "vehicle_id")
    except ConfigError:
        return False
    return "/".join(parts[2:]) in VEHICLE_FILES
