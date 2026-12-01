"""Released vehicle-demand calibrations for the DFN simulators."""
from copy import deepcopy
import hashlib
import json
from .config import ROOT, ConfigError, M50T_DEMAND_MODEL_ID

CALIBRATION_FILE = ROOT / "calibration/m50t_vehicle_load.json"


def vehicle_calibration_path(root, model_id):
    filename = CALIBRATION_FILE.name if model_id == M50T_DEMAND_MODEL_ID else "dfn_vehicle_load.json"
    return root / "calibration" / filename


def calibrated_vehicle_overrides(required=False):
    if not CALIBRATION_FILE.exists():
        if required:
            raise ConfigError("DFN 차량 보정 파일이 없습니다. 프로젝트의 calibration 폴더를 함께 복사하세요.")
        return None
    payload=CALIBRATION_FILE.read_bytes()
    record=json.loads(payload.decode("utf-8-sig"))
    if (record.get("accepted") is not True or record.get("schema_version") != 1
            or record.get("model_id") != M50T_DEMAND_MODEL_ID
            or record.get("vehicle_overrides", {}).get("power_model", {}).get("model_id") != M50T_DEMAND_MODEL_ID):
        raise ConfigError("DFN vehicle calibration has not been released")
    overrides=deepcopy(record["vehicle_overrides"])
    overrides["power_model"]["calibration_sha256"]=hashlib.sha256(payload).hexdigest()
    # This is a driving fit. Retain the separately established pre-migration
    # charge/rest baseline rather than silently calibrating charging on trips.
    previous=json.loads((ROOT/"calibration/id3_realistic_vehicle.json").read_text(encoding="utf-8"))
    overrides["power_model"]["non_drive_auxiliary_power_w"]=previous["vehicle_overrides"]["auxiliary_power_w"]
    return overrides


def auxiliary_power_for_mode(vehicle,mode):
    if mode!="drive":
        return vehicle.get("power_model",{}).get("non_drive_auxiliary_power_w",vehicle["auxiliary_power_w"])
    return vehicle["auxiliary_power_w"]
