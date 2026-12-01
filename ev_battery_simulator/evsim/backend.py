"""M50T model identity and its ledger; legacy states are never relabelled."""
from pathlib import Path
from .config import ROOT


def is_dfn(config):
    return config.get("battery", {}).get("model") == "DFN"


def is_m50t(config):
    return config.get("battery", {}).get("parameter_set") == "M50T_COMPOSITE_DFN_RESEARCH"


def _require_m50t(config):
    if not is_m50t(config) or not is_dfn(config):
        raise ValueError("Unsupported legacy battery model; use a new M50T configuration and battery ID")


def history_db_path(config=None, explicit=None):
    if config is not None:
        _require_m50t(config)
    if explicit is not None:
        return Path(explicit)
    return ROOT / "history/m50t_dfn_batteries.sqlite3"


def history_compatibility(config):
    _require_m50t(config)
    from .m50t_reference import model_identity
    return model_identity(config)


def aging_truth(pack, config):
    _require_m50t(config)
    if not config.get("lifetime", {}).get("enabled", False):
        return None
    return dict(getattr(pack, "aging_diagnostics", {}),
                source="M50T_conditioned_measured_trajectory_projection",
                role="private_plant_parameters_not_BMS_SOH_or_RUL_truth",
                real_vehicle_lifetime_validated=False)
