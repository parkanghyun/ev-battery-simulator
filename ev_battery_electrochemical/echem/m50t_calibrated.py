"""Apply a frozen effective BOL fit without relabelling it as lifetime truth."""
import hashlib
import json
from pathlib import Path

from .m50t_candidate import build_candidate
from .parameters import bind_identity, parameter_hash


def build_calibrated_candidate(path):
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1 or document.get("rated_nominal_capacity_ah") != 5.0:
        raise ValueError("Expected an explicit rated5Ah effective initial-state artifact")
    p, identity = build_candidate()
    if parameter_hash(p) != document.get("base_parameter_sha256"):
        raise ValueError("M50T calibration prior/runtime hash differs; do not rewrite pins")
    updates = document.get("parameter_updates", {})
    required = {"Number of electrodes connected in parallel to make a cell",
                "Initial concentration in positive electrode [mol.m-3]"}
    if set(updates) != required:
        raise ValueError("Only the two frozen effective initial-state parameters may change")
    p.update(updates)
    if parameter_hash(p) != document.get("selected_parameter_sha256"):
        raise ValueError("Frozen effective parameters do not reproduce the fitted parameter hash")
    if float(p["Nominal cell capacity [A.h]"]) != 5.:
        raise ValueError("A capacity fit must not silently change the cell's rated Ah")
    identity.pop("parameter_sha256", None)
    identity.update(cell_name="M50T_target_effective_BOL_candidate",
        calibration_status="effective_C_RPT0_fit_with_documented_other_cell_errors_not_lifetime_validated",
        frozen_initial_state_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        calibration_scope=document.get("calibration_scope"),
        initial_fit_limitations=document.get("limitations"),
        original_BOL_screen_passed=document.get("original_BOL_screen_passed"))
    return p, bind_identity(p, identity)
