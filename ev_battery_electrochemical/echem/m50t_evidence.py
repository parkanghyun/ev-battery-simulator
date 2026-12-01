"""Bounded, source-bound measured M50T condition-curve lookups.

These functions expose measured capacity projections, not additive aging laws,
DFN SEI/plating calibration, or new real-world RUL ground truth. Runtime uses
only JSON and the Python standard library; HDF5 is an extraction dependency.
"""
from __future__ import annotations

from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path


DATASETS = Path(__file__).resolve().parents[1] / "datasets"


class EvidenceError(ValueError):
    """Measured evidence is missing, changed or outside its declared domain."""


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    def bad_constant(value):
        raise EvidenceError("Nonfinite JSON literal: " + value)
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad_constant)
    except (OSError, json.JSONDecodeError) as error:
        raise EvidenceError(f"Cannot read measured evidence {path}: {error}") from error


def _number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvidenceError(name + " must be finite numeric data")
    value = float(value)
    if minimum is not None and value < minimum:
        raise EvidenceError(name + " is below its allowed minimum")
    return value


def _vector(value, name):
    if not isinstance(value, list) or not value:
        raise EvidenceError(name + " must be a nonempty measured vector")
    return [_number(v, name) for v in value]


def _verified_table(folder, name):
    folder = Path(folder).resolve()
    report = _json(folder / "extraction_report.json")
    matches = [entry for entry in report.get("outputs", []) if entry.get("name") == name]
    if len(matches) != 1:
        raise EvidenceError("Missing unique extraction receipt for " + name)
    target = folder / name
    try:
        actual = file_sha256(target)
    except OSError as error:
        raise EvidenceError("Missing measured table " + str(target)) from error
    if actual != matches[0].get("sha256"):
        raise EvidenceError("Measured table checksum mismatch: " + name)
    document = _json(target)
    if document.get("schema_version") != 1:
        raise EvidenceError("Unsupported measured-table schema")
    return document, {"path": str(target), "sha256": actual,
                      "extraction_report_sha256": file_sha256(folder / "extraction_report.json")}


def _interpolate(x, y, at):
    if len(x) != len(y) or len(x) < 2 or any(b <= a for a, b in zip(x, x[1:])):
        raise EvidenceError("Measured interpolation axis must strictly increase and align")
    if not x[0] <= at <= x[-1]:
        raise EvidenceError(f"Query{at} outside measured domain[{x[0]},{x[-1]}]; extrapolation disabled")
    right = bisect_left(x, at)
    if right < len(x) and at == x[right]:
        return y[right], right, right
    left = right - 1
    weight = (at - x[left]) / (x[right] - x[left])
    return y[left] + weight * (y[right] - y[left]), left, right


class M50TEvidence:
    """Read-only projections for exact measured temperature/SOC/cell conditions.

    No method combines calendar and cycling losses or modifies a DFN state.
    """

    def __init__(self, calendar_root=None, cycling_root=None):
        self.calendar_root = Path(calendar_root) if calendar_root is not None else DATASETS / "m50t_calendar"
        self.cycling_root = Path(cycling_root) if cycling_root is not None else DATASETS / "m50t_cycling"

    def calendar_state(self, temperature_c, soc_pct, days):
        temperature = _number(temperature_c, "storage temperature")
        soc = _number(soc_pct, "storageSOC", 0)
        at = _number(days, "calendar days", 0)
        table, artifact = _verified_table(self.calendar_root, "calendar_loss_table.json")
        source = table.get("source", {})
        for key, filename in (("source_capacity_mat_sha256", "RPT_analysis_data.mat"),
                              ("source_lam_mat_sha256", "RPTx_analysis_data.mat")):
            raw = self.calendar_root / "source" / filename
            if not raw.is_file() or file_sha256(raw) != source.get(key):
                raise EvidenceError("Measured calendar raw-source checksum mismatch: " + filename)
        matches = [curve for curve in table.get("curves", [])
                   if curve.get("storage_temperature_c") == temperature
                   and curve.get("storage_soc_pct") == soc]
        if len(matches) != 1:
            raise EvidenceError("No exact measured temperature/SOC condition; automatic mixing disabled")
        curve = matches[0]
        x = _vector(curve.get("time_days"), "calendar days")
        q = _vector(curve.get("capacity_mean_ah"), "capacity mean")
        sd = _vector(curve.get("capacity_std_ah"), "capacity standard deviation")
        if any(v <= 0 for v in q) or any(v < 0 for v in sd) or len(sd) != len(x):
            raise EvidenceError("Invalid measured capacity or spread")
        q0 = _number(curve.get("baseline_capacity_ah"), "reference capacity", 0)
        if q0 == 0 or q0 != q[0]:
            raise EvidenceError("Capacity normalization must use first measured condition mean")
        capacity, left, right = _interpolate(x, q, at)
        spread, _, _ = _interpolate(x, sd, at)
        included = curve.get("author_capacity_fit_included", [])
        if len(included) != len(x) or any(type(v) is not bool for v in included):
            raise EvidenceError("Author fitting-mask alignment changed")
        return {"kind": "measured_calendar_condition_projection",
            "cell_model": table.get("cell_model"), "condition_id": curve.get("condition_id"),
            "query": {"storage_temperature_c": temperature, "storage_soc_pct": soc, "days": at},
            "capacity_ah": capacity, "capacity_retention_fraction": capacity / q0,
            "capacity_loss_fraction": 1 - capacity / q0, "reference_capacity_ah": q0,
            "replicate_capacity_std_ah_interpolated": spread,
            "replicate_count_at_condition_start": curve.get("replicate_count_at_condition_start"),
            "bracketing_days": [x[left], x[right]], "exact_measured_sample": left == right,
            "author_fit_included_at_brackets": [included[left], included[right]],
            "raw_recovery_or_noise_preserved": True, "extrapolated": False,
            "dynamic_temperature_soc_history_validated": False,
            "not_real_world_rul_ground_truth": True, "additive_with_other_total_losses": False,
            "is_bms_soh_estimate": False, "export_as_raw_or_training_truth_label": False,
            "role": "internal_property_reference_or_condition_comparison_only",
            "mechanistic_sei_or_plating_inference": False,
            "source": source, "artifact": artifact, "notes": curve.get("notes", [])}

    def cycling_state(self, source, cell_id, *, efc=None, days=None, cycles=None):
        """Project one measured cell curve along exactly one available axis.

        Cycling schema is a versioned source-bound table; source/cell identity
        is preserved and incompatible EFC definitions are never merged.
        """
        if not isinstance(source, str) or not source.strip() or not isinstance(cell_id, str) or not cell_id.strip():
            raise EvidenceError("Explicit source and measured cell_id required")
        requested = [(key, val) for key, val in (("efc", efc), ("days", days), ("cycles", cycles)) if val is not None]
        if len(requested) != 1:
            raise EvidenceError("Select exactly one measured cycling axis: efc,days orcycles")
        axis, at = requested[0]
        at = _number(at, axis, 0)
        table, artifact = _verified_table(self.cycling_root, "cycling_loss_table.json")
        aliases = {table.get("dataset_id")}
        if table.get("dataset_id") == "kirkaldy2024_m50t_cycling":
            aliases.update(("kirkaldy2024", "kirkaldy"))
        if source not in aliases:
            raise EvidenceError("Selected source does not match the measured cycling dataset")
        matches = [curve for curve in table.get("curves", []) if curve.get("cell_id") == cell_id]
        if len(matches) != 1:
            raise EvidenceError("Unknown or ambiguous measured source/cell identity")
        curve = matches[0]
        points = curve.get("points", [])
        if not isinstance(points, list) or not points or any(axis not in p or p[axis] is None for p in points):
            raise EvidenceError("Selected cycling axis was not measured or not reconstructable")
        raw_relative = curve.get("source_file")
        if not isinstance(raw_relative, str) or not raw_relative:
            raise EvidenceError("Measured cycling raw-source path required")
        raw_path = (self.cycling_root / raw_relative).resolve()
        if not raw_path.is_relative_to(self.cycling_root.resolve()) or not raw_path.is_file():
            raise EvidenceError("Measured cycling raw-source path missing or outside dataset")
        if file_sha256(raw_path) != curve.get("source_sha256"):
            raise EvidenceError("Measured cycling raw-source checksum mismatch")
        x = _vector([p[axis] for p in points], axis)
        q = _vector([p.get("capacity_ah") for p in points], "measured cycling capacity")
        if any(v <= 0 for v in q):
            raise EvidenceError("Measured capacities must be positive")
        capacity, left, right = _interpolate(x, q, at)
        q0 = _number(curve.get("bol_capacity_ah"), "cycling reference capacity", 0)
        if q0 <= 0 or q0 != q[0]:
            raise EvidenceError("Native first measured cycling reference capacity required")
        resistance = None
        if all(points[i].get("resistance_ohm") is not None for i in (left, right)):
            rv = [points[i]["resistance_ohm"] for i in (left, right)]
            for value in rv:
                _number(value, "measured resistance", 0)
            resistance = rv[0] if left == right else rv[0] + (at - x[left]) / (x[right] - x[left]) * (rv[1] - rv[0])
        axis_definition = {"efc": table.get("efc_definition"),
            "days": table.get("units", {}).get("days"),
            "cycles": table.get("units", {}).get("cycles")}[axis]
        return {"kind": "measured_cycling_cell_projection", "source_id": source, "cell_id": cell_id,
            "query": {axis: at}, "capacity_ah": capacity,
            "capacity_retention_fraction": capacity / q0, "capacity_loss_fraction": 1 - capacity / q0,
            "reference_capacity_ah": q0, "bracketing_axis_values": [x[left], x[right]],
            "exact_measured_sample": left == right, "axis_definition": axis_definition,
            "resistance_ohm": resistance, "resistance_basis": curve.get("resistance_basis"),
            "condition": {key: curve.get(key) for key in ("experiment_id", "temperature_setpoint_c", "soc_low_pct", "soc_high_pct", "charge_c_rate", "discharge_profile")},
            "source": table.get("source", {}), "raw_source_sha256": curve.get("source_sha256"),
            "artifact": artifact, "extrapolated": False, "raw_recovery_or_noise_preserved": True,
            "not_real_world_rul_ground_truth": True, "additive_with_other_total_losses": False,
            "is_bms_soh_estimate": False, "export_as_raw_or_training_truth_label": False,
            "role": "internal_property_reference_or_condition_comparison_only",
            "mechanistic_sei_or_plating_inference": False,
            "notes": [table.get(key) for key in ("scope", "calendar_double_count_warning", "interpolation_warning", "dma_warning") if table.get(key)]}


def calendar_state(temperature_c, soc_pct, days):
    return M50TEvidence().calendar_state(temperature_c, soc_pct, days)


def cycling_state(source, cell_id, *, efc=None, days=None, cycles=None):
    return M50TEvidence().cycling_state(source, cell_id, efc=efc, days=days, cycles=cycles)
