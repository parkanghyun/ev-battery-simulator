"""Process-local verified cycling projections for isolated M50T studies."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .m50t_evidence import EvidenceError, _interpolate, _number, _vector, file_sha256


def _json(path, data):
    def bad_constant(value):
        raise EvidenceError("Nonfinite JSON literal: " + value)
    try:
        return json.loads(data.decode("utf-8"), parse_constant=bad_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceError(f"Cannot read measured evidence {path}: {error}") from error


def _verified_table_snapshot(folder, name):
    folder = Path(folder).resolve()
    report_path = folder / "extraction_report.json"
    try:
        report_bytes = report_path.read_bytes()
    except OSError as error:
        raise EvidenceError(f"Cannot read measured evidence {report_path}: {error}") from error
    report = _json(report_path, report_bytes)
    matches = [entry for entry in report.get("outputs", []) if entry.get("name") == name]
    if len(matches) != 1:
        raise EvidenceError("Missing unique extraction receipt for " + name)
    target = folder / name
    try:
        data = target.read_bytes()
    except OSError as error:
        raise EvidenceError("Missing measured table " + str(target)) from error
    actual = hashlib.sha256(data).hexdigest()
    if actual != matches[0].get("sha256"):
        raise EvidenceError("Measured table checksum mismatch: " + name)
    document = _json(target, data)
    if document.get("schema_version") != 1:
        raise EvidenceError("Unsupported measured-table schema")
    return document, {"path": str(target), "sha256": actual,
                      "extraction_report_sha256": hashlib.sha256(report_bytes).hexdigest()}


def bind_cycling_curve(evidence, source, cell_id):
    """Verify and snapshot one source curve at study start or resume."""
    if not isinstance(source, str) or not source.strip() or not isinstance(cell_id, str) or not cell_id.strip():
        raise EvidenceError("Explicit source and measured cell_id required")
    table, artifact = _verified_table_snapshot(evidence.cycling_root, "cycling_loss_table.json")
    aliases = {table.get("dataset_id")}
    if table.get("dataset_id") == "kirkaldy2024_m50t_cycling":
        aliases.update(("kirkaldy2024", "kirkaldy"))
    if source not in aliases:
        raise EvidenceError("Selected source does not match the measured cycling dataset")
    matches = [curve for curve in table.get("curves", []) if curve.get("cell_id") == cell_id]
    if len(matches) != 1:
        raise EvidenceError("Unknown or ambiguous measured source/cell identity")
    curve = matches[0]
    raw_relative = curve.get("source_file")
    if not isinstance(raw_relative, str) or not raw_relative:
        raise EvidenceError("Measured cycling raw-source path required")
    raw_path = (evidence.cycling_root / raw_relative).resolve()
    if not raw_path.is_relative_to(evidence.cycling_root.resolve()) or not raw_path.is_file():
        raise EvidenceError("Measured cycling raw-source path missing or outside dataset")
    if file_sha256(raw_path) != curve.get("source_sha256"):
        raise EvidenceError("Measured cycling raw-source checksum mismatch")
    return VerifiedCyclingCurve(source, cell_id, table, curve, artifact)


def _cycling_query(efc, days, cycles):
    requested = [(key, val) for key, val in (("efc", efc), ("days", days), ("cycles", cycles)) if val is not None]
    if len(requested) != 1:
        raise EvidenceError("Select exactly one measured cycling axis: efc,days orcycles")
    axis, at = requested[0]
    return axis, _number(at, axis, 0)


def _cycling_points(curve, axis):
    points = curve.get("points", [])
    if not isinstance(points, list) or not points or any(axis not in p or p[axis] is None for p in points):
        raise EvidenceError("Selected cycling axis was not measured or not reconstructable")
    return points


class VerifiedCyclingCurve:
    """Process-local snapshot of one verified measured cycling curve."""

    def __init__(self, source, cell_id, table, curve, artifact):
        self._source_id = source
        self._cell_id = cell_id
        self._table = table
        self._curve = curve
        self._artifact = artifact
        self._axes = {}

    def state(self, *, efc=None, days=None, cycles=None):
        return self._evaluate(*_cycling_query(efc, days, cycles))

    def _axis_data(self, axis):
        if axis not in self._axes:
            points = _cycling_points(self._curve, axis)
            x = _vector([p[axis] for p in points], axis)
            q = _vector([p.get("capacity_ah") for p in points], "measured cycling capacity")
            if any(v <= 0 for v in q):
                raise EvidenceError("Measured capacities must be positive")
            self._axes[axis] = (points, x, q)
        return self._axes[axis]

    def _evaluate(self, axis, at):
        points, x, q = self._axis_data(axis)
        capacity, left, right = _interpolate(x, q, at)
        table, curve = self._table, self._curve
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
        return deepcopy({"kind": "measured_cycling_cell_projection", "source_id": self._source_id, "cell_id": self._cell_id,
            "query": {axis: at}, "capacity_ah": capacity,
            "capacity_retention_fraction": capacity / q0, "capacity_loss_fraction": 1 - capacity / q0,
            "reference_capacity_ah": q0, "bracketing_axis_values": [x[left], x[right]],
            "exact_measured_sample": left == right, "axis_definition": axis_definition,
            "resistance_ohm": resistance, "resistance_basis": curve.get("resistance_basis"),
            "condition": {key: curve.get(key) for key in ("experiment_id", "temperature_setpoint_c", "soc_low_pct", "soc_high_pct", "charge_c_rate", "discharge_profile")},
            "source": table.get("source", {}), "raw_source_sha256": curve.get("source_sha256"),
            "artifact": self._artifact, "extrapolated": False, "raw_recovery_or_noise_preserved": True,
            "not_real_world_rul_ground_truth": True, "additive_with_other_total_losses": False,
            "is_bms_soh_estimate": False, "export_as_raw_or_training_truth_label": False,
            "role": "internal_property_reference_or_condition_comparison_only",
            "mechanistic_sei_or_plating_inference": False,
            "notes": [table.get(key) for key in ("scope", "calendar_double_count_warning", "interpolation_warning", "dma_warning") if table.get(key)]})
