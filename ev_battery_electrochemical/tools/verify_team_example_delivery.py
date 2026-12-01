"""Check the two team example ZIP deliveries against their reference schemas."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
import math
from pathlib import Path
from zipfile import ZipFile


TIMESERIES = "timeseries.csv"
LABELS = "labels.csv"
DICTIONARY = "data_dictionary.csv"
CURVES = "ocv_reference_curves.csv"
TRUTH_FIELDS = (
    "truth_ocv_bulk_V", "truth_ne_avg_stoichiometry", "truth_pe_avg_stoichiometry",
)
CUMULATIVE_FIELDS = (
    "cum_charge_Ah", "cum_discharge_Ah", "cum_rest_time_s", "cum_high_temp_time_s",
    "cum_low_temp_charge_time_s", "cum_high_soc_time_s", "cum_efc",
)
REQUIRED_BMS_FIELDS = (
    "time_s", "abs_time_s", "voltage_V", "current_A", "surface_temp_C", "ambient_temp_C",
    "soc_estimate_pct", "c_rate_signed", *CUMULATIVE_FIELDS,
)
LLI_COMPONENTS = (
    "lli_sei_Ah", "lli_sei_crack_Ah", "lli_plating_irrev_Ah", "lli_lam_ne_Ah", "lli_lam_pe_Ah",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def number(value: str, label: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"Expected numeric {label}, got {value!r}") from error
    require(math.isfinite(result), f"Non-finite {label}")
    return result


def near(left: float, right: float, message: str) -> None:
    require(math.isclose(left, right, abs_tol=1e-8, rel_tol=1e-9), message)


def read_zip(path: Path) -> dict[str, tuple[list[str], list[dict]]]:
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), f"{path.name} has duplicate ZIP members")
        tables = {}
        for name in names:
            rows = csv.DictReader(StringIO(archive.read(name).decode("utf-8-sig"), newline=""))
            header = rows.fieldnames
            require(bool(header) and len(header) == len(set(header)), f"Invalid header in {name}")
            data = list(rows)
            require(all(None not in row and all(value is not None for value in row.values()) for row in data),
                    f"Rows in {name} have an incorrect number of fields")
            tables[name] = header, data
    return tables


def match_schema(expected: dict, actual: dict) -> None:
    require(actual.keys() == expected.keys(), "ZIP members do not match the supplied version")
    for name, (header, _) in expected.items():
        require(header == actual[name][0], f"{name} header does not match the supplied version")


def match_common(v1: dict, v2: dict) -> None:
    for name, (header, older) in v1.items():
        newer = v2[name][1]
        if name == DICTIONARY:
            keys = ("file", "column")
            indexed = {tuple(row[key] for key in keys): row for row in newer}
            require(len(indexed) == len(newer), "Duplicate version 2 data dictionary row")
            require(all(indexed.get(tuple(row[key] for key in keys)) == row for row in older),
                    "Version 2 changes common data dictionary rows")
        else:
            require(len(older) == len(newer), f"Versions have different row counts in {name}")
            for index, (row1, row2) in enumerate(zip(older, newer, strict=True), start=2):
                require(row1 == {key: row2[key] for key in header}, f"{name} common values differ at row {index}")


def verify_timeseries(v1: dict, v2: dict, scenarios: dict) -> tuple[dict, int]:
    old_header, _ = v1[TIMESERIES]
    new_header, rows = v2[TIMESERIES]
    require(tuple(key for key in new_header if key not in old_header) == TRUTH_FIELDS,
            "Version 2 adds unexpected columns to the training table")
    for row in v2[DICTIONARY][1]:
        if row["file"] == TIMESERIES.removesuffix(".csv") and "truth_" in row["column"]:
            require("입력 금지" in row["role"], f"Internal field has an unsafe input role: {row['column']}")
    require(all(not name.startswith(("truth_", "model_")) and name != "physical_parameters_json"
                for name in old_header), "Version 1 exposes internal model fields in the observation table")

    cells = {row["cell_id"]: number(row["nominal_capacity_Ah"], "nominal capacity")
             for row in v2["cells.csv"][1]}
    configs = {row["observation_config_id"] for row in v2["observation_configs.csv"][1]}
    require(bool(cells) and all(q > 0 for q in cells.values()), "Invalid cell capacity")
    require(len(cells) == len(v2["cells.csv"][1]), "Duplicate cell ID")
    require(len(configs) == len(v2["observation_configs.csv"][1]), "Duplicate observation configuration ID")
    require(bool(rows), "The generated packages have no observations")
    per_session = defaultdict(list)
    last_by_cell = {}
    for row in rows:
        cell = row["cell_id"]
        session_id = row["session_id"]
        scenario_id = row["scenario_id"]
        require(cell in cells and row["observation_config_id"] in configs and bool(session_id and scenario_id),
                "Timeseries row has missing or unlinked IDs")
        values = {key: number(row[key], key) for key in REQUIRED_BMS_FIELDS}
        for key in TRUTH_FIELDS:
            number(row[key], key)
        elapsed, absolute, amps = (values[key] for key in ("time_s", "abs_time_s", "current_A"))
        require(0 <= elapsed <= absolute and 0 <= values["soc_estimate_pct"] <= 100,
                "Invalid observation time or SOC")
        require(values["voltage_V"] > 0 and min(values["surface_temp_C"], values["ambient_temp_C"]) > -273.15,
                "Invalid observation voltage or temperature")
        near(values["c_rate_signed"], amps / cells[cell], "Signed C-rate disagrees with nominal capacity")
        near(values["cum_efc"], (values["cum_charge_Ah"] + values["cum_discharge_Ah"]) / (2 * cells[cell]),
             "Cumulative EFC disagrees with charge/discharge")
        direction = "CHG" if amps < -0.05 else "DCH" if amps > 0.05 else "REST"
        require(row["operating_state"] == direction, "Current and operating state disagree")
        require(all(values[key] >= 0 for key in CUMULATIVE_FIELDS), "Negative cumulative quantity")
        session = per_session[cell, session_id]
        if session:
            prior = session[-1]
            require(scenario_id == prior["scenario_id"] and elapsed > float(prior["time_s"]),
                    "Session mixes scenarios or contains non-increasing times")
            near(absolute - elapsed, float(prior["abs_time_s"]) - float(prior["time_s"]),
                 "Session and absolute time grids disagree")
        session.append(row)
        if cell in last_by_cell:
            prior = last_by_cell[cell]
            require(absolute >= prior["abs_time_s"], "Cell time runs backwards across sessions")
            require(all(values[key] >= prior[key] for key in CUMULATIVE_FIELDS),
                    "Cell counters reset or decrease across sessions")
        last_by_cell[cell] = values

    regen_sessions = 0
    for (cell, _), session in per_session.items():
        if "regen" not in session[0]["scenario_id"].casefold():
            continue
        discharge = next((index for index, row in enumerate(session) if row["operating_state"] == "DCH"), None)
        require(discharge is not None, "The regen session has no positive drive discharge")
        regen = next((index for index in range(discharge + 1, len(session))
                      if session[index]["operating_state"] == "CHG"), None)
        require(regen is not None, "The drive discharge is not followed by negative regen current")
        require(float(session[regen]["cum_charge_Ah"]) > float(session[regen - 1]["cum_charge_Ah"]),
                "Regen does not increase charge counter")
        start = float(session[0]["abs_time_s"])
        earlier_charging_sessions = [
            other for (other_cell, _), other in per_session.items()
            if other_cell == cell and "regen" not in other[0]["scenario_id"].casefold()
            and float(other[-1]["abs_time_s"]) <= start
            and any(row["operating_state"] == "CHG" for row in other)
        ]
        case = scenarios.get(session[0]["scenario_id"])
        if case is not None:
            duration = int(case["drive_end_s"]) - int(case["drive_start_s"])
            require(earlier_charging_sessions, "No earlier plug-in charge for the regen cell")
            charging = max(earlier_charging_sessions, key=lambda other: float(other[-1]["abs_time_s"]))
            plug_start = int(case["rest_before_charge_s"])
            plug_seconds = int(case["plug_charge_s"])
            plug = [row for row in charging if plug_start < float(row["time_s"]) <= plug_start + plug_seconds]
            require(plug_seconds > 0 and len(plug) == plug_seconds and float(session[-1]["time_s"]) == duration,
                    "Drive, regen or charger time range disagrees with the scenario parameters")
            require(all(row["operating_state"] == "CHG" for row in plug), "Plug-in interval has non-charging observations")
            for row in plug:
                near(float(row["current_A"]), -float(case["plug_charge_A"]), "Plug-in current disagrees with its setting")
        else:
            later_charge_after_rest = any(
                previous["operating_state"] == "REST" and current["operating_state"] == "CHG"
                for previous, current in zip(session[regen:], session[regen + 1:]))
            require(earlier_charging_sessions or later_charge_after_rest, "No distinct sustained charging sequence")
        regen_sessions += 1
    require(regen_sessions > 0, "No integrated charge/regen sequence found")
    return per_session, regen_sessions


def verify_labels(v2: dict, per_session: dict) -> tuple[int, dict, float]:
    initial_lithium = {row["cell_id"]: number(row["initial_cyclable_li_Ah"], "initial lithium")
                       for row in v2["cells.csv"][1]}
    by_time = {}
    residuals = []
    for row in v2[LABELS][1]:
        session_key = row["cell_id"], row["session_id"]
        require(session_key in per_session, "Label has no corresponding observation session")
        label_time = number(row["label_time_abs_s"], "label time")
        final_observation = float(per_session[session_key][-1]["abs_time_s"])
        label_type = row["label_type"]
        if label_type == "session_end":
            near(label_time, final_observation, "Session-end label has a different absolute time")
        else:
            require(label_type == "diagnostic" and label_time >= final_observation, "Invalid diagnostic label time")
        baseline = initial_lithium[row["cell_id"]]
        current_lithium = number(row["cyclable_li_Ah"], "cyclable lithium")
        loss = number(row["lli_total_Ah"], "total lithium loss")
        residual = number(row["lli_residual_Ah"], "lithium loss closure residual")
        parts = math.fsum(number(row[field], field) for field in LLI_COMPONENTS)
        require(min(baseline, current_lithium) > 0, "Invalid cyclable lithium")
        for actual, expected, detail in (
            (loss, baseline - current_lithium, "Lithium loss disagrees with cyclable inventory change"),
            (number(row["lli_pct"], "LLI"), 100 * loss / baseline, "LLI disagrees with its baseline"),
            (loss, parts + residual, "Lithium loss mechanisms and residual do not add to total"),
        ):
            require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9), detail)
        residuals.append(abs(residual))
        for quantity, fade in (("capacity", "capacity_fade_pct"), ("power", "power_fade_pct")):
            valid = row[f"{quantity}_diagnostic_valid"]
            value = row["diagnostic_capacity_Ah" if quantity == "capacity" else "diagnostic_power_W"]
            require(valid in ("0", "1"), f"Invalid {quantity} diagnostic flag")
            if valid == "1":
                require(label_type == "diagnostic" and bool(row["diagnostic_protocol_id"]),
                        f"Valid {quantity} diagnostic lacks protocol provenance")
                number(value, quantity)
                number(row[fade], fade)
            else:
                require(not value and not row[fade], f"Invalid {quantity} diagnostic has populated values")
        key = *session_key, label_time
        by_time.setdefault(key, set()).add(label_type)
    require({key[:2] for key in by_time} == set(per_session), "Missing a label for a generated session")
    return len(v2[LABELS][1]), by_time, max(residuals)


def verify_curves(v2: dict, labels: dict) -> int:
    by_curve = defaultdict(list)
    for row in v2[CURVES][1]:
        key = row["cell_id"], row["session_id"], number(row["label_time_abs_s"], "OCV label time")
        require(key in labels, "OCV curve has no matching label")
        method = row["curve_method"]
        require(method in ("pybamm_ocp_from_state", "pybamm_c25_clone"), "Unexpected OCV curve method")
        near(number(row["truth_ocv_V"], "OCV"), number(row["truth_pe_ocp_V"], "positive OCP")
             - number(row["truth_ne_ocp_V"], "negative OCP"), "OCV does not equal the OCP difference")
        by_curve[*key, method].append(number(row["soc_pct"], "OCV SOC"))
    require(bool(by_curve), "Version 2 has no generated reference OCV curves")
    for grid in by_curve.values():
        require(len(grid) > 1 and all(0 <= point <= 100 for point in grid) and len(grid) == len(set(grid)),
                "Invalid reference OCV SOC grid")
    return len(v2[CURVES][1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example_v1", type=Path)
    parser.add_argument("example_v2", type=Path)
    parser.add_argument("generated_v1", type=Path)
    parser.add_argument("generated_v2", type=Path)
    parser.add_argument("--scenario-parameters", type=Path,
                        help="Check the drive and plug-in intervals against their assigned controls")
    args = parser.parse_args()
    v1 = read_zip(args.generated_v1)
    v2 = read_zip(args.generated_v2)
    match_schema(read_zip(args.example_v1), v1)
    match_schema(read_zip(args.example_v2), v2)
    match_common(v1, v2)
    scenarios = {}
    if args.scenario_parameters is not None:
        with args.scenario_parameters.open(encoding="utf-8-sig", newline="") as stream:
            scenarios = {row["scenario_id"]: row for row in csv.DictReader(stream)}
    sessions, regen_sessions = verify_timeseries(v1, v2, scenarios)
    label_rows, labels, max_residual = verify_labels(v2, sessions)
    curve_rows = verify_curves(v2, labels)
    print(json.dumps({"timeseries_rows": len(v1[TIMESERIES][1]), "sessions": len(sessions),
                      "regen_sessions": regen_sessions, "labels": label_rows,
                      "v2_ocv_curve_rows": curve_rows, "max_abs_lli_residual_Ah": max_residual,
                      "common_values_match": True}))


if __name__ == "__main__":
    main()
