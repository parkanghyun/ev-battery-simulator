"""Verify the short team CSV export against its schema and native cycle artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import file_digest
from itertools import zip_longest
import json
import math
from pathlib import Path


INTEGRATED = "pybamm_training_integrated.csv"
LEGACY = "timeseries.csv.gz"
NULL_FIELDS = (
    "surface_temp_C", "cum_high_temp_time_s", "cum_low_temp_charge_time_s",
    "cum_high_soc_time_s", "diagnostic_capacity_Ah", "capacity_fade_pct",
    "diagnostic_power_W", "power_fade_pct", "diagnostic_protocol_id",
)
VALIDITY_FIELDS = ("capacity_diagnostic_valid", "power_diagnostic_valid")
METADATA_FIELDS = ("model_options_json", "physical_parameters_json")
IDENTIFICATION_FIELDS = ("cell_id", "session_id", "sample_id", "scenario_id", "parameter_group_id",
                         "pybamm_version", "observation_config_id")
DIRECT_FIELDS = {
    "time_s": "time_s",
    "voltage_V": "voltage_v",
    "current_A": "current_a",
    "model_voltage_V": "voltage_v",
    "model_cell_temp_C": "cell_temperature_c",
    "plated_li_concentration_mol_m3": "plated_li_mol_m3",
    "dead_li_concentration_mol_m3": "dead_li_mol_m3",
    "negative_crack_length_m": "negative_crack_length_m",
    "ne_porosity": "negative_porosity",
    "lam_ne_pct": "lam_ne_pct",
    "lam_pe_pct": "lam_pe_pct",
}


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def near(actual: float, expected: float, detail: str, *, abs_tol: float = 1e-12) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=abs_tol), detail)


def verify(template: Path, output: Path) -> dict:
    with template.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        require(len(header) == len(set(header)) == 68 and next(rows, None) is None,
                "Expected the header-only 68-column team template")
    numeric_fields = [key for key in header if key not in {
        *NULL_FIELDS, *METADATA_FIELDS, *IDENTIFICATION_FIELDS, "operating_state", "model_surface_temp_K",
    }]

    with (output / "conditions.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    case_ids = {case["case_id"] for case in cases}
    require(bool(case_ids) and len(case_ids) == len(cases), "Missing or duplicate case IDs")

    expected_rows = Counter()
    expected_ah = {case_id: [0.0, 0.0] for case_id in case_ids}
    nominal_capacity_ah = {}
    with (output / "cycles.csv").open(encoding="utf-8-sig", newline="") as stream:
        for cycle in csv.DictReader(stream):
            case_id = cycle["case_id"]
            expected_rows[case_id] += int(cycle["sample_rows"])
            if cycle["status"] == "completed":
                charge_ah, discharge_ah = expected_ah[case_id]
                expected_ah[case_id] = [charge_ah + float(cycle["charge_ah"]),
                                        discharge_ah + float(cycle["discharge_ah"])]
                nominal = float(cycle["nominal_capacity_ah"])
                require(nominal > 0 and nominal == nominal_capacity_ah.setdefault(case_id, nominal),
                        f"Invalid nominal capacity for {case_id}")
            else:
                require(int(cycle["sample_rows"]) == 0, f"Failed cycle of {case_id} has export rows")

    seen = set()
    emitted_rows = Counter()
    totals = {}
    cumulative_rest = {}
    previous_time = {}
    plain = output / INTEGRATED
    integrated_file = (plain.open(encoding="utf-8-sig", newline="") if plain.exists()
                       else gzip.open(output / (INTEGRATED + ".gz"), "rt", encoding="utf-8-sig", newline=""))
    with (
        integrated_file as integrated,
        gzip.open(output / LEGACY, "rt", encoding="utf-8-sig", newline="") as legacy,
    ):
        projected = csv.DictReader(integrated)
        native = csv.DictReader(legacy)
        require(projected.fieldnames == header, "Integrated header does not match the team template")
        for line, (row, original) in enumerate(zip_longest(projected, native), start=2):
            require(row is not None and original is not None, "Legacy and integrated row counts differ")
            require(None not in row and all(value is not None for value in row.values()),
                    f"Integrated row {line} has an incorrect number of fields")
            case_id = original["case_id"]
            require(case_id in case_ids and row["scenario_id"] == case_id, f"Scenario differs at row {line}")
            require(bool(row["sample_id"]) and row["sample_id"] not in seen, f"Invalid sample ID at row {line}")
            seen.add(row["sample_id"])
            emitted_rows[case_id] += 1
            require(all(row[key] for key in ("cell_id", "session_id", "parameter_group_id", "pybamm_version")),
                    f"Missing source identification at row {line}")
            require(row["observation_config_id"].startswith("synthetic_dfn"), f"Unmarked synthetic row {line}")
            for name in METADATA_FIELDS:
                require(isinstance(json.loads(row[name]), dict), f"Expected a JSON object in {name} at row {line}")
            require(all(math.isfinite(float(row[key])) for key in numeric_fields), f"Non-finite field at row {line}")
            for name, source in DIRECT_FIELDS.items():
                require(float(row[name]) == float(original[source]), f"{name} differs at row {line}")
            require(row["operating_state"] == original["phase"], f"Phase differs at row {line}")
            near(float(row["soc_estimate_pct"]), float(original["soc"]) * 100, f"SOC units at row {line}")
            near(float(row["sei_thickness_m"]), float(original["sei_thickness_nm"]) * 1e-9,
                 f"SEI thickness units at row {line}", abs_tol=1e-18)
            near(float(row["sei_loss_Ah"]) + float(row["sei_crack_loss_Ah"]), float(original["sei_loss_Ah"]),
                 f"SEI loss components differ at row {line}")
            require(all(row[name] == "" for name in NULL_FIELDS), f"Undefined fields populated at row {line}")
            require(all(row[name] == "0" for name in VALIDITY_FIELDS), f"Invalid diagnostic flag at row {line}")
            if row["model_surface_temp_K"]:
                near(float(row["model_surface_temp_K"]), float(row["ambient_temp_C"]) + 273.15,
                     f"Unexpected model surface proxy at row {line}")
            time_s = float(row["time_s"])
            first_sample = case_id not in previous_time
            before = previous_time.get(case_id, time_s)
            require((first_sample and time_s == 0) or time_s > before, f"Invalid time at row {line}")
            elapsed = time_s - before
            previous_time[case_id] = time_s
            charge_ah, discharge_ah = float(row["cum_charge_Ah"]), float(row["cum_discharge_Ah"])
            before_charge, before_discharge = totals.get(case_id, (0.0, 0.0))
            current = float(row["current_A"])
            # Legacy rows at phase boundaries belong to the just-completed phase,
            # so the interval joining two rows has the current of its right row.
            near(charge_ah, before_charge + max(-current, 0.0) * elapsed / 3600,
                 f"Invalid cumulative charge at row {line}")
            near(discharge_ah, before_discharge + max(current, 0.0) * elapsed / 3600,
                 f"Invalid cumulative discharge at row {line}")
            near(float(row["c_rate_signed"]), current / nominal_capacity_ah[case_id], f"Incorrect C-rate at row {line}")
            rest = cumulative_rest.get(case_id, 0.0) + (elapsed if current == 0 else 0.0)
            near(float(row["cum_rest_time_s"]), rest, f"Invalid cumulative rest at row {line}")
            cumulative_rest[case_id] = rest
            totals[case_id] = charge_ah, discharge_ah

    require(bool(seen), "The verification requires at least one completed cycle")
    require(emitted_rows == expected_rows, "Export counts do not match native completed cycles")
    for case_id, values in totals.items():
        for actual, expected in zip(values, expected_ah[case_id], strict=True):
            near(actual, expected, f"Cumulative charge/discharge Ah disagrees for {case_id}")
    return {"columns": len(header), "rows": len(seen), "scenarios": len(emitted_rows)}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resumed", type=Path)
    args = parser.parse_args()
    receipt = verify(args.template, args.output)
    if args.resumed is not None:
        integrated_name = INTEGRATED if (args.output / INTEGRATED).exists() else INTEGRATED + ".gz"
        for name in (integrated_name, LEGACY, "cycles.csv", "conditions.csv"):
            require(sha256(args.output / name) == sha256(args.resumed / name), f"Resume differs: {name}")
        receipt["resumed_outputs_identical"] = True
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
