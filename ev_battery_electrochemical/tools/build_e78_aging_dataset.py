"""Extract selected measured E78 checkups into a provenance-bound scenario dataset."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from echem.data_e78 import parse_e78_checkup


def main() -> int:
    base = ROOT / "datasets/raw_e78_aging"
    manifest = json.loads((base / "downloads.json").read_text(encoding="utf-8"))
    profiles = {"commuter": [], "highway": [], "constant_1c": []}
    output = ROOT / "datasets/e78_aging_checkups.json"
    previous = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {"profiles": {}}
    cached = {row["source"]["sha256"]: row for profile in previous["profiles"].values() for row in profile["records"]}
    errors = []
    mapping = {"commuter_scenario": "commuter", "highway_scenario": "highway", "1C1C_cycling": "constant_1c"}
    for source in manifest["files"]:
        name = source["source_path"]
        match = re.search(r"_CU_(\d+)\.txt$", name)
        if match is None:
            continue
        try:
            if source["sha256"] in cached:
                record = dict(cached[source["sha256"]])
                record["source"] = source
                profiles[mapping[name.split("/")[0]]].append(record)
                continue
            data = parse_e78_checkup(source["local_path"], expected_sha256=source["sha256"], qv_sample_period_s=600, pulse_sample_period_s=1)
            cap = next(x for x in data["capacities"] if x["protocol_line"] == 5)
            pulse = next(x for x in data["hppc_pulses"] if x["protocol_line"] == 61)
            record = {
                "checkup_number": int(match[1]), "timestamp_local_unspecified": data["start_time_local_iso"],
                "capacity_ah": cap["capacity_ah"],
                "dc_resistance_20s_charge_ohm": pulse["dc_resistance_20s_ohm"],
                "dc_resistance_10s_charge_ohm": pulse["dc_resistance_10s_ohm"],
                "capacity_temperature_c": cap["conditions"]["temperature_c"],
                "pulse_temperature_c": pulse["conditions"]["temperature_c"],
                "capacity_integral_vs_instrument_ah": cap["capacity_ah"] - cap["instrument_ah_step"]["discharge_positive_difference_ah"],
                "source": source,
            }
            profiles[mapping[name.split("/")[0]]].append(record)
            print(json.dumps({"file": name, "capacity_ah": record["capacity_ah"], "resistance_20s_charge_ohm": record["dc_resistance_20s_charge_ohm"]}), flush=True)
        except Exception as exc:
            errors.append({"file": name, "error": str(exc)})
            print(json.dumps(errors[-1]), flush=True)
    conditions = {
        "commuter": {"soc_window_pct": [72, 80], "charge": "11 kW AC vehicle-equivalent", "checkup_every_protocol_cycles": 200},
        "highway": {"soc_window_pct": [20, 100], "charge": "alternating 100 kW DC vehicle-equivalent to 80% and 11 kW AC to 100%", "checkup_every_protocol_cycles": 50},
        "constant_1c": {"soc_window_basis": "voltage 3.25-4.19 V, not prescribed exact stoichiometric SOC", "charge": "78 A CCCV", "checkup_every_protocol_cycles": 100},
    }
    for name, records in profiles.items():
        records.sort(key=lambda r: r["timestamp_local_unspecified"])
        if not records or records[0]["checkup_number"] != 0:
            raise ValueError(f"Profile {name} has no measured baseline")
        baseline = records[0]
        start = datetime.fromisoformat(baseline["timestamp_local_unspecified"])
        for row in records:
            row["age_days"] = (datetime.fromisoformat(row["timestamp_local_unspecified"]) - start).total_seconds() / 86400
            row["capacity_ratio"] = row["capacity_ah"] / baseline["capacity_ah"]
            row["resistance_ratio"] = row["dc_resistance_20s_charge_ohm"] / baseline["dc_resistance_20s_charge_ohm"]
            row["scheduled_protocol_cycles"] = row["checkup_number"] * conditions[name]["checkup_every_protocol_cycles"]
            row["scheduled_protocol_cycle_note"] = "Paper's intended checkup schedule only; not measured EFC and not used as measured charge throughput."
    payload = {
        "schema_version": 1, "status": "measured_E78_scenario_checkup_dataset",
        "source_dois": ["https://doi.org/10.14459/2024mp1748915", "https://doi.org/10.14459/2024mp1755598", "https://doi.org/10.1016/j.est.2025.115357"],
        "license": "CC BY 4.0", "cell": "78 Ah VW ID.3 NMC/graphite pouch, presumed LG E78 per authors; one actual cell per scenario",
        "ambient_temperature_c": 20.0, "capacity_protocol": "C/3 CCCV discharge 4.2 to 2.5 V; measured integral of all source samples on Line5",
        "resistance_protocol": "20 s pulse, nominal SOC50, 1C charge, Line61, first pre-current row baseline",
        "profiles": {key: {"conditions": conditions[key], "records": value} for key, value in profiles.items()},
        "errors": errors,
        "limitations": [
            "Only selected actual checkups are downloaded; the complete 296-file inventory is retained separately.",
            "One cell per scenario cannot identify a fleet distribution or independently separate scenario effects from specimen variability.",
            "Calendar timestamps include instrument downtime and all diagnostic interruptions, not only operating time.",
            "Capacity ratios can recover during real rest periods; raw reversibility and contact-resistance changes are not silently removed.",
            "The authors document a commuter contact-resistance incident around 450-550 EFC and tester-channel change around 250 EFC.",
            "An EFC axis requires actual cumulative source current integration; scheduled cycle counts are not relabeled as EFC.",
        ],
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "counts": {k: len(v) for k, v in profiles.items()}, "errors": errors}), flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
