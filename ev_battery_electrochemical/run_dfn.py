"""Run an isolated DFN cell reference; never attach to a legacy battery history."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

from echem.checkpoint import canonical_json, content_hash, write_checkpoint
from echem.engine import DFNCellEngine
from echem.parameters import load_parameter_manifest, validation_fixture_parameters
from echem.runstore import ROOT, RunStore, confined


def runtime_hashes() -> dict:
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted([*ROOT.glob("*.py"), *(ROOT / "echem").glob("*.py")])}


def protocol_at(phases: list, elapsed: float) -> tuple[dict, float] | None:
    start = 0.0
    for phase in phases:
        end = start + phase["duration_s"]
        if elapsed < end - 1e-8:
            return phase, end - elapsed
        start = end
    return None


def observation(state: dict, previous: dict | None, interval: float,
                series: int, parallel: int) -> dict:
    current = state["cell_current_a"] * parallel
    voltage = state["voltage_v"] * series
    previous_voltage = previous["pack_voltage_v"] if previous else voltage
    energy = (previous_voltage + voltage) / 2 * current * interval / 3_600_000
    counters = state["counters"]
    return {
        "time_s": state["time_s"], "interval_s": interval,
        "cell_voltage_v": state["voltage_v"], "cell_current_a": state["cell_current_a"],
        "pack_voltage_v": voltage, "pack_current_a": current,
        "cell_temperature_c": state["temperature_c"], "ambient_temperature_c": state["ambient_c"],
        "soc_coulomb_reference_pct": 100 * state["reference_soc"],
        "bms_soh_pct": None,
        "cumulative_discharge_ah": counters["discharge_ah"] * parallel,
        "cumulative_charge_ah": counters["charge_ah"] * parallel,
        "cumulative_discharge_kwh": (previous["cumulative_discharge_kwh"] if previous else 0) + max(energy, 0),
        "cumulative_charge_kwh": (previous["cumulative_charge_kwh"] if previous else 0) + max(-energy, 0),
        "charging_state": "charging" if current < -0.01 else "discharging" if current > 0.01 else "rest",
        "independently_solved_cells": 1, "represented_identical_cells": series * parallel,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/e78_reference.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        parser.error("Unsupported configuration version.")
    phases = config["protocol"]
    if not phases or any(p["duration_s"] <= 0 for p in phases):
        parser.error("Protocol phases must have positive durations.")
    if config["step_s"] <= 0:
        parser.error("step_s must be positive.")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("max-steps must be positive.")
    profile = config["profile"]
    candidate_manifest = None
    if profile == "E78_effective_DFN_candidate":
        from echem.e78_parameters import build_e78_candidate
        parameters, identity, candidate_manifest = build_e78_candidate(ROOT.parent / "ev_battery_simulator")
    elif profile == "LG_M50_validation_fixture":
        parameters, identity = validation_fixture_parameters()
    elif profile == "custom_manifest":
        parameters, identity = load_parameter_manifest(args.config.parent / config["parameter_manifest"])
    else:
        parser.error("Unknown explicit cell profile; no automatic chemistry fallback.")
    series, parallel = config["series"], config["parallel"]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (series, parallel)):
        parser.error("Series and parallel topology must be positive integers.")
    output = confined(args.output or ROOT / "outputs" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    database = output / "private" / "run.sqlite3"
    if database.exists() != args.resume:
        parser.error("Existing run requires --resume; --resume requires an existing journal.")
    metadata = {
        "schema_version": 1, "config": config, "identity": identity,
        "runtime_source_sha256": runtime_hashes(),
        "model": "DFN_P2D", "thermal": "lumped",
        "public_output_role": "single_cell_reference_with_identical_cell_pack_scaling",
        "capacity_soh": "not_available_without_standardized_RPT",
        "energy_integration": "piecewise_constant_current_times_endpoint_mean_voltage",
        "independently_solved_cells": 1,
        "represented_identical_cells": series * parallel,
        "aging_calibration_complete": False,
        "real_vehicle_lifetime_validated": False,
    }
    engine_kwargs = {"identity": identity, "options": config.get("model_options"),
                     "mesh": config.get("mesh"), "initial_soc": config["initial_soc"],
                     "initial_temperature_c": config["initial_temperature_c"],
                     "solver_settings": {"options": {"num_threads": 1}}}
    engine = DFNCellEngine(parameters, **engine_kwargs)
    initial_observation = observation(engine.state, None, 0.0, series, parallel)
    store = RunStore(database)
    status = "running"
    opened = False
    try:
        saved = store.open(metadata, engine.checkpoint(), initial_observation)
        opened = True
        if saved["seq"]:
            engine = DFNCellEngine(parameters, checkpoint=saved["checkpoint"], **engine_kwargs)
        output.mkdir(parents=True, exist_ok=True)
        (output / "metadata.json").write_text(canonical_json(metadata) + "\n", encoding="utf-8")
        if candidate_manifest:
            (output / "parameter_provenance.json").write_text(canonical_json(candidate_manifest) + "\n", encoding="utf-8")
        previous = saved["observation"]
        sequence, invocation_steps = saved["seq"], 0
        while (remaining := protocol_at(phases, engine.state["time_s"])) is not None:
            phase, left = remaining
            state = engine.step(min(config["step_s"], left), phase["cell_current_a"], phase["ambient_c"])
            row = observation(state, previous, state["time_s"] - previous["time_s"], series, parallel)
            sequence = store.commit(sequence, engine.checkpoint(), row)
            previous = row
            invocation_steps += 1
            if args.max_steps is not None and invocation_steps >= args.max_steps:
                status = "checkpointed"
                break
        else:
            status = "completed"
        count = store.export_csv(output / "observations.csv")
        latest = store.latest()
        write_checkpoint(output / "private" / "checkpoint.json", latest["checkpoint"])
        receipt = {"status": status, "rows": count, "time_s": latest["observation"]["time_s"],
                   "profile": profile, "output": str(output), "metadata_sha256": content_hash(metadata),
                   "aging_calibration_complete": False}
        (output / "receipt.json").write_text(canonical_json(receipt) + "\n", encoding="utf-8")
        print(json.dumps(receipt, ensure_ascii=False))
        return 0
    except Exception as error:
        if not opened:
            raise
        latest = store.latest()
        store.export_csv(output / "observations.csv")
        write_checkpoint(output / "private" / "checkpoint.json", latest["checkpoint"])
        receipt = {"status": "interrupted_saved", "error": str(error),
                   "saved_time_s": latest["observation"]["time_s"],
                   "saved_sequence": latest["seq"], "output": str(output),
                   "aging_calibration_complete": False}
        (output / "receipt.json").write_text(canonical_json(receipt) + "\n", encoding="utf-8")
        print(json.dumps(receipt, ensure_ascii=False), file=sys.stderr)
        raise
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
