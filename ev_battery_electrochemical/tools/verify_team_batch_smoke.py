"""Verify the short Linux batch and its resumed copy after bootstrap."""

from __future__ import annotations

import csv
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
import sys

import numpy as np

from ev_battery_electrochemical.echem.checkpoint import load_checkpoint, validate_checkpoint
from ev_battery_simulator.evsim.durable_journal import DurableJournal
from gp_dfn_mechanism_export import PLATING_DURATION_S, PLATING_THRESHOLD_A_M2, VARIABLES
from gp_pybamm_pilot import TEMPERATURE
from team_twin_diagnostics import CycleDiagnostics


TEAM_COLUMNS = (
    "case_id", "cycle_index", "phase", "time_s", "voltage_v", "current_a", "cell_temperature_c", "soc",
    "sei_thickness_nm", "sei_loss_Ah", "plated_li_mol_m3", "dead_li_mol_m3", "negative_crack_length_m",
    "lam_ne_pct", "lam_pe_pct", "negative_porosity",
)


def verify_hidden_pulse() -> None:
    """A five-second episode straddles a restart and is invisible at t=0,10."""
    class Pulse(dict):
        def __init__(self, begin: float, end: float):
            super().__init__({
                VARIABLES["plating_current_density_a_m2"]: lambda t: np.where((t >= 2) & (t <= 7), -0.002, 0.),
                TEMPERATURE: lambda t: np.where(t == 7, 313.15, 298.15),
            })
            self.t = np.array([begin, end])

    start = {"time_s": 0.0, "plating_current_density_a_m2": 0.0, "cell_temperature_c": 25.0}
    whole = CycleDiagnostics(start)
    whole.observe_interval({"interval_solution": Pulse(0., 10.)}, 0., 10., phase="charge")
    result = whole.summary()
    if (not result["plating_sustained_during_charge_5s"] or not result["plating_new_sustained_onset_in_cycle"]
            or result["plating_first_confirmation_in_cycle_time_s"] != 7
            or not isclose(result["max_sampled_cell_temperature_c"], 40)):
        raise ValueError("One-second diagnostics missed a hidden plating episode or thermal peak")

    before = CycleDiagnostics(start)
    before.observe_interval({"interval_solution": Pulse(0., 4.)}, 0., 4., phase="discharge")
    if before.summary()["plating_sustained_5s"] or before.ongoing_plating_onset_s != 2:
        raise ValueError("The pre-restart pulse did not preserve its unconfirmed onset")
    after = CycleDiagnostics({**start, "time_s": 4., "plating_current_density_a_m2": -0.002},
                             before.ongoing_plating_onset_s)
    after.observe_interval({"interval_solution": Pulse(4., 10.)}, 4., 10., phase="charge")
    result = after.summary()
    if (not result["plating_sustained_5s"] or result["plating_sustained_during_charge_5s"]
            or result["plating_new_sustained_onset_in_cycle"]
            or result["plating_first_confirmation_in_cycle_time_s"] != 7):
        raise ValueError("A carried episode was lost or incorrectly attributed to the new charge")

    # The preceding cycle qualified at 7 s. A current change clears the signal
    # immediately, so its checkpoint is not enough to label the following cycle.
    start_at_7 = {**start, "time_s": 7., "plating_current_density_a_m2": -0.002}
    ended_before_switch = CycleDiagnostics(start_at_7, previous_plating_onset_s=2.)
    next_phase = Pulse(7., 10.)
    next_phase[VARIABLES["plating_current_density_a_m2"]] = lambda t: np.zeros_like(t)
    ended_before_switch.observe_interval({"interval_solution": next_phase}, 7., 10., phase="discharge")
    ended = ended_before_switch.summary()
    if (not ended["plating_below_threshold_at_cycle_start"] or ended["plating_sustained_5s"]
            or ended["plating_longest_sampled_run_including_history_s"] != 0
            or ended["plating_first_confirmation_in_cycle_time_s"] is not None
            or ended["ongoing_plating_onset_s"] is not None or ended["plating_new_sustained_onset_in_cycle"]):
        raise ValueError("A preceding cycle's ended event leaked through an instantaneous phase switch")

    # If the incoming signal is below only at t=7, the answer must stay the same.
    at_boundary_only = CycleDiagnostics(start_at_7, previous_plating_onset_s=2.)
    at_boundary_only.observe_interval({"interval_solution": Pulse(7., 10.)}, 7., 10., phase="discharge")
    if at_boundary_only.summary()["plating_longest_sampled_run_including_history_s"] != 0:
        raise ValueError("A single cycle-start sample was incorrectly counted as positive overlap")


def verify_cycle_diagnostics(row: dict, samples: list[dict]) -> None:
    peak = float(row["max_sampled_cell_temperature_c"])
    longest = float(row["plating_longest_sampled_run_including_history_s"])
    charge_longest = float(row["plating_longest_sampled_run_during_charge_s"])
    minimum = float(row["plating_min_current_density_a_m2"])
    if (not all(map(isfinite, (peak, longest, charge_longest, minimum)))
            or int(row["diagnostic_sample_period_s"]) != 1
            or float(row["plating_threshold_a_m2"]) != PLATING_THRESHOLD_A_M2
            or float(row["plating_minimum_duration_s"]) != PLATING_DURATION_S):
        raise ValueError("Cycle diagnostic fields are missing or inconsistent with the threshold policy")
    endpoints = json.loads(row["phase_endpoints"])
    if (peak + 1e-7 < max(float(sample["cell_temperature_c"]) for sample in samples)
            or minimum > min(value["plating_current_density_a_m2"] for value in endpoints.values()) + 1e-9):
        raise ValueError("One-second extrema missed a saved sample or phase endpoint")
    if (charge_longest < 0 or charge_longest > longest + 1e-8
            or row["plating_sustained_5s"] != str(longest >= PLATING_DURATION_S - 1e-8)
            or row["plating_sustained_during_charge_5s"] != str(charge_longest >= PLATING_DURATION_S - 1e-8)):
        raise ValueError("Plating event flags disagree with the observed sustained durations")
    first = row["plating_first_confirmation_in_cycle_time_s"]
    if first and not float(row["time_start_s"]) <= float(first) <= float(row["time_end_s"]):
        raise ValueError("First plating confirmation falls outside its cycle")


def verify(path: Path) -> dict:
    def read_csv(directory: str, filename: str) -> list[dict]:
        with (path / directory / filename).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    verify_hidden_pulse()
    rows = read_csv("continuous", "cycles.csv")
    if rows != read_csv("resumed", "cycles.csv") or len(rows) != 4:
        raise ValueError("The resumed cycle export differs from the continuous calculation")
    statuses = read_csv("resumed", "case_status.csv")
    conditions = read_csv("resumed", "conditions.csv")
    if conditions != read_csv("continuous", "conditions.csv") or {item["case_id"] for item in conditions} != {
        item["case_id"] for item in statuses
    }:
        raise ValueError("Missing or inconsistent per-case protocol data")
    if len(statuses) != 2 or any(row["status"] != "target_reached" or row["cycles_completed"] != "2"
                                for row in statuses):
        raise ValueError("The two preflight cases did not finish two cycles")
    series = []
    for directory in ("continuous", "resumed"):
        with gzip.open(path / directory / "timeseries.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != TEAM_COLUMNS:
                raise ValueError("The single-cell time series does not match the two requested tables")
            series.append(list(reader))
    if series[0] != series[1]:
        raise ValueError("The resumed time series differs from the continuous calculation")
    for status in statuses:
        case = status["case_id"]
        case_rows = [row for row in rows if row["case_id"] == case]
        samples = [row for row in series[0] if row["case_id"] == case]
        times = [float(row["time_s"]) for row in samples]
        if not times or times[0] != 0 or times[-1] != float(case_rows[-1]["time_end_s"]):
            raise ValueError(f"Missing initial or final sample for {case}")
        if any(not 0 < right - left <= 10.0 + 1e-8 for left, right in zip(times, times[1:])):
            raise ValueError(f"Unexpected gap or repeated timestamp for {case}")
        for row in samples:
            if not all(isfinite(float(row[key])) for key in TEAM_COLUMNS[3:]):
                raise ValueError(f"Non-finite time series value for {case}")
            if not 0 <= float(row["soc"]) <= 1 or not 0 < float(row["negative_porosity"]) < 1:
                raise ValueError(f"Unexpected SOC or porosity for {case}")
        charge = [row for row in samples if row["phase"] == "charge"]
        discharge = [row for row in samples if row["phase"] == "discharge"]
        if not charge or not discharge or not all(float(row["current_a"]) < 0 for row in charge):
            raise ValueError(f"Incorrect charge sign for {case}")
        if not all(float(row["current_a"]) > 0 for row in discharge):
            raise ValueError(f"Incorrect discharge sign for {case}")
        native = []
        for directory in ("continuous", "resumed"):
            journal = DurableJournal(path / directory / "cases" / f"case-{case}.sqlite3")
            record = journal.load(case)["checkpoint"]
            if record["next_cycle"] != 3 or record["status"] != "completed":
                raise ValueError(f"Unexpected completion boundary for {case}")
            tail = case_rows[-1]["ongoing_plating_onset_s"]
            if record["ongoing_plating_onset_s"] != (float(tail) if tail else None):
                raise ValueError(f"The sealed plating carry disagrees with the cycle output for {case}")
            native.append(validate_checkpoint(record["dfn_checkpoint"]))
        if native[0] != native[1] or native[0]["payload_sha256"] != case_rows[-1]["checkpoint_sha256"]:
            raise ValueError(f"Resumed DFN state differs for {case}")
        for row in case_rows:
            verify_cycle_diagnostics(row, [sample for sample in samples if sample["cycle_index"] == row["cycle_index"]])
            if row["rest_control_status"] == "completed":
                charged = json.loads(row["phase_endpoints"])["charge"]
                excess = charged["plated_li_mol_m3"] - float(row["rest_control_end_plated_li_mol_m3"])
                if (not isclose(excess, float(row["charge_excess_plated_li_vs_rest_mol_m3"]), abs_tol=1e-12)
                        or not isclose(charged["time_s"], float(row["rest_control_end_time_s"]), abs_tol=1e-9)):
                    raise ValueError(f"Unmatched charge and rest comparison for {case}")
            expected = float(row["throughput_ah"]) / (2 * float(row["nominal_capacity_ah"]))
            if row["status"] != "completed" or not isclose(expected, float(row["cycle_efc"])):
                raise ValueError(f"Invalid cycle accounting for {case}")
        first_endpoints = json.loads(case_rows[0]["phase_endpoints"])
        expected_times = set(range(0, int(times[-1]) + 1, 10))
        for row in case_rows:
            expected_times.update(endpoint["time_s"] for endpoint in json.loads(row["phase_endpoints"]).values())
        if times != sorted(expected_times):
            raise ValueError(f"Output is missing the 10-second grid or added phase boundaries for {case}")
        if not any(0 < float(row["time_s"]) < first_endpoints["charge"]["time_s"] for row in charge):
            raise ValueError(f"Missing an interior charge sample for {case}")
    bridge = load_checkpoint(path / "bridge/replay_checkpoint.json")["summary"]
    if bridge["rows_replayed"] != 12 or not isclose(bridge["model_integral_ah"], bridge["measured_integral_ah"]):
        raise ValueError("Measured D-cell bridge smoke did not preserve the input integral")
    return {
        "status": "passed", "cases": len(statuses), "completed_cycle_rows": len(rows),
        "resumed_checkpoint_matches": True, "bridge_source_rows_replayed": bridge["rows_replayed"],
        "training_timeseries_rows": len(series[0]), "training_timeseries_columns": list(TEAM_COLUMNS),
        "resumed_timeseries_matches": True,
        "one_second_cycle_diagnostics_verified": True, "hidden_pulse_and_carry_verified": True,
        "matched_rest_comparisons": sum(row["rest_control_status"] == "completed" for row in rows),
        "parameter_profiles": sorted({row["parameter_profile"] for row in conditions}),
        "cumulative_efc_by_case": {row["case_id"]: float(row["cumulative_efc"])
                                   for row in rows if row["cycle_index"] == "2"},
        "bytes_on_disk": sum(file.stat().st_size for file in (path / "resumed").rglob("*") if file.is_file()),
    }


if __name__ == "__main__":
    output = Path(sys.argv[1])
    report = json.dumps(verify(output), indent=2) + "\n"
    (output / "verification.json").write_text(report, encoding="utf-8")
    print(report, end="")
