"""Personal taxi schedule and durable stage tests using a small accepted trace."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsim.durable_run import STREAM_KEYS, durable_status
from evsim.public_output import RAW_FIELDS
from evsim.simulator import _regen_shortfall_reasons, _rom_drive_trials
from tools import run_m50t_rom_study as runner


class PersonalTaxiRunnerTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.output = Path(workspace.name) / "study"
        self.computations = []
        self.pause_in_park = False
        self.distance = 160.
        self.charges = {1: 1200.25, 2: 2100.5}
        for patcher in (
            patch.object(runner, "frozen_sources", return_value={"sources": "fixture"}),
            patch.object(runner, "run_simulation", side_effect=self.simulate),
            patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=10 * 1024**3)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def simulate(self, config, *, durable, pack_factory):
        saved = durable.load()
        if saved["status"] == "completed":
            return dict(saved["result"], **saved["streams"])
        index = config["cycle_context"]["cycle_id"]
        self.assertFalse(config["cycle_context"]["complete_cycle_on_success"])
        off_park = config["phases"][0]["name"] == "depot_off_park"
        initial = durable.initial_state
        start = float(initial.get("elapsed_s", 0.))
        initial_distance = initial.get("observer", {}).get("odometer_km", 0.)
        initial_discharge = initial.get("observer", {}).get("discharge_ah", 0.)
        initial_charge = initial.get("observer", {}).get("charge_ah", 0.)

        def row(seconds, mode, distance=0., discharge=0., charge=0.):
            return dict(cycle_id=index, timestamp_s=start + seconds, mode=mode, pack_voltage_v=403.,
                pack_current_a=-10. if mode == "charge" else 12. if mode == "drive" else .06,
                module_01_temperature_c=20., battery_temp_max_c=20., soc_bms_pct=80.,
                odometer_km=initial_distance + distance, cumulative_discharge_ah=initial_discharge + discharge,
                cumulative_charge_ah=initial_charge + charge)

        terms = []
        status = "completed"
        if off_park:
            duration = float(config["phases"][0]["duration_s"])
            self.assertAlmostEqual(duration, 86400 - 28800 - self.charges[index])
            self.assertEqual(initial["completed_cycles"], index - 1)
            self.assertEqual(start, 86400 * (index - 1) + 28800 + self.charges[index])
            rows = saved["streams"]["observations"] or [row(0., "rest")]
            if len(rows) == 1:
                rows.append(row(duration / 2, "rest", discharge=.1))
                self.computations.append((index, "park_first_half"))
                if self.pause_in_park:
                    self.pause_in_park = False
                    status = "paused"
            if status == "completed":
                rows.append(row(duration, "rest", discharge=.2))
                self.computations.append((index, "park_second_half"))
        else:
            charge = self.charges[index]
            rows = [row(0., "drive"), row(28800., "drive", self.distance, discharge=40.),
                row(28800. + charge, "charge", self.distance, discharge=40., charge=40.)]
            terms = [dict(phase=config["phases"][-1]["name"], target_reached=True, duration_s=charge)]
            self.computations.append((index, "operation"))
        last = rows[-1]
        checkpoint = dict(elapsed_s=last["timestamp_s"], completed_cycles=initial.get("completed_cycles", 0),
            pack={"fixture_clock": last["timestamp_s"]}, observer=dict(odometer_km=last["odometer_km"],
                discharge_ah=last["cumulative_discharge_ah"], charge_ah=last["cumulative_charge_ah"]))
        result = dict(status=status, stop_reason="fixture pause" if status == "paused" else "",
            duration_s=last["timestamp_s"] - start, observations=rows, final_checkpoint=checkpoint,
            cycle_completed=False, phase_terminations=terms, dfn_provenance={"fixture": True},
            lifetime=dict(completed_cycles=checkpoint["completed_cycles"]))
        streams = dict.fromkeys(STREAM_KEYS, [])
        streams["observations"] = rows
        durable.save(checkpoint, streams, status, {"last_observation": last}, result=result)
        return result

    def start(self, cycles=1):
        return runner.study(self.output, cycles=cycles, backend="casadi", personal_taxi=True)

    def test_pause_during_offpark_keeps_completed_operation_and_counts_only_full_days(self):
        self.pause_in_park = True
        partial = self.start(cycles=2)
        self.assertEqual(partial["status"], "paused")
        self.assertEqual(partial["cycle_protocol"]["completed_cycles"], 0)
        self.assertEqual(partial["observation_rows"], 0)
        journal = self.output / "private/runtime/cycle_000001_offpark.sqlite3"
        self.assertEqual(durable_status(journal)["stream_counts"]["observations"], 2)
        self.assertEqual(runner.load_json(self.output / "worker_status.json")["active_stage"], "offpark")
        with self.assertRaisesRegex(ValueError, "--resume"):
            runner.study(self.output)
        completed = runner.study(self.output, resume=True)
        self.assertEqual(completed["cycle_protocol"]["completed_cycles"], 2)
        self.assertEqual(self.computations.count((1, "operation")), 1)
        self.assertEqual(self.computations.count((1, "park_first_half")), 1)
        self.assertEqual(self.computations.count((1, "park_second_half")), 1)
        for index, metric in enumerate(completed["completed_cycle_metrics"], start=1):
            self.assertEqual(metric["duration_s"], 86400.)
            self.assertEqual(metric["distance_km"], 160.)
            self.assertEqual(metric["personal_taxi_timing"]["charge_s"], self.charges[index])
            self.assertEqual(metric["personal_taxi_timing"]["off_park_s"], 57600. - self.charges[index])
        checkpoint = runner._checkpoint_from_archive(self.output, 2)
        self.assertEqual(checkpoint["elapsed_s"], 172800.)
        self.assertEqual(checkpoint["completed_cycles"], 2)
        with (self.output / "team_data/raw_input.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(tuple(reader.fieldnames), RAW_FIELDS)
            rows = list(reader)
        self.assertEqual(len(rows), 10)
        for cycle_id in ("1", "2"):
            clocks = [float(row["timestamp_s"]) for row in rows if row["cycle_id"] == cycle_id]
            self.assertEqual(clocks, sorted(set(clocks)))
        before = self.computations.copy()
        self.assertEqual(runner.study(self.output, resume=True)["status"], "completed")
        self.assertEqual(self.computations, before)

    def test_shortfall_preserves_operation_but_never_creates_offpark_or_archive(self):
        self.distance = 159.75
        result = self.start()
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("159.750000 km", result["stop_reason"])
        self.assertEqual(result["cycle_protocol"]["completed_cycles"], 0)
        self.assertEqual(durable_status(self.output / "private/runtime/cycle_000001_operation.sqlite3")["status"], "completed")
        self.assertFalse((self.output / "private/runtime/cycle_000001_offpark.sqlite3").exists())

    def test_charge_overrun_is_incomplete(self):
        self.charges[1] = 7200.5
        result = self.start()
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("fixed day schedule", result["stop_reason"])
        self.assertEqual(self.computations, [(1, "operation")])


class ROMDriveRecoveryTests(unittest.TestCase):
    def test_regen_shortfall_keeps_numerical_and_physical_limits_distinct(self):
        bms = dict(current_limit_a=50., temperature_soc_factor=1.,
                   soc_guard_factor=1., voltage_guard_factor=1.)
        stopped = dict(current_a=0., voltage_limited=False)
        self.assertEqual(_regen_shortfall_reasons(stopped, bms,
                         dict(accepted_charge_current_limit_a=0.)),
                         ["numerical_retry_reduced_current_cap"])
        self.assertEqual(_regen_shortfall_reasons(dict(current_a=-25., voltage_limited=True),
                         bms, dict(accepted_charge_current_limit_a=50.)),
                         ["predictive_cell_voltage_ceiling"])
        cold = dict(bms, current_limit_a=20., temperature_soc_factor=.4)
        self.assertEqual(_regen_shortfall_reasons(dict(current_a=-20.), cold, None),
                         ["bms_temperature_soc_limit"])

    def test_shorter_steps_at_bms_limit_precede_regen_curtailment(self):
        computed_intervals = []

        def interval_for(dt):
            computed_intervals.append(dt)
            return {"requested_battery_power_w": -20000.}, -2.

        trials = list(_rom_drive_trials(1., 50., 400., interval_for))
        intervals = [1., .5, .25, .125]
        self.assertEqual(computed_intervals, intervals)
        self.assertEqual([(trial[0], trial[4]) for trial in trials[:4]],
                         [(dt, -50.) for dt in intervals])
        self.assertEqual(len(trials), 24)
        self.assertTrue(any(trial[0] == 1. and trial[4] == 0. for trial in trials))
        accepted = next(trial for trial in trials
                        if (trial[0], trial[4]) in ((1., 0.), (.5, -50.)))
        self.assertEqual((accepted[0], accepted[4]), (.5, -50.))
        original_demands = {trial[0]: trial[1] for trial in trials[:4]}
        for dt, demand, *_ in trials[4:]:
            self.assertIs(demand, original_demands[dt])


if __name__ == "__main__":
    unittest.main()
