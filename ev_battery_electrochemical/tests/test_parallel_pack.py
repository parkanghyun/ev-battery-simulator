"""Scheduling safety checks; real DFN comparisons require an explicit opt-in.

The ordinary suite uses a deterministic cell double, never a compiled DFN.
Set EV_DFN_RUN_PARALLEL_PHYSICS=1 only when the real short probe is scheduled.
The double checks orchestration, not electrochemical or real-vehicle accuracy.
"""
from __future__ import annotations

import copy
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
import pybamm

from echem.engine import StepRejectedError
from echem.pack import DEFAULT_MESH, DFNPack


class _CellDouble:
    """Uncommitted intervals and accepted counters behave like the engine API."""

    def __init__(self, template, parameters, identity, checkpoint=None):
        self.template = template
        self.identity = copy.deepcopy(identity)
        self.capacity_ah = float(parameters["Nominal cell capacity [A.h]"])
        self.resistance_ohm = .0018 * 78.0 / self.capacity_ah
        self.before_preview = None
        self.commit_calls = 0
        initial_soc = float(template.common["initial_soc"])
        self._accepted = {
            "time_s": 0.0, "voltage_v": 3.4 + .6 * initial_soc,
            "cell_current_a": 0.0,
            "temperature_c": float(template.common["initial_temperature_c"]),
            "soc_electrode_reference": initial_soc, "reference_soc": initial_soc,
            "counters": {"accepted_steps": 0, "net_discharge_ah": 0.0,
                         "discharge_ah": 0.0, "charge_ah": 0.0,
                         "throughput_ah": 0.0},
        }
        if checkpoint is not None:
            self._accepted = copy.deepcopy(checkpoint)

    @property
    def state(self):
        with self.template.lock:
            return copy.deepcopy(self._accepted)

    def preview_step(self, dt, current, ambient_c, *, capacity_retention=1.0,
                     extra_resistance_ohm=0.0):
        with self.template.lock:
            if self.before_preview is not None:
                self.before_preview()
            state = copy.deepcopy(self._accepted)
            charge = float(current) * float(dt) / 3600
            counters = state["counters"]
            counters["accepted_steps"] += 1
            counters["net_discharge_ah"] += charge
            counters["discharge_ah"] += max(charge, 0.0)
            counters["charge_ah"] += max(-charge, 0.0)
            counters["throughput_ah"] += abs(charge)
            z = state["soc_electrode_reference"] - charge / (self.capacity_ah * capacity_retention)
            resistance = self.resistance_ohm + extra_resistance_ohm
            temperature = state["temperature_c"]
            heat_to_boundary = .15 * (temperature - float(ambient_c))
            state.update(time_s=state["time_s"] + float(dt), cell_current_a=float(current),
                         soc_electrode_reference=z, reference_soc=z,
                         voltage_v=3.4 + .6 * z - resistance * float(current),
                         temperature_c=temperature + float(dt) *
                         (float(current) ** 2 * resistance - heat_to_boundary) / 1200)
            return {"base_steps": self._accepted["counters"]["accepted_steps"],
                    "state": state, "mean_heat_to_boundary_w": heat_to_boundary}

    def preview_state(self, candidate):
        with self.template.lock:
            return copy.deepcopy(candidate["state"])

    def commit_preview(self, candidate):
        with self.template.lock:
            self.commit_calls += 1
            if candidate["base_steps"] != self._accepted["counters"]["accepted_steps"]:
                raise ValueError("Stale scheduling double preview")
            self._accepted = copy.deepcopy(candidate["state"])
            return self.state

    def runtime_snapshot(self):
        return self.state

    def restore_runtime(self, snapshot):
        with self.template.lock:
            self._accepted = copy.deepcopy(snapshot)

    def checkpoint(self):
        return self.state


class _TemplateDouble:
    instances = []

    def __init__(self, parameters, *, identity, **common):
        self.lock = threading.RLock()
        self.common = copy.deepcopy(common)
        self.graph_signature = "deterministic_test_graph"
        self.cells = []
        type(self).instances.append(self)

    def create_cell(self, parameters, *, identity, checkpoint=None):
        with self.lock:
            cell = _CellDouble(self, parameters, identity, checkpoint)
            self.cells.append(cell)
            return cell


def _fixture_parameters():
    parameters = pybamm.ParameterValues({
        "Nominal cell capacity [A.h]": 78.0,
        "Number of electrodes connected in parallel to make a cell": 36.0,
    })
    identity = {"cell_name": "parallel_orchestration_double",
                "provenance": {"scope": "scheduling tests; no physical validation"}}
    return parameters, identity, {"scope": "deterministic scheduling double"}


def _export_double(engine):
    return {"state": engine.state, "capacity_ah": engine.capacity_ah,
            "resistance_ohm": engine.resistance_ohm}


def _import_double(engine, payload, dt):
    state = copy.deepcopy(payload["state"])
    if abs(state["time_s"] - engine.state["time_s"] - dt) > 1e-9:
        raise StepRejectedError("fake transported interval has a wrong endpoint")
    return {"base_steps": payload["base_steps"], "state": state,
            "mean_heat_to_boundary_w": payload["mean_heat_to_boundary_w"]}


def _preview_groups_double(trial_id, groups, payloads, dt, current, ambient_c,
                           factors, boundaries):
    """A closed-form two-branch circuit stands in for remote native solving.

    This intentionally returns reversed cell order. The production coordinator
    must reconstruct by physical index rather than by task completion order.
    """
    cells = []
    for group in groups:
        branches = []
        for index in (group * 2, group * 2 + 1):
            payload = payloads[index]
            parameters = {"Nominal cell capacity [A.h]": payload["capacity_ah"]}
            template = SimpleNamespace(lock=threading.RLock(), common={
                "initial_soc": .6, "initial_temperature_c": 20.0})
            cell = _CellDouble(template, parameters, {}, payload["state"])
            branches.append((index, cell))
        first, second = branches[0][1], branches[1][1]
        retention = factors["capacity_retention"]
        coefficients = [cell.resistance_ohm + factors["extra_resistance_ohm"]
                        + .6 * dt / (3600 * cell.capacity_ah * retention)
                        for cell in (first, second)]
        ocv = [3.4 + .6 * cell.state["soc_electrode_reference"] for cell in (first, second)]
        first_current = (ocv[0] - ocv[1] + coefficients[1] * current) / sum(coefficients)
        for (index, cell), branch_current in zip(branches, (first_current, current - first_current)):
            boundary = ambient_c if boundaries is None else boundaries[index]
            candidate = cell.preview_step(dt, branch_current, boundary, **factors)
            cells.append((index, candidate))
    return {"trial_id": trial_id, "cells": list(reversed(cells))}


class _ExecutorDouble:
    """Exercise concurrent futures/draining without creating native processes."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.before_task = None
        self.transform_result = None

    def submit(self, function, *args, **kwargs):
        def run():
            if self.before_task is not None:
                self.before_task()
            result = function(*args, **kwargs)
            return self.transform_result(result) if self.transform_result else result
        return self.executor.submit(run)

    def shutdown(self, *args, **kwargs):
        return self.executor.shutdown(*args, **kwargs)


class ParallelPackSchedulingTests(unittest.TestCase):
    """Fast API-level cases; no real DFN solver is constructed by this class."""

    def setUp(self):
        _TemplateDouble.instances = []
        self.parameters_patch = patch("echem.pack.build_e78_candidate", side_effect=_fixture_parameters)
        self.template_patch = patch("echem.shared_engine.SharedDFNTemplate", _TemplateDouble)
        self.patches = [self.parameters_patch, self.template_patch,
                        patch("echem.parallel_worker.export_state", side_effect=_export_double),
                        patch("echem.parallel_worker.import_candidate", side_effect=_import_double),
                        patch("echem.parallel_worker.preview_groups", side_effect=_preview_groups_double)]
        self.replacement_objects = []
        for replacement in self.patches:
            self.replacement_objects.append(replacement.start())
            self.addCleanup(replacement.stop)
        self.import_candidate_mock = self.replacement_objects[3]

    def config(self, workers=1, **overrides):
        config = dict(series=4, parallel=2, modules=2, resolution="full",
                      initial_soc_pct=60, initial_temperature_c=20,
                      aging_enabled=False, dynamic_fit=False,
                      share_compiled_graph=True, parallel_workers=workers,
                      seed=2026)
        config.update(overrides)
        return config

    def make_pack(self, workers=1, checkpoint=None, **overrides):
        pack = DFNPack(self.config(workers, **overrides), checkpoint=checkpoint,
                       progress=lambda _: None)
        if workers > 1:
            pack._parallel_executors = [_ExecutorDouble() for _ in range(pack.effective_parallel_workers)]
            # A test must never start an actual child or compile its DFN graph.
            pack._ensure_parallel_executors = lambda: None
        self.addCleanup(pack.close)
        return pack

    def assert_nested_equal(self, left, right, path="root"):
        if isinstance(left, dict):
            self.assertEqual(set(left), set(right), path)
            for key in left:
                self.assert_nested_equal(left[key], right[key], path + "." + key)
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right), path)
            for index, (a, b) in enumerate(zip(left, right)):
                self.assert_nested_equal(a, b, f"{path}[{index}]")
        elif isinstance(left, float):
            self.assertAlmostEqual(left, right, delta=1e-10, msg=path)
        else:
            self.assertEqual(left, right, path)

    def assert_same_observations(self, left, right):
        left, right = copy.deepcopy(left), copy.deepcopy(right)
        left.pop("_metadata", None)
        right.pop("_metadata", None)
        self.assert_nested_equal(left, right)

    def test_worker_partitions_cover_each_series_pair_once_and_keep_parent_authority(self):
        for workers in (1, 2, 4):
            with self.subTest(workers=workers):
                start = len(_TemplateDouble.instances)
                pack = self.make_pack(workers)
                templates = _TemplateDouble.instances[start:]
                # The parent retains all accepted states on one original graph;
                # native worker templates live in child processes, not here.
                self.assertEqual(len(templates), 1)
                for first, second in zip(pack.engines[::2], pack.engines[1::2]):
                    self.assertIs(first.template, second.template)
                    self.assertIs(first.template.lock, second.template.lock)
                self.assertEqual(sum(len(t.cells) for t in templates), len(pack.engines))
                self.assertEqual({id(e.template) for e in pack.engines}, {id(t) for t in templates})
                self.assertEqual(len({id(e) for e in pack.engines}), 8)
                if workers > 1:
                    self.assertEqual(len(pack._parallel_executors), workers)
                    self.assertEqual(len({id(e) for e in pack._parallel_executors}), workers)
                    flattened = [g for chunk in pack._parallel_groups for g in chunk]
                    self.assertEqual(sorted(flattened), list(range(4)))
                    self.assertEqual(len(flattened), len(set(flattened)))

    def test_lazy_worker_pools_are_single_processes_and_reused(self):
        pack = DFNPack(self.config(2), progress=lambda _: None)
        self.addCleanup(pack.close)

        def executor_factory(**kwargs):
            return _ExecutorDouble()

        with patch("echem.pack.ProcessPoolExecutor", side_effect=executor_factory) as constructor:
            self.assertEqual(pack._parallel_executors, [])
            pack._ensure_parallel_executors()
            first_pools = list(pack._parallel_executors)
            pack._ensure_parallel_executors()
            self.assertEqual(pack._parallel_executors, first_pools)
            self.assertEqual(constructor.call_count, 2)
            for call, groups in zip(constructor.call_args_list, pack._parallel_groups):
                self.assertEqual(call.kwargs["max_workers"], 1)
                self.assertEqual(call.kwargs["mp_context"].get_start_method(), "spawn")
                config, options, descriptors, graph_signature = call.kwargs["initargs"]
                self.assertEqual(options["solver_settings"]["options"]["num_threads"], 1)
                self.assertEqual(options["mesh"], DEFAULT_MESH)
                self.assertEqual(graph_signature, "deterministic_test_graph")
                self.assertEqual([item[0] for item in descriptors],
                                 [index for group in groups for index in (group * 2, group * 2 + 1)])
                for index, factor, identity in descriptors:
                    self.assertEqual(factor, pack.variation_factors[index])
                    self.assertEqual(identity, pack.engines[index].identity)

    def test_worker_initializers_build_distinct_templates_with_only_their_cell_subset(self):
        from echem import parallel_worker

        pack = self.make_pack(2)
        worker_cells = []
        with patch("echem.e78_parameters.build_e78_candidate", side_effect=_fixture_parameters), \
                patch.object(parallel_worker, "_CELLS", {}):
            for groups in pack._parallel_groups:
                indices = [index for group in groups for index in (group * 2, group * 2 + 1)]
                descriptors = [(index, pack.variation_factors[index], pack.engines[index].identity)
                               for index in indices]
                parallel_worker.initialize_worker(pack.config, pack._parallel_options,
                                                  descriptors, "deterministic_test_graph")
                self.assertEqual(set(parallel_worker._CELLS), set(indices))
                worker_cells.append(dict(parallel_worker._CELLS))
        first_template = next(iter(worker_cells[0].values())).template
        second_template = next(iter(worker_cells[1].values())).template
        self.assertIsNot(first_template, second_template)
        self.assertIsNot(first_template.lock, second_template.lock)
        for cells in worker_cells:
            self.assertEqual(len({id(e.template) for e in cells.values()}), 1)
            self.assertEqual(len({id(e.template.lock) for e in cells.values()}), 1)
            for first in (index for index in cells if index % 2 == 0):
                self.assertIs(cells[first].template.lock, cells[first + 1].template.lock)

    def test_serial_parallel_complete_steps_preserve_order_values_and_all_counters(self):
        serial, parallel = self.make_pack(1), self.make_pack(2)
        boundaries = [17.0 + index / 3 for index in range(8)]
        sequence = ((5.0, 300.0, None), (3.0, 0.0, -25.0),
                    (2.0, 0.0, 0.0), (4.0, 0.0, 40.0))
        for dt, power, current in sequence:
            with self.subTest(dt=dt, power=power, current=current):
                options = dict(boundary_temperatures_c=boundaries, held_current_a=current)
                actual = parallel.step_power(dt, power, 20.0, -100.0, 100.0, **options)
                expected = serial.step_power(dt, power, 20.0, -100.0, 100.0, **options)
                self.assert_same_observations(expected, actual)
                self.assertEqual([c["cell_id"] for c in actual["cells"]], list(range(1, 9)))
                self.assertEqual([c["independent_engine_id"] for c in actual["cells"]], list(range(1, 9)))
                for first, second in zip(serial.engines, parallel.engines):
                    self.assert_nested_equal(first.state, second.state)
                    self.assertEqual(first.state["time_s"], serial.time_s)
                    self.assert_nested_equal(first.state["counters"], second.state["counters"])
                for group in range(4):
                    pair = actual["cells"][group * 2:group * 2 + 2]
                    self.assertAlmostEqual(sum(c["current_a"] for c in pair), actual["pack_current_a"], places=11)
                    self.assertLessEqual(abs(pair[0]["voltage_v"] - pair[1]["voltage_v"]), 1e-6)
                self.assertAlmostEqual(sum(actual["group_voltages_v"]), actual["pack_voltage_v"], places=11)
        self.assert_nested_equal(serial.observer.state_dict(), parallel.observer.state_dict())
        self.assertEqual(serial.time_s, sum(step[0] for step in sequence))
        self.assertGreater(serial.charge_ah, 0)
        self.assertGreater(serial.discharge_ah, 0)

    def test_failed_worker_never_commits_any_cell_or_pack_observer(self):
        pack = self.make_pack(2)
        before = pack.checkpoint()
        failing = pack._parallel_executors[-1]

        def reject(*args, **kwargs):
            raise StepRejectedError("injected worker preview failure")

        failing.before_task = reject
        with self.assertRaisesRegex(StepRejectedError, "injected worker"):
            pack.step_power(3, 0, 20, held_current_a=30)
        self.assertEqual(before, pack.checkpoint())
        self.assertEqual([e.commit_calls for e in pack.engines], [0] * 8)
        self.import_candidate_mock.assert_not_called()
        failing.before_task = None
        self.assertEqual(pack.step_power(3, 0, 20, held_current_a=30)["time_s"], 3)

    def test_commit_failure_rolls_back_every_cell_pack_counter_and_observer(self):
        pack = self.make_pack(2)
        pack.step_power(2, 0, 20, held_current_a=25)
        before, runtime = pack.checkpoint(), pack.runtime_snapshot()
        original = pack.engines[-1].commit_preview

        def reject(candidate):
            raise StepRejectedError("injected final commit failure")

        pack.engines[-1].commit_preview = reject
        with self.assertRaisesRegex(StepRejectedError, "final commit"):
            pack.step_power(4, 0, 20, held_current_a=-20)
        self.assertEqual(before, pack.checkpoint())
        self.assertEqual(runtime, pack.runtime_snapshot())
        pack.engines[-1].commit_preview = original
        self.assertEqual(pack.step_power(4, 0, 20, held_current_a=-20)["time_s"], 6)

    def test_worker_failure_waits_for_running_batch_before_returning(self):
        pack = self.make_pack(2)
        before = pack.checkpoint()
        slow, failing = pack._parallel_executors
        slow_started, release_slow, slow_finished = (threading.Event() for _ in range(3))
        failure_seen, outer_finished = threading.Event(), threading.Event()
        errors = []

        def pause_preview():
            slow_started.set()
            if not release_slow.wait(5):
                raise AssertionError("test did not release the running worker")
            slow_finished.set()

        def reject(*args, **kwargs):
            if not slow_started.wait(3):
                raise AssertionError("second worker was never started concurrently")
            failure_seen.set()
            raise StepRejectedError("injected concurrent worker failure")

        def run_step():
            try:
                pack.step_power(3, 0, 20, held_current_a=30)
            except BaseException as error:
                errors.append(error)
            finally:
                outer_finished.set()

        slow.before_task = pause_preview
        failing.before_task = reject
        thread = threading.Thread(target=run_step, daemon=True)
        thread.start()
        try:
            self.assertTrue(failure_seen.wait(3), "both worker batches must run")
            self.assertFalse(outer_finished.wait(.1), "step returned with a worker still using its graph")
            self.assertFalse(slow_finished.is_set())
        finally:
            release_slow.set()
            thread.join(6)
        self.assertFalse(thread.is_alive(), "parallel call left an unfinished worker batch")
        self.assertTrue(slow_finished.is_set())
        self.assertTrue(outer_finished.is_set())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], StepRejectedError)
        self.assertEqual(before, pack.checkpoint())
        self.assertEqual([e.commit_calls for e in pack.engines], [0] * 8)

    def test_worker_count_rejects_bool_out_of_range_and_non_integer_values(self):
        for invalid in (True, False, 0, -1, 33, "2", 2.0, None, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                count = len(_TemplateDouble.instances)
                with self.assertRaises((TypeError, ValueError)):
                    self.make_pack(invalid)
                self.assertEqual(len(_TemplateDouble.instances), count,
                                 "reject an invalid policy before graph construction")

    def test_omitted_worker_policy_stays_serial(self):
        config = self.config()
        config.pop("parallel_workers")
        pack = DFNPack(config, progress=lambda _: None)
        self.addCleanup(pack.close)
        self.assertEqual(len(_TemplateDouble.instances), 1)
        self.assertEqual(len({id(e.template) for e in pack.engines}), 1)
        self.assertEqual(pack.parallel_workers, 1)

    def test_execution_policy_does_not_change_numerical_checkpoint_identity(self):
        default_config = self.config()
        default_config.pop("parallel_workers")
        default = DFNPack(default_config, progress=lambda _: None)
        self.addCleanup(default.close)
        serial, parallel = self.make_pack(1), self.make_pack(2)
        self.assertEqual(default.signature, serial.signature)
        self.assertEqual(serial.signature, parallel.signature)
        serial.step_power(3, 0, 20, held_current_a=30)
        restored = self.make_pack(2, checkpoint=serial.checkpoint())
        self.assert_same_observations(serial.state, restored.state)
        expected = serial.step_power(2, 0, 15, held_current_a=-20)
        actual = restored.step_power(2, 0, 15, held_current_a=-20)
        self.assert_same_observations(expected, actual)

    def test_bad_worker_trial_id_or_duplicate_index_never_commits(self):
        def wrong_trial(result):
            result["trial_id"] += 1
            return result

        def duplicate_index(result):
            index, payload = result["cells"][0]
            result["cells"][1] = (index, result["cells"][1][1])
            return result

        for transform in (wrong_trial, duplicate_index):
            with self.subTest(transform=transform.__name__):
                pack = self.make_pack(2)
                pack._parallel_executors[-1].transform_result = transform
                before = pack.checkpoint()
                with self.assertRaises((StepRejectedError, ValueError)):
                    pack.step_power(3, 0, 20, held_current_a=30)
                self.assertEqual(before, pack.checkpoint())
                self.assertEqual([e.commit_calls for e in pack.engines], [0] * 8)


@unittest.skipUnless(os.environ.get("EV_DFN_RUN_PARALLEL_PHYSICS") == "1",
                     "real short DFN probe is opt-in and must be scheduled explicitly")
class ParallelPackRealDFNTests(unittest.TestCase):
    """Same full DFN, mesh, solver and interval; only worker scheduling differs."""

    def make_pack(self, workers, checkpoint=None):
        config = dict(series=2, parallel=2, modules=1, resolution="full",
                      initial_soc_pct=60, initial_temperature_c=20,
                      aging_enabled=False, dynamic_fit=True, mesh=DEFAULT_MESH,
                      share_compiled_graph=True, parallel_workers=workers,
                      seed=2026)
        pack = DFNPack(config, checkpoint=checkpoint, progress=lambda _: None)
        close = getattr(pack, "close", None)
        if close is not None:
            self.addCleanup(close)
        return pack

    def assert_physical_observations_match(self, expected, actual):
        self.assertEqual(expected["time_s"], actual["time_s"])
        self.assertAlmostEqual(expected["pack_voltage_v"], actual["pack_voltage_v"], delta=1e-5)
        self.assertAlmostEqual(expected["pack_current_a"], actual["pack_current_a"], delta=1e-6)
        for key in ("soc_reference_pct", "soc_bms_pct", "cumulative_discharge_ah",
                    "cumulative_charge_ah", "age_days", "efc"):
            self.assertAlmostEqual(expected[key], actual[key], delta=1e-7, msg=key)
        self.assertEqual(len(expected["cells"]), len(actual["cells"]))
        for first, second in zip(expected["cells"], actual["cells"]):
            for key in ("cell_id", "series_group", "parallel_branch", "module_id", "independent_engine_id"):
                self.assertEqual(first[key], second[key])
            for key in ("voltage_v", "temperature_c", "soc_pct"):
                self.assertAlmostEqual(first[key], second[key], delta=2e-6, msg=key)
            self.assertAlmostEqual(first["current_a"], second["current_a"], delta=1e-5)

    def test_short_full_dfn_serial_parallel_discharge_charge_and_rest(self):
        serial, parallel = self.make_pack(1), self.make_pack(2)
        for current in (30.0, -20.0, 0.0):
            expected = serial.step_power(1, 0, 20, held_current_a=current)
            actual = parallel.step_power(1, 0, 20, held_current_a=current)
            self.assert_physical_observations_match(expected, actual)
            for first, second in zip(serial.engines, parallel.engines):
                a, b = first.state, second.state
                self.assertEqual(a["time_s"], b["time_s"])
                self.assertEqual(a["counters"]["accepted_steps"], b["counters"]["accepted_steps"])
                for key in ("net_discharge_ah", "discharge_ah", "charge_ah", "throughput_ah"):
                    self.assertAlmostEqual(a["counters"][key], b["counters"][key], delta=1e-8)
            for offset in (0, 2):
                pair = actual["cells"][offset:offset + 2]
                self.assertAlmostEqual(sum(c["current_a"] for c in pair), current, delta=1e-9)
                self.assertLessEqual(abs(pair[0]["voltage_v"] - pair[1]["voltage_v"]), 1e-6)
            self.assertAlmostEqual(sum(actual["group_voltages_v"]), actual["pack_voltage_v"], delta=1e-9)

    def test_full_dfn_checkpoint_moves_between_serial_and_parallel_policies(self):
        serial = self.make_pack(1)
        serial.step_power(1, 0, 20, held_current_a=25)
        parallel = self.make_pack(2, checkpoint=serial.checkpoint())
        self.assertEqual(serial.signature, parallel.signature)
        self.assert_physical_observations_match(serial.state, parallel.state)
        expected = serial.step_power(1, 0, 20, held_current_a=-15)
        actual = parallel.step_power(1, 0, 20, held_current_a=-15)
        self.assert_physical_observations_match(expected, actual)
        serial_again = self.make_pack(1, checkpoint=parallel.checkpoint())
        self.assert_physical_observations_match(parallel.state, serial_again.state)


if __name__ == "__main__":
    unittest.main()
