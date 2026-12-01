"""A persistent, single-cell Doyle--Fuller--Newman (P2D) electrochemical engine.

Positive current discharges the cell, following PyBaMM's convention. Coulomb
counting is reported only as a reference SOC; it is never a capacity-SOH estimate.
Accepted electrochemical state and counters commit together after a full interval.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pybamm
from scipy.sparse.linalg import spsolve

from .checkpoint import SCHEMA_VERSION, content_hash, finite_json, seal_checkpoint, validate_checkpoint
from .parameters import bind_identity, parameter_hash


DEFAULT_OPTIONS = {"thermal": "lumped", "SEI": "solvent-diffusion limited",
                   "lithium plating": "none"}
DEFAULT_MESH = {"x_n": 20, "x_s": 20, "x_p": 20, "r_n": 20, "r_p": 20}
# Atol 1e-9 drives the E78 candidate's near-zero rest/SEI flux into IDA
# roundoff convergence failures on some radial meshes. 1e-8 resolves rest
# consistently; its 60 s profile differs by <3e-8 V from the tighter solve.
DEFAULT_SOLVER_SETTINGS = {"rtol": 1e-7, "atol": 1e-8, "root_tol": 1e-7}
CURRENT_INPUT = "Current function [A]"
AMBIENT_INPUT = "Ambient temperature [K]"
AREA_INPUT = "Number of electrodes connected in parallel to make a cell"
CONTACT_INPUT = "Contact resistance [Ohm]"
HEAT_TRANSFER_INPUT = "Total heat transfer coefficient [W.m-2.K-1]"


class StepRejectedError(RuntimeError):
    """An attempted interval did not finish; the accepted state is unchanged."""

    def __init__(self, *args, event: dict | None = None):
        super().__init__(*args)
        self.event = event or {}


StepRejected = StepRejectedError


def _number(value: Any, name: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _json_configuration(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_configuration(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_configuration(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class DFNCellEngine:
    """Build the DFN using the actual supplied parameter dictionary.

    ``identity`` must name the cell and its provenance. Its content hash is checked
    against the supplied ParameterValues, then included in every checkpoint.
    ``mesh`` maps x_n/x_s/x_p/r_n/r_p to finite-volume point counts. A checkpoint
    can resume only with exactly the same parameters, runtime, and configuration.
    """

    def __init__(self, parameter_values: pybamm.ParameterValues, *, identity: dict,
                 options: dict | None = None, mesh: dict | None = None,
                 initial_soc: float = 0.6, initial_temperature_c: float = 25.0,
                 solver_settings: dict | None = None, checkpoint: dict | None = None,
                 empirical_aging: bool = False, initial_capacity_retention: float = 1.0,
                 initial_extra_resistance_ohm: float = 0.0,
                 thermal_boundary_conductance_w_k: float | None = None,
                 runtime_thermal_boundary: bool = False):
        self.identity = bind_identity(parameter_values, identity)
        self.initial_soc = _number(initial_soc, "initial_soc")
        self.initial_temperature_c = _number(initial_temperature_c, "initial_temperature_c")
        if not 0 <= self.initial_soc <= 1:
            raise ValueError("initial_soc must be between zero and one")
        if self.initial_temperature_c <= -273.15:
            raise ValueError("initial temperature must be above absolute zero")
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self.empirical_aging = bool(empirical_aging)
        self.initial_capacity_retention = _number(initial_capacity_retention, "initial_capacity_retention")
        self.initial_extra_resistance_ohm = _number(initial_extra_resistance_ohm, "initial_extra_resistance_ohm")
        if not 0.1 <= self.initial_capacity_retention <= 1.05 or self.initial_extra_resistance_ohm < 0:
            raise ValueError("Invalid initial empirical aging factors")
        if self.empirical_aging:
            if self.options["SEI"] != "none" or self.options["lithium plating"] != "none":
                raise ValueError("Empirical capacity aging cannot be combined with native SEI/plating losses")
            self.options["contact resistance"] = "true"
        if self.options["thermal"] != "lumped":
            raise ValueError("This engine requires the lumped thermal model")
        if self.options["SEI"] not in ("none", "solvent-diffusion limited"):
            raise ValueError("SEI must be none or solvent-diffusion limited")
        if self.options["SEI"] == "none" and self.options["lithium plating"] != "none":
            raise ValueError("Plating is disabled in the empirical-aging configuration")
        if self.options["lithium plating"] not in ("none", "partially reversible"):
            raise ValueError("lithium plating must be none or partially reversible")
        # Composite graphite/silicon particles require two radial domains. Keep
        # the existing single-phase defaults unchanged for E78 checkpoints.
        phases = self.options.get("particle phases", ("1", "1"))
        if phases == ("2", "1"):
            default_mesh = {"x_n": 20, "x_s": 20, "x_p": 20,
                            "r_n": 20, "r_n_prim": 20, "r_n_sec": 20, "r_p": 20}
        else:
            default_mesh = DEFAULT_MESH
        self.mesh = {**default_mesh, **(mesh or {})}
        if set(self.mesh) != set(default_mesh):
            raise ValueError("mesh domains must match the configured particle phases")
        for name, points in self.mesh.items():
            if isinstance(points, bool) or not isinstance(points, int) or points < 3:
                raise ValueError(f"mesh.{name} must be an integer of at least 3")
        self.solver_settings = {**DEFAULT_SOLVER_SETTINGS, **(solver_settings or {})}
        if set(self.solver_settings) - {"rtol", "atol", "root_tol", "options"}:
            raise ValueError("solver_settings accepts rtol, atol, root_tol and IDAKLU options")
        for name in ("rtol", "atol", "root_tol"):
            self.solver_settings[name] = _number(self.solver_settings[name], name)
            if self.solver_settings[name] <= 0:
                raise ValueError(f"{name} must be positive")

        # Copy before adding inputs/initial temperature: a caller's ParameterValues
        # and its original provenance fingerprint must remain unchanged.
        self.parameter_values = parameter_values.copy()
        self.nominal_capacity_ah = _number(
            self.parameter_values["Nominal cell capacity [A.h]"], "nominal_capacity_ah")
        if self.nominal_capacity_ah <= 0:
            raise ValueError("Nominal cell capacity must be positive")
        self.parameter_values.update({CURRENT_INPUT: "[input]", AMBIENT_INPUT: "[input]",
                                      "Initial temperature [K]": self.initial_temperature_c + 273.15})
        self.runtime_thermal_boundary = runtime_thermal_boundary
        self.cooling_area_m2 = float(self.parameter_values["Cell cooling surface area [m2]"])
        if thermal_boundary_conductance_w_k is not None:
            conductance = _number(thermal_boundary_conductance_w_k, "thermal_boundary_conductance_w_k")
            if conductance <= 0:
                raise ValueError("Cell-to-boundary thermal conductance must be positive")
            self.parameter_values.update({HEAT_TRANSFER_INPUT: conductance / self.cooling_area_m2})
        base_heat_transfer = float(self.parameter_values[HEAT_TRANSFER_INPUT])
        self.thermal_boundary_conductance_w_k = base_heat_transfer * self.cooling_area_m2
        if runtime_thermal_boundary:
            self.parameter_values.update({HEAT_TRANSFER_INPUT: "[input]"})
        self.base_interfaces = float(self.parameter_values[AREA_INPUT])
        self.base_contact_ohm = float(self.parameter_values.get(CONTACT_INPUT, 0.0))
        if self.empirical_aging:
            self.parameter_values.update({AREA_INPUT: "[input]", CONTACT_INPUT: "[input]"})
        model = pybamm.lithium_ion.DFN(options=self.options)
        solver = pybamm.IDAKLUSolver(**self.solver_settings, on_failure="error")
        var_pts = {getattr(pybamm.standard_spatial_vars, key): value
                   for key, value in self.mesh.items()}
        self.simulation = pybamm.Simulation(model, parameter_values=self.parameter_values,
                                            solver=solver, var_pts=var_pts)
        self._fingerprint = _json_configuration({
            "model": "PyBaMM lithium_ion.DFN", "pybamm_version": pybamm.__version__,
            "parameter_sha256": self.identity["parameter_sha256"],
            "effective_parameter_sha256": parameter_hash(self.parameter_values),
            "identity": self.identity, "options": dict(model.options),
            "mesh": self.mesh, "solver_settings": self.solver_settings,
            "initial_soc": self.initial_soc,
            "initial_temperature_c": self.initial_temperature_c,
            "empirical_aging_coupling": ("effective_accessible_area_plus_contact_resistance_v1"
                                         if self.empirical_aging else "none"),
            "initial_capacity_retention": self.initial_capacity_retention,
            "initial_extra_resistance_ohm": self.initial_extra_resistance_ohm,
            "initialization": "consistent_semi_explicit_DAE_at_t0_v1",
        })
        if runtime_thermal_boundary:
            self._fingerprint["runtime_thermal_boundary"] = True
        finite_json(self._fingerprint)
        self._inputs = {CURRENT_INPUT: 0.0, AMBIENT_INPUT: self.initial_temperature_c + 273.15}
        if runtime_thermal_boundary:
            self._inputs[HEAT_TRANSFER_INPUT] = base_heat_transfer
        if self.empirical_aging:
            self._inputs.update({AREA_INPUT: self.base_interfaces * self.initial_capacity_retention,
                                 CONTACT_INPUT: self.base_contact_ohm + self.initial_extra_resistance_ohm})
        # PyBaMM's solver stores input vectors in sorted-name order. Manually
        # constructed t=0/restored Solutions must use that same order, otherwise
        # cached processed variables can interpret contact resistance as ambient
        # temperature after the first step.
        self._inputs = dict(sorted(self._inputs.items()))
        self._counters = {"accepted_steps": 0, "net_discharge_ah": 0.0,
                          "discharge_ah": 0.0, "charge_ah": 0.0, "throughput_ah": 0.0}
        if checkpoint is not None:
            self._restore(checkpoint)
        else:
            self._accepted_solution = self._initialize_at_zero()
            self._assert_solution(self._accepted_solution)

    def _initialize_at_zero(self):
        """Solve the DAE's initial algebraic equations without advancing time.

        A disposable forward solve is unreliable for stiff plating kinetics:
        IDA's initial step-size selection can fail even when the actual requested
        current interval solves. Public consistent-state initialization avoids
        introducing an arbitrary microscopic time scale. Differential derivatives
        follow M*y'=rhs; algebraic derivatives start at zero, matching IDAKLU's
        semi-explicit DAE initialization convention.
        """
        self.simulation.build(initial_soc=self.initial_soc, inputs=self._inputs)
        model, solver = self.simulation.built_model, self.simulation.solver
        solver.set_up(model, inputs=self._inputs)
        y = np.asarray(solver.calculate_consistent_state(
            model, time=0.0, inputs=[self._inputs])[0], dtype=float).reshape(-1, 1)
        rhs = np.asarray(model.concatenated_rhs.evaluate(
            0.0, y=y, inputs=self._inputs), dtype=float).reshape(-1)
        yp = np.zeros_like(y)
        differential_mass = model.mass_matrix.entries[:model.len_rhs, :model.len_rhs]
        yp[:model.len_rhs, 0] = spsolve(differential_mass, rhs)
        # Preserve the solver's termination safeguards at the initial state too.
        for event in model.events:
            if event.event_type == pybamm.EventType.TERMINATION:
                value = np.asarray(event.expression.evaluate(0.0, y=y, inputs=self._inputs), dtype=float)
                if not np.isfinite(value).all():
                    raise StepRejectedError(f"DFN initial event expression is non-finite: {event.name}")
                if np.any(value <= 0):
                    raise StepRejectedError(f"DFN initial state violates event: {event.name}", event={
                        "native_event_name": event.name, "native_event_detection": "initial_state",
                        "native_event_time_s": 0.0,
                    })
        return pybamm.Solution([np.array([0.0])], [y], model, self._inputs,
                               all_yps=[yp])

    def _assert_solution(self, solution) -> None:
        y = np.asarray(solution.all_ys[-1], dtype=float)
        if y.size == 0 or not np.isfinite(y).all():
            raise StepRejectedError("DFN solver returned an empty or non-finite state")
        if solution.all_yps is None or not np.isfinite(np.asarray(solution.all_yps[-1])).all():
            raise StepRejectedError("DFN solver did not return finite DAE derivatives")
        if not np.isfinite(solution.t).all():
            raise StepRejectedError("DFN solver returned non-finite time")

    def _restore(self, payload: dict) -> None:
        validate_checkpoint(payload)
        if payload.get("engine") != "DFNCellEngine":
            raise ValueError("Checkpoint is not a DFNCellEngine state")
        if payload.get("fingerprint") != self._fingerprint:
            raise ValueError("Checkpoint parameter/runtime/mesh/options fingerprint mismatch")
        saved_time = _number(payload.get("time_s"), "checkpoint time_s")
        if saved_time < 0:
            raise ValueError("Checkpoint time must be nonnegative")
        saved_inputs = payload.get("inputs")
        if not isinstance(saved_inputs, dict) or set(saved_inputs) != set(self._inputs):
            raise ValueError("Checkpoint inputs are incomplete")
        saved_inputs = {key: _number(value, f"input {key}")
                        for key, value in sorted(saved_inputs.items())}
        counters = payload.get("counters")
        if not isinstance(counters, dict) or set(counters) != set(self._counters):
            raise ValueError("Checkpoint counters are incomplete")
        if (isinstance(counters["accepted_steps"], bool)
                or not isinstance(counters["accepted_steps"], int)
                or counters["accepted_steps"] < 0):
            raise ValueError("Checkpoint accepted_steps must be a nonnegative integer")
        for name in ("discharge_ah", "charge_ah", "throughput_ah"):
            if _number(counters[name], name) < 0:
                raise ValueError("Checkpoint cumulative charge cannot be negative")
        # The signed ledger and the two positive ledgers independently sum the
        # same binary64 increments. For a balanced cycle the two large positive
        # sums cancel; relative tolerance on the near-zero difference is invalid.
        # Allow accumulated roundoff on the exchanged charge, bounded to one
        # part in a billion even for exceptionally long histories.
        gross_ah = counters["discharge_ah"] + counters["charge_ah"]
        steps = min(counters["accepted_steps"] + 2, 5_000_000)
        roundoff_fraction = min(2 * steps * math.ulp(1.0), 1e-9)
        net_tolerance_ah = max(1e-12, roundoff_fraction * gross_ah)
        if not math.isfinite(gross_ah) or not math.isclose(
                _number(counters["net_discharge_ah"], "net_discharge_ah"),
                counters["discharge_ah"] - counters["charge_ah"],
                rel_tol=0.0, abs_tol=net_tolerance_ah):
            raise ValueError("Checkpoint net charge counter is inconsistent")
        if not math.isclose(counters["throughput_ah"],
                            counters["discharge_ah"] + counters["charge_ah"], abs_tol=1e-12):
            raise ValueError("Checkpoint throughput counter is inconsistent")
        self.simulation.build(initial_soc=self.initial_soc, inputs=saved_inputs)
        y = np.asarray(payload.get("y"), dtype=float)
        yp = np.asarray(payload.get("yp"), dtype=float)
        expected = self.simulation.built_model.len_rhs_and_alg
        if y.shape != (expected,) or yp.shape != (expected,):
            raise ValueError("Checkpoint full DAE state/derivative dimension mismatch")
        self._accepted_solution = pybamm.Solution(
            [np.array([saved_time])], [y[:, None]], self.simulation.built_model,
            saved_inputs, all_yps=[yp[:, None]])
        self._assert_solution(self._accepted_solution)
        self._inputs = saved_inputs
        self._counters = copy.deepcopy(counters)
        # Observables are reconstructed from y, never used as a surrogate state.
        finite_json(self.state)

    @property
    def state(self) -> dict:
        solution = self._accepted_solution

        def field(name: str) -> np.ndarray:
            result = np.asarray(solution[name].entries, dtype=float)
            last = result[..., -1] if result.ndim else result
            if not np.isfinite(last).all():
                raise StepRejectedError(f"Non-finite DFN observable: {name}")
            return last

        def scalar(name: str) -> float:
            return float(np.mean(field(name)))

        electrolyte = field("Electrolyte concentration [mol.m-3]")
        diagnostic_variables = {
            "negative_sei_thickness_m": "X-averaged negative SEI thickness [m]",
            "lithium_inventory_loss_pct": "Loss of lithium inventory [%]",
            "negative_sei_lithium_loss_mol": "Loss of lithium to negative SEI [mol]",
            "negative_plating_lithium_loss_mol": "Loss of lithium to negative lithium plating [mol]",
            "side_reaction_capacity_loss_ah": "Total capacity lost to side reactions [A.h]",
        }
        diagnostics = {key: scalar(name) if name in solution.all_models[-1].variables else 0.0
                       for key, name in diagnostic_variables.items()}
        soc_electrode = None
        definition = self.identity.get("initial_stoichiometry_definition")
        if definition and "Negative electrode stoichiometry" in solution.all_models[-1].variables:
            x = scalar("Negative electrode stoichiometry")
            soc_electrode = (x - definition["x_0"]) / (definition["x_100"] - definition["x_0"])
        result = {
            "time_s": float(solution.t[-1]), "cell_current_a": self._inputs[CURRENT_INPUT],
            "ambient_c": self._inputs[AMBIENT_INPUT] - 273.15,
            "voltage_v": scalar("Voltage [V]"),
            "temperature_c": scalar("Volume-averaged cell temperature [K]") - 273.15,
            "reference_soc": self.initial_soc - self._counters["net_discharge_ah"] / self.nominal_capacity_ah,
            "reference_soc_basis": "initial_soc_minus_net_discharge_ah_over_nominal_capacity",
            "soc_electrode_reference": soc_electrode,
            "nominal_capacity_ah": self.nominal_capacity_ah,
            "capacity_soh": None, "capacity_soh_reason": "reference_performance_test_required",
            "electrolyte_concentration_min_mol_m3": float(np.min(electrolyte)),
            "electrolyte_concentration_max_mol_m3": float(np.max(electrolyte)),
            "counters": copy.deepcopy(self._counters), "_diagnostics": diagnostics,
        }
        finite_json(result)
        return result

    def _mean_temperature_c(self, solution, dt: float) -> float:
        temperatures = np.asarray(solution["Volume-averaged cell temperature [K]"].entries).reshape(-1)
        return float(np.trapezoid(temperatures, solution.t) / dt) - 273.15

    def preview_step(self, dt: float, cell_current_a: float, ambient_c: float, *,
                     capacity_retention: float = 1.0, extra_resistance_ohm: float = 0.0,
                     interval_sample_s: float | None = None,
                     heat_transfer_coefficient_w_m2_k: float | None = None,
                     interpolate_interval_samples: bool = False) -> dict:
        """Solve an interval without accepting it, for pack circuit iteration.

        Candidates contain a runtime Solution object, never a serializable
        checkpoint. A token binds them to this engine's still-accepted state.
        """
        dt = _number(dt, "dt")
        current = _number(cell_current_a, "cell_current_a")
        ambient = _number(ambient_c, "ambient_c")
        if dt <= 0:
            raise ValueError("dt must be positive")
        sample_times = None
        if interval_sample_s is not None:
            sample_period = _number(interval_sample_s, "interval_sample_s")
            if sample_period <= 0:
                raise ValueError("interval_sample_s must be positive")
            sample_times = np.linspace(0.0, dt, int(np.ceil(dt / sample_period)) + 1)
        if ambient <= -273.15:
            raise ValueError("ambient_c must be above absolute zero")
        inputs = {CURRENT_INPUT: current, AMBIENT_INPUT: ambient + 273.15}
        conductance = self.thermal_boundary_conductance_w_k
        if self.runtime_thermal_boundary:
            heat_transfer = (self._inputs[HEAT_TRANSFER_INPUT] if heat_transfer_coefficient_w_m2_k is None else
                             _number(heat_transfer_coefficient_w_m2_k, "heat_transfer_coefficient_w_m2_k"))
            if heat_transfer <= 0:
                raise ValueError("Heat transfer coefficient must be positive")
            inputs[HEAT_TRANSFER_INPUT] = heat_transfer
            conductance = heat_transfer * self.cooling_area_m2
        elif heat_transfer_coefficient_w_m2_k is not None:
            raise ValueError("A variable heat-transfer coefficient requires the runtime thermal boundary")
        retention = _number(capacity_retention, "capacity_retention")
        extra_r = _number(extra_resistance_ohm, "extra_resistance_ohm")
        if not 0.1 <= retention <= 1.05 or extra_r < 0:
            raise ValueError("Empirical aging factors are outside positive physical bounds")
        if self.empirical_aging:
            inputs.update({AREA_INPUT: self.base_interfaces * retention,
                           CONTACT_INPUT: self.base_contact_ohm + extra_r})
        elif retention != 1.0 or extra_r != 0.0:
            raise ValueError("Aging factors require the explicit empirical-aging engine")
        inputs = dict(sorted(inputs.items()))
        expected_end = float(self._accepted_solution.t[-1]) + dt
        try:
            # Simulation.step stores its return value even for an event-shortened
            # interval. Never allow that mutable cache to select our start state.
            integration_times = ([0.0, dt] if interpolate_interval_samples and sample_times is not None
                                 else sample_times)
            candidate = self.simulation.step(
                dt, starting_solution=self._accepted_solution, inputs=inputs, save=False,
                t_eval=integration_times)
            self._assert_solution(candidate)
            time_tolerance = max(1e-9, abs(expected_end) * 1e-12)
            if (candidate.termination != "final time"
                    or abs(float(candidate.t[-1]) - expected_end) > time_tolerance):
                event = {}
                if candidate.termination.startswith("event: "):
                    event = {
                        "native_event_name": candidate.termination.removeprefix("event: "),
                        "native_event_detection": "solver_event",
                        "native_event_time_s": float(candidate.t[-1]),
                    }
                    event_voltage = float(np.asarray(candidate.last_state["Voltage [V]"].entries).item())
                    if math.isfinite(event_voltage):
                        event["native_event_voltage_v"] = event_voltage
                raise StepRejectedError(
                    f"DFN interval rejected at {float(candidate.t[-1]):.12g} s; "
                    f"requested end {expected_end:.12g} s; termination={candidate.termination}", event=event)
            accepted = candidate.last_state
            # Evaluate every reported observable before committing the state.
            old_solution, old_inputs = self._accepted_solution, self._inputs
            try:
                self._accepted_solution, self._inputs = accepted, inputs
                self.state
            finally:
                self._accepted_solution, self._inputs = old_solution, old_inputs
        except StepRejectedError:
            raise
        except Exception as error:
            event = {}
            # PyBaMM raises before returning a Solution when a new applied current
            # already violates a limit. Only this diagnostic identifies a boundary
            # observation; generic numerical errors have no observed event time.
            names, separator, _ = str(error).partition(" are non-positive at initial conditions")
            if isinstance(error, pybamm.SolverError) and separator and names.startswith("Events ["):
                matching = [e.name for e in self.simulation.built_model.events
                            if e.event_type == pybamm.EventType.TERMINATION and repr(e.name) in names]
                if matching:
                    event = {"native_event_name": ", ".join(matching),
                             "native_event_detection": "phase_start",
                             "native_event_time_s": float(self._accepted_solution.t[-1])}
            raise StepRejectedError(f"DFN interval rejected: {error}", event=event) from error
        charge = current * dt / 3600.0
        counters = dict(self._counters)
        counters["accepted_steps"] += 1
        counters["net_discharge_ah"] += charge
        counters["discharge_ah"] += max(charge, 0.0)
        counters["charge_ah"] += max(-charge, 0.0)
        counters["throughput_ah"] += abs(charge)
        mean_temperature = self._mean_temperature_c(candidate, dt)
        preview = {"owner": self, "start": self._accepted_solution,
                   "solution": accepted, "inputs": inputs, "counters": counters,
                   "mean_temperature_c": mean_temperature,
                   "mean_heat_to_boundary_w": conductance * (mean_temperature - ambient)}
        if sample_times is not None:
            preview["interval_solution"] = candidate
            if interpolate_interval_samples:
                # Sparse solver stops keep IDAKLU's full state and derivative
                # vectors. The independent monitoring grid uses Hermite output.
                grid = np.linspace(candidate.t[0], candidate.t[-1], len(sample_times))
                preview["interval_sample_times"] = np.unique(np.r_[grid, candidate.t])
        return preview

    def preview_state(self, candidate: dict) -> dict:
        if candidate.get("owner") is not self or candidate.get("start") is not self._accepted_solution:
            raise ValueError("Stale or foreign DFN trial")
        previous = self.runtime_snapshot()
        try:
            self._accepted_solution = candidate["solution"]
            self._inputs = candidate["inputs"]
            self._counters = candidate["counters"]
            return self.state
        finally:
            self.restore_runtime(previous)

    def commit_preview(self, candidate: dict) -> dict:
        state = self.preview_state(candidate)
        self._accepted_solution = candidate["solution"]
        self._inputs = candidate["inputs"]
        self._counters = candidate["counters"]
        return state

    def runtime_snapshot(self) -> tuple:
        """An in-process rollback point, distinct from persisted full DAE state."""
        return self._accepted_solution, self._inputs, self._counters

    def restore_runtime(self, snapshot: tuple) -> None:
        self._accepted_solution, self._inputs, self._counters = snapshot

    def step(self, dt: float, cell_current_a: float, ambient_c: float, **aging) -> dict:
        self.commit_preview(self.preview_step(dt, cell_current_a, ambient_c, **aging))
        return self.state

    def checkpoint(self) -> dict:
        solution = self._accepted_solution
        payload = {
            "schema_version": SCHEMA_VERSION, "engine": "DFNCellEngine",
            "fingerprint": copy.deepcopy(self._fingerprint),
            "fingerprint_sha256": content_hash(self._fingerprint),
            "time_s": float(solution.t[-1]),
            "y": np.asarray(solution.all_ys[-1], dtype=float)[:, -1].tolist(),
            "yp": np.asarray(solution.all_yps[-1], dtype=float)[:, -1].tolist(),
            "inputs": copy.deepcopy(self._inputs), "counters": copy.deepcopy(self._counters),
            "state": self.state,
        }
        return seal_checkpoint(payload)
