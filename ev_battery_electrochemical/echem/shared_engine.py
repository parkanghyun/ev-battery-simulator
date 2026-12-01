"""One processed DFN graph, genuinely separate per-cell electrochemical states.

This optimization is deliberately limited to cells with common constitutive
functions, initialization SOC/temperature, mesh, and solver settings. Only
nominal capacity and active-interface area may vary by the same positive factor.
The dimensional DFN current density uses each cell's area INPUT. The reference
SOC bookkeeping uses each cell's nominal Ah separately.

No representative state is cloned after driving. Each cell owns its full y/yp
Solution, input dictionary, counters, preview tokens, and persisted checkpoint.
The shared Simulation/solver's mutable caches are serialized by an RLock, and
every step explicitly supplies the cell's accepted starting_solution.
"""
from __future__ import annotations

import copy
import threading

import casadi
import numpy as np
import pybamm

from .checkpoint import content_hash, finite_json
from .engine import (AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT,
                     DFNCellEngine, StepRejectedError, _number)
from .parameters import bind_identity, parameter_hash

CAPACITY = "Nominal cell capacity [A.h]"
DIAGNOSTICS = {
    "negative_sei_thickness_m": "X-averaged negative SEI thickness [m]",
    "lithium_inventory_loss_pct": "Loss of lithium inventory [%]",
    "negative_sei_lithium_loss_mol": "Loss of lithium to negative SEI [mol]",
    "negative_plating_lithium_loss_mol": "Loss of lithium to negative lithium plating [mol]",
    "side_reaction_capacity_loss_ah": "Total capacity lost to side reactions [A.h]",
}


class SharedDFNTemplate:
    """Build once; call ``create_cell`` for independent capacity-scattered cells.

    Use a separate template for a different initial SOC or temperature. Material,
    geometry other than effective interface count, or cooling coefficients may
    not be silently varied on an already processed graph.
    """
    def __init__(self, parameter_values: pybamm.ParameterValues, *, identity: dict, **common):
        if common.get("checkpoint") is not None:
            raise ValueError("Restore cell checkpoints on create_cell, not on the template")
        if not common.get("empirical_aging", False):
            raise ValueError("Shared DFN requires explicit area/contact input mode")
        self.lock = threading.RLock()
        self.parameter_values = parameter_values.copy()
        self.base_identity = bind_identity(self.parameter_values, identity)
        self.base_parameter_sha256 = parameter_hash(self.parameter_values)
        self.prototype = DFNCellEngine(self.parameter_values, identity=self.base_identity, **common)
        self.graph_signature = content_hash(self.prototype._fingerprint)
        self.cells_created = 0
        self._compile_observer()

    def _compile_observer(self):
        """Convert the same discretized expressions once, with unchanged units.

        This follows Solution.process_casadi_var's input-name layout and adds no
        reduced physics or interpolation. No ProcessedVariable object is needed
        for each trial/cell when only the current endpoint is required.
        """
        model = self.prototype.simulation.built_model
        self.input_names = tuple(self.prototype._inputs)
        t = casadi.MX.sym("t")
        y = casadi.MX.sym("y", model.len_rhs_and_alg)
        inputs = casadi.MX.sym("inputs", len(self.input_names))
        inputs_dict = {key: inputs[index] for index,key in enumerate(self.input_names)}
        def expression(name):
            return model.get_processed_variable_or_event(name).to_casadi(t,y,inputs=inputs_dict)
        def mean(name):
            v = casadi.vec(expression(name))
            return casadi.sum1(v) / v.numel()
        electrolyte = expression("Electrolyte concentration [mol.m-3]")
        self.has_stoichiometry = "Negative electrode stoichiometry" in model.variables
        outputs = [mean("Voltage [V]"),mean("Volume-averaged cell temperature [K]"),
                   mean("Negative electrode stoichiometry") if self.has_stoichiometry else 0.,
                   casadi.mmin(electrolyte),casadi.mmax(electrolyte)]
        outputs.extend(mean(name) if name in model.variables else 0. for name in DIAGNOSTICS.values())
        vector = casadi.vertcat(*outputs)
        vector = (vector - 1.) + 1.
        self.observer = casadi.Function("shared_DFN_endpoint_observables", [t,y,inputs], [vector])
        self.temperature = casadi.Function("shared_DFN_temperature", [t,y,inputs],
                                            [outputs[1]])
        # Match PyBaMM's ordinary VM expansion where the constitutive functions
        # support it; some interpolants deliberately keep an MX function.
        try:
            self.observer = self.observer.expand()
            self.temperature = self.temperature.expand()
        except RuntimeError as error:
            if "'eval_sx' not defined for" not in str(error):
                raise
        if self.prototype.solver_settings.get("options",{}).get("compile",False):
            # Evaluate the same endpoint/temperature expressions in native C.
            # The M50T execution policy has already selected a CPU/runtime-
            # scoped cache. Keep the adaptive samples and trapezoidal rule.
            from pybamm.codegen.compilation import aot_compile
            self.observer,self.temperature=aot_compile([self.observer,self.temperature])
            if any(fn.class_name()!="External" for fn in (self.observer,self.temperature)):
                raise RuntimeError("Native DFN observer compilation fell back to the CasADi VM")

    def create_cell(self, parameter_values: pybamm.ParameterValues | None = None, *,
                    identity: dict | None = None, capacity_scale: float | None = None,
                    checkpoint: dict | None = None):
        with self.lock:
            if parameter_values is None:
                factor = _number(1.0 if capacity_scale is None else capacity_scale, "capacity_scale")
                if not 0.5 <= factor <= 1.5:
                    raise ValueError("Capacity scatter must remain in 0.5..1.5")
                parameters = self.parameter_values.copy()
                parameters.update({CAPACITY: float(parameters[CAPACITY]) * factor,
                                   AREA_INPUT: float(parameters[AREA_INPUT]) * factor})
            else:
                if capacity_scale is not None:
                    raise ValueError("Supply actual parameters or capacity_scale, not both")
                parameters = parameter_values.copy()
                factor = float(parameters[CAPACITY]) / float(self.parameter_values[CAPACITY])
            area_factor = float(parameters[AREA_INPUT]) / float(self.parameter_values[AREA_INPUT])
            if not 0.5 <= factor <= 1.5 or not np.isclose(factor, area_factor, rtol=1e-12, atol=1e-12):
                raise ValueError("Only proportionally scaled capacity/interface scatter can share a graph")
            normalized = parameters.copy()
            normalized.update({CAPACITY: self.parameter_values[CAPACITY],
                               AREA_INPUT: self.parameter_values[AREA_INPUT]})
            if parameter_hash(normalized) != self.base_parameter_sha256:
                raise ValueError("Cell material/geometry parameters differ from the shared graph")
            if identity is None:
                identity = copy.deepcopy(self.base_identity)
                identity.pop("parameter_sha256", None)
                identity["capacity_scatter_factor"] = factor
            bound_identity = bind_identity(parameters, identity)
            cell = SharedDFNCellEngine(self, parameters, bound_identity, checkpoint=checkpoint)
            self.cells_created += 1
            return cell


class SharedDFNCellEngine(DFNCellEngine):
    """DFNCellEngine interface with a shared graph and an independent Solution."""
    @staticmethod
    def batch_eligible(engines):
        from .m50t_native_batch import eligible
        return eligible(engines)

    @staticmethod
    def preview_batch(engines,dt,currents,boundaries,retentions,resistances):
        from .m50t_native_batch import preview_batch
        return preview_batch(engines,dt,currents,boundaries,retentions,resistances)

    def __init__(self, template: SharedDFNTemplate, parameters, identity, *, checkpoint=None):
        self.template = template
        original = template.prototype
        for name in ("initial_soc", "initial_temperature_c", "empirical_aging",
                     "initial_capacity_retention", "initial_extra_resistance_ohm",
                     "thermal_boundary_conductance_w_k"):
            setattr(self, name, getattr(original, name))
        self.identity = identity
        self.options = copy.deepcopy(original.options)
        self.mesh = copy.deepcopy(original.mesh)
        self.solver_settings = copy.deepcopy(original.solver_settings)
        self.nominal_capacity_ah = float(parameters[CAPACITY])
        self.base_interfaces = float(parameters[AREA_INPUT])
        self.base_contact_ohm = float(parameters.get(CONTACT_INPUT, 0.0))
        self.parameter_values = parameters.copy()
        self.parameter_values.update({CURRENT_INPUT: "[input]", AMBIENT_INPUT: "[input]",
                                      AREA_INPUT: "[input]", CONTACT_INPUT: "[input]",
                                      "Initial temperature [K]": self.initial_temperature_c + 273.15,
                                      "Total heat transfer coefficient [W.m-2.K-1]":
                                          original.parameter_values["Total heat transfer coefficient [W.m-2.K-1]"]})
        self.simulation = original.simulation
        self._fingerprint = copy.deepcopy(original._fingerprint)
        self._fingerprint.update({
            "identity": copy.deepcopy(identity),
            "parameter_sha256": identity["parameter_sha256"],
            "effective_parameter_sha256": parameter_hash(self.parameter_values),
            "shared_graph_sha256": template.graph_signature,
            "state_storage": "independent_cell_y_yp_with_serialized_shared_DFN_graph_v1",
            "base_interfaces": self.base_interfaces,
            "nominal_capacity_ah": self.nominal_capacity_ah,
        })
        finite_json(self._fingerprint)
        self._inputs = dict(sorted({CURRENT_INPUT: 0.0,
                                   AMBIENT_INPUT: self.initial_temperature_c + 273.15,
                                   AREA_INPUT: self.base_interfaces * self.initial_capacity_retention,
                                   CONTACT_INPUT: self.base_contact_ohm + self.initial_extra_resistance_ohm}.items()))
        self._counters = {"accepted_steps": 0, "net_discharge_ah": 0.0,
                          "discharge_ah": 0.0, "charge_ah": 0.0, "throughput_ah": 0.0}
        self._cached_solution = None
        self._cached_inputs = None
        self._cached_observables = None
        with template.lock:
            if checkpoint is not None:
                self._restore(checkpoint)
            else:
                solution = original._accepted_solution
                # Copy all differential/algebraic state and derivatives. The
                # zero-current equilibrium does not depend on active area.
                y = np.asarray(solution.all_ys[-1], dtype=float)[:, -1:].copy()
                yp = np.asarray(solution.all_yps[-1], dtype=float)[:, -1:].copy()
                self._accepted_solution = pybamm.Solution(
                    [np.array([0.0])], [y], self.simulation.built_model,
                    self._inputs, all_yps=[yp])
                self._assert_solution(self._accepted_solution)
                finite_json(self.state)

    @property
    def state(self):
        with self.template.lock:
            solution = self._accepted_solution
            input_values = tuple(float(self._inputs[key]) for key in self.template.input_names)
            if self._cached_solution is not solution or self._cached_inputs != input_values:
                y = np.asarray(solution.all_ys[-1],dtype=float)[:, -1]
                values = np.asarray(self.template.observer(float(solution.t[-1]),y,
                                                           np.asarray(input_values)),dtype=float).reshape(-1)
                if not np.isfinite(values).all():
                    raise StepRejectedError("Non-finite shared DFN observable")
                self._cached_solution = solution
                self._cached_inputs = input_values
                self._cached_observables = values
            values = self._cached_observables
            definition = self.identity.get("initial_stoichiometry_definition")
            soc = ((float(values[2])-definition["x_0"])/(definition["x_100"]-definition["x_0"])
                   if definition and self.template.has_stoichiometry else None)
            result = {
                "time_s":float(solution.t[-1]),"cell_current_a":self._inputs[CURRENT_INPUT],
                "ambient_c":self._inputs[AMBIENT_INPUT]-273.15,
                "voltage_v":float(values[0]),"temperature_c":float(values[1])-273.15,
                "reference_soc":self.initial_soc-self._counters["net_discharge_ah"]/self.nominal_capacity_ah,
                "reference_soc_basis":"initial_soc_minus_net_discharge_ah_over_nominal_capacity",
                "soc_electrode_reference":soc,"nominal_capacity_ah":self.nominal_capacity_ah,
                "capacity_soh":None,"capacity_soh_reason":"reference_performance_test_required",
                "electrolyte_concentration_min_mol_m3":float(values[3]),
                "electrolyte_concentration_max_mol_m3":float(values[4]),
                "counters":copy.deepcopy(self._counters),
                "_diagnostics":{name:float(values[5+j]) for j,name in enumerate(DIAGNOSTICS)},
            }
            finite_json(result)
            return result

    def _mean_temperature_c(self, solution, dt):
        """Same adaptive solver samples and trapezoidal rule as the base engine."""
        with self.template.lock:
            y = np.asarray(solution.all_ys[-1],dtype=float)
            times = np.asarray(solution.all_ts[-1],dtype=float)
            # The candidate has the new input dictionary, while accepted self
            # still points at the previous interval until commit.
            actual = solution.all_inputs[-1]
            values = np.array([float(np.asarray(actual[key]).reshape(-1)[0])
                               for key in self.template.input_names])
            temps = np.asarray(self.template.temperature(times.reshape(1,-1),y,
                                np.repeat(values[:,None],len(times),axis=1)),dtype=float).reshape(-1)
            return float(np.trapezoid(temps,times)/dt)-273.15

    def preview_step(self, *args, **kwargs):
        with self.template.lock:
            return super().preview_step(*args, **kwargs)

    def preview_state(self, candidate):
        with self.template.lock:
            return super().preview_state(candidate)

    def commit_preview(self, candidate):
        with self.template.lock:
            return super().commit_preview(candidate)

    def checkpoint(self):
        with self.template.lock:
            return super().checkpoint()
