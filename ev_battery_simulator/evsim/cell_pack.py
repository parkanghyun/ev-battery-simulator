"""Cell-resolved PyBaMM 2RC pack with actual parallel-current redistribution.

The cell-index mesh is a bookkeeping grid, not a spatial PDE discretisation.
Its primary/secondary/tertiary axes are parallel branch, series group within
module, and module. Integrals over unit-width indices implement circuit sums.
All physical cells have their own SOC, two polarisation states and temperature;
each module has one shared surrounding thermal node.
"""
import json
from pathlib import Path

import numpy as np
import pybamm

from .config import ROOT
from . import id3


def _variation_rows(config, count, cells_per_module):
    """Replicate measured cohorts; never call generated pack cells measurements."""
    path = ROOT / "calibration/id3_cell_variation.json"
    evidence = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows = evidence.get("empirical_cells", evidence.get("cells", []))
    enabled = config["battery"].get("cell_variation_enabled", True)
    rng = np.random.default_rng(config["seed"])
    selected = []
    if enabled and rows:
        for _ in range(config["battery"]["modules"]):
            indices = []
            while len(indices) < cells_per_module:
                indices.extend(rng.permutation(len(rows)).tolist())
            selected.extend(rows[i] for i in indices[:cells_per_module])
        factors = {}
        for key in ("capacity", "r0", "r1", "r2"):
            values = np.array([r.get(key + "_factor", 1.) for r in selected], float)
            # Cohort factors should already be normalised. Recenter only roundoff
            # or non-integer cohort replication to preserve the calibrated mean.
            factors[key] = values / np.mean(values)
        source_ids = [str(r.get("source_cell_id", r.get("cell_id", "unknown"))) for r in selected]
        method = "measured_24_cell_cohort_permutation_relative_scatter"
    else:
        cvs = {"capacity": .3446 / 78.96, "r0": .0283 / 1.051,
               "r1": .018 / .341, "r2": 0.}
        factors = {}
        for key, cv in cvs.items():
            values = np.ones(count) if not enabled else np.clip(
                rng.normal(1., cv, count), 1 - 3 * cv, 1 + 3 * cv)
            factors[key] = values / np.mean(values)
        source_ids = ["statistical_sample"] * count
        method = ("published_mean_std_independent_normal_fallback" if enabled
                  else "homogeneous_reference_no_scatter")
    for values in factors.values():
        if len(values) != count or not np.all(np.isfinite(values)) or np.min(values) <= 0:
            raise ValueError("Invalid positive cell parameter factors")
    provenance = {
        "method": method, "enabled": enabled,
        "source_file": str(path.relative_to(ROOT)) if path.exists() else None,
        "capacity_mean_preserved_ah": 78.,
        "limitations": [
            "Generated cells are synthetic assignments of a measured module cohort, not this vehicle's measured 216 cells.",
            "Capacity and EIS scatter are relative multipliers; EIS absolute resistance is not substituted for HPPC DC resistance.",
            "Fast RC time constants are preserved while R1 scatter scales C1 inversely.",
            "No unmeasured initial SOC spread, OCV offsets, contact resistance or balancing current is invented.",
            "Direction-dependent RC maps use the average pack branch-current sign; rest redistribution uses the neutral blend.",
        ],
    }
    return factors, source_ids, provenance


class CellResolvedPack:
    """PyBaMM pack with Nseries*Nparallel independently evolving cell states."""
    def __init__(self, config, progress=print, checkpoint=None):
        self.full_config = config
        self.config = b = config["battery"]
        self.parallel = b["parallel_cells"]
        self.series = b["series_groups"]
        self.nmodules = b["modules"]
        self.series_per_module = self.series // self.nmodules
        self.cells_per_module = self.series_per_module * self.parallel
        self.ncells = self.series * self.parallel
        self.nominal_cell_ah = 78.
        self.nominal_pack_ah = self.nominal_cell_ah * self.parallel
        self.current_a = 0.
        self.mode = "drive"
        factors, source_ids, self.variation_provenance = _variation_rows(
            config, self.ncells, self.cells_per_module)
        self.factors = factors
        self.new_capacities_ah = self.nominal_cell_ah * factors["capacity"]
        self.capacity_retention = np.ones(self.ncells)
        self.resistance_multiplier = np.ones(self.ncells)
        self.aging = None
        if config.get("lifetime",{}).get("enabled",False):
            from .aging import CellAgingModel
            saved=(checkpoint or {}).get("aging")
            self.aging=(CellAgingModel.from_state(saved) if saved else
                        CellAgingModel(self.new_capacities_ah))
            self.capacity_retention=np.asarray(self.aging.q_retention,float)
            self.resistance_multiplier=np.asarray(self.aging.resistance_multiplier,float)
        self.capacities_ah = self.new_capacities_ah*self.capacity_retention
        self.source_cell_ids = source_ids
        thermal_path = ROOT / "calibration/id3_realistic_thermal.json"
        if not thermal_path.exists():
            thermal_path = ROOT / "calibration/id3_thermal.json"
        self.thermal_parameters = json.loads(thermal_path.read_text(encoding="utf-8"))
        self.thermal_source = str(thermal_path.relative_to(ROOT))
        self.long_parameters = json.loads(
            (ROOT / "calibration/id3_long_rc.json").read_text(encoding="utf-8"))
        mapping = id3.bms_data()
        self.initial_soc = np.full(self.ncells, np.clip(
            mapping["physical_soc_low"] + mapping["physical_soc_span"] *
            b["initial_soc_pct"] / 100, .001, .999))
        # Optional externally derived module offsets are explicit configuration,
        # not fabricated random "measured" thermal gradients.
        offsets = np.asarray(b.get("initial_module_temperature_offsets_c",
                                   np.zeros(self.nmodules)), float)
        if offsets.shape != (self.nmodules,) or not np.all(np.isfinite(offsets)):
            raise ValueError("One finite initial temperature offset per module is required")
        self.initial_temperature = b["initial_temperature_c"] + np.repeat(
            offsets, self.cells_per_module)
        self.initial_jig_temperature = b["initial_temperature_c"] + offsets
        self.initial_eta1=np.zeros(self.ncells)
        self.initial_eta2=np.zeros(self.ncells)
        if checkpoint:
            fields={"soc":self.ncells,"eta1":self.ncells,"eta2":self.ncells,
                    "temperature":self.ncells,"jig":self.nmodules}
            saved={}
            for key,size in fields.items():
                values=np.asarray(checkpoint["physical"][key],float)
                if values.shape!=(size,) or not np.all(np.isfinite(values)):
                    raise ValueError("Invalid saved physical state: "+key)
                saved[key]=values
            if np.min(saved["soc"])<=0 or np.max(saved["soc"])>=1:
                raise ValueError("Saved cell SOC is outside physical bounds")
            self.initial_soc=saved["soc"]
            self.initial_eta1=saved["eta1"]
            self.initial_eta2=saved["eta2"]
            self.initial_temperature=saved["temperature"]
            self.initial_jig_temperature=saved["jig"]
            self.current_a=float(checkpoint.get("current_a",0.))
            self.mode=checkpoint.get("mode","rest")
        self.cell_parameters = [
            {"cell_id": i + 1, "series_group": i // self.parallel + 1,
             "parallel_branch": i % self.parallel + 1,
             "module_id": i // self.cells_per_module + 1,
             "source_cell_id": source_ids[i],
             "capacity_ah": float(self.capacities_ah[i]),
             "r0_factor": float(factors["r0"][i]),
             "r1_factor": float(factors["r1"][i]),
             "r2_factor": float(factors["r2"][i]),
             "initial_soc_pct": float(self.initial_soc[i] * 100),
             "initial_temperature_c": float(self.initial_temperature[i])}
            for i in range(self.ncells)]
        self.modules = [
            {"module_id": i + 1, "initial_soc_pct": float(self.initial_soc[0] * 100),
             "initial_temperature_c": float(self.initial_jig_temperature[i]),
             "nominal_capacity_ah": 78., "thermal_parameters_source": self.thermal_source,
             "represented_physical_cells": self.cells_per_module,
             "independent_cell_states": True}
            for i in range(self.nmodules)]
        progress(f"Building cell-resolved PyBaMM pack: {self.series}S{self.parallel}P, "
                 f"{self.ncells} cells, {self.nmodules} thermal modules")
        self._build()
        self.last_cooling_command = self._zero_cooling()
        self.sim.solve([0, 1e-6], inputs=self._inputs(
            self.current_a, float(np.mean(self.initial_jig_temperature)), [0.] * self.nmodules))
        self._slices = {name: self.sim.built_model.y_slices[var][0]
                        for name, var in self._state_variables.items()}
        self.state = self.read_state()
        self.mean_voltage_v = self.state["pack_voltage_v"]

    def _build(self):
        np_, ns, nm = self.parallel, self.series_per_module, self.nmodules
        domains = {"primary": ["parallel"], "secondary": ["series"],
                   "tertiary": ["module"]}
        xp = pybamm.SpatialVariable("branch_index", domain=["parallel"], coord_sys="cartesian")
        xs = pybamm.SpatialVariable("series_index", domain=["series"], coord_sys="cartesian")
        xm = pybamm.SpatialVariable("module_index", domain=["module"], coord_sys="cartesian")
        pfull = pybamm.SpatialVariable("branch_index", domains=domains, coord_sys="cartesian")
        sgroup = pybamm.SpatialVariable("series_index", domains={
            "primary": ["series"], "secondary": ["module"]}, coord_sys="cartesian")
        index = pfull - .5 + np_ * pybamm.PrimaryBroadcast(
            sgroup - .5, "parallel") + np_ * ns * pybamm.PrimaryBroadcast(
                pybamm.PrimaryBroadcast(xm - .5, "series"), "parallel")

        def field(values):
            values = np.asarray(values, float)
            if len(values) == 1:
                return pybamm.FullBroadcast(float(values[0]), ["parallel"],
                    {"secondary": ["series"], "tertiary": ["module"]})
            return pybamm.Interpolant(np.arange(self.ncells), values, index)

        def to_cells(value):
            return pybamm.PrimaryBroadcast(
                pybamm.PrimaryBroadcast(value, "series"), "parallel")

        def branch_sum(value):
            return pybamm.Integral(value, xp)

        def module_sum(value):
            return pybamm.Integral(branch_sum(value), xs)

        z = pybamm.Variable("Cell SoC", domains=domains)
        eta1 = pybamm.Variable("Cell polarisation 1 [V]", domains=domains)
        eta2 = pybamm.Variable("Cell polarisation 2 [V]", domains=domains)
        tc = pybamm.Variable("Physical cell temperature [degC]", domains=domains)
        tj = pybamm.Variable("Module jig temperature [degC]", domain=["module"])
        pack_i = pybamm.InputParameter("Pack current [A]")
        ambient = pybamm.InputParameter("Ambient temperature [degC]")
        mean_i = pack_i / np_
        # Vector inputs let slow aging update all cells without recompiling the solver.
        age_q=pybamm.InputParameter("Cell capacity retention",domain=["parallel"]).with_domains(domains)
        age_r=pybamm.InputParameter("Cell resistance multiplier",domain=["parallel"]).with_domains(domains)
        weight = (1 + pybamm.tanh(mean_i)) / 2
        data = id3.cell_data()
        tmap = pybamm.minimum(40, pybamm.maximum(0, tc))
        zmap = pybamm.minimum(.9, pybamm.maximum(.1, z))

        def lookup(key):
            curves = []
            for direction in ("charge", "discharge"):
                grid = []
                for temperature in (0, 20, 40):
                    rows = sorted((r for r in data["rc_maps"]
                                   if r["temperature_c"] == temperature
                                   and r["direction"] == direction), key=lambda r: r["soc"])
                    grid.append([r[key] for r in rows])
                curves.append(pybamm.Interpolant(
                    (np.array([0., 20., 40.]), np.arange(1, 10) / 10),
                    np.asarray(grid), [tmap, zmap], interpolator="linear"))
            return curves[0] * (1 - weight) + curves[1] * weight

        r0 = lookup("r0_ohm") * field(self.factors["r0"])*age_r
        r1 = lookup("r1_ohm") * field(self.factors["r1"])*age_r
        c1 = lookup("c1_f") / field(self.factors["r1"])/age_r
        slow = self.long_parameters
        r2 = (slow["r2_charge_ohm"] * (1 - weight) +
              slow["r2_discharge_ohm"] * weight) * field(self.factors["r2"])*age_r
        c2 = slow["tau2_s"] / r2
        ocv = pybamm.Interpolant(np.asarray(data["soc_nodes"]),
                                np.asarray(data["ocv_v"]), z)
        source_voltage = ocv - eta1 - eta2
        group_v = (branch_sum(source_voltage / r0) - pack_i) / branch_sum(1 / r0)
        common_v = pybamm.PrimaryBroadcast(group_v, "parallel")
        cell_i = (source_voltage - common_v) / r0
        pack_v = pybamm.Integral(pybamm.Integral(group_v, xs), xm) - (
            pack_i * self.config["bus_resistance_ohm"])
        # Match PyBaMM's shipped Thevenin heat accounting, including its
        # polarisation term convention. The entropy term is not identified.
        heat = cell_i ** 2 * r0 + cell_i * (eta1 + eta2)
        th = self.thermal_parameters
        cell_jig = th["cell_jig_w_k"] * (tc - to_cells(tj))
        qcool = pybamm.Scalar(0)
        for j in range(nm):
            command = pybamm.InputParameter(f"Cooling cell-equivalent {j} [W]")
            if nm == 1:
                selector = pybamm.PrimaryBroadcast(1., "module")
            else:
                values = np.zeros(nm)
                values[j] = 1.
                selector = pybamm.Interpolant(np.arange(nm) + .5, values, xm)
            qcool += command * selector
        model = pybamm.BaseModel(name="Cell-resolved ID.3 PyBaMM 2RC parallel network")
        self._state_variables = {"soc": z, "eta1": eta1, "eta2": eta2,
                                 "temperature": tc, "jig": tj}
        model.rhs = {
            z: -cell_i / (field(self.new_capacities_ah)*age_q * 3600),
            eta1: (cell_i * r1 - eta1) / (r1 * c1),
            eta2: (cell_i * r2 - eta2) / (r2 * c2),
            tc: (heat - cell_jig) / data["cell_thermal_mass_j_k"],
            tj: (module_sum(cell_jig) / self.cells_per_module -
                 th["jig_air_w_k"] * (tj - ambient) - qcool) / th["jig_mass_j_k"],
        }
        if nm == 1:
            initial_tj = pybamm.PrimaryBroadcast(float(self.initial_jig_temperature[0]), "module")
        else:
            initial_tj = pybamm.Interpolant(np.arange(nm) + .5,
                                          self.initial_jig_temperature, xm)
        model.initial_conditions = {
            z: field(self.initial_soc), eta1: field(self.initial_eta1),
            eta2: field(self.initial_eta2), tc: field(self.initial_temperature), tj: initial_tj}
        model.variables = {
            "Cell SoC": z, "Cell polarisation 1 [V]": eta1,
            "Cell polarisation 2 [V]": eta2,
            "Physical cell temperature [degC]": tc,
            "Module jig temperature [degC]": tj,
            "Cell current [A]": cell_i, "Cell terminal voltage [V]": common_v,
            "Group voltage [V]": group_v, "Pack voltage [V]": pack_v,
            "Cell heat generation [W]": heat,
            "Cell R0 [Ohm]": r0,
            "Pack heat rejection [W]": pybamm.Integral(qcool, xm) * self.cells_per_module,
        }
        model.events = [
            pybamm.Event("Minimum group voltage", pybamm.min(group_v) - 2.45),
            pybamm.Event("Maximum group voltage", 4.25 - pybamm.max(group_v)),
            pybamm.Event("Minimum physical SOC", pybamm.min(z) - .00001),
            pybamm.Event("Maximum physical SOC", .99999 - pybamm.max(z)),
        ]
        geometry = {dom: {x: {"min": 0, "max": count}} for dom, x, count in (
            ("parallel", xp, np_), ("series", xs, ns), ("module", xm, nm))}
        self.sim = pybamm.Simulation(
            model, parameter_values=pybamm.ParameterValues({}), geometry=geometry,
            submesh_types={d: pybamm.Uniform1DSubMesh for d in geometry},
            spatial_methods={d: pybamm.FiniteVolume() for d in geometry},
            var_pts={xp: np_, xs: ns, xm: nm},
            solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-7,
                                     options={"num_threads": 1}))

    def _inputs(self, current, ambient, per_cell_cooling):
        return {"Pack current [A]": float(current), "Ambient temperature [degC]": float(ambient),
                "Cell capacity retention": self.capacity_retention,
                "Cell resistance multiplier": self.resistance_multiplier,
                **{f"Cooling cell-equivalent {j} [W]": float(v)
                   for j, v in enumerate(per_cell_cooling)}}

    def _zero_cooling(self):
        return {"pack_heat_rejection_w": 0., "cooling_electric_power_w": 0.,
                "node_heat_rejection_w": [0.] * self.nmodules,
                "enabled": False, "policy": "disabled"}

    def set_mode(self, mode):
        self.mode = mode

    def record_aging(self,time_s,mode):
        if self.aging is None:
            return
        cells=self.state["cells"]
        self.aging.update(float(time_s),
            np.asarray([s["soc_pct"]/100 for s in cells]),
            np.asarray([s["temperature_c"] for s in cells]),
            np.asarray([s["current_a"] for s in cells]),mode)

    def flush_aging(self):
        if self.aging is None:
            return
        self.aging.flush()
        self.capacity_retention=np.asarray(self.aging.q_retention,float)
        self.resistance_multiplier=np.asarray(self.aging.resistance_multiplier,float)
        if (self.capacity_retention.shape!=(self.ncells,) or
                self.resistance_multiplier.shape!=(self.ncells,) or
                not np.all(np.isfinite(self.capacity_retention)) or
                not np.all(np.isfinite(self.resistance_multiplier)) or
                np.min(self.capacity_retention)<=0 or np.min(self.resistance_multiplier)<1):
            raise ValueError("Invalid physical aging update")
        self.capacities_ah=self.new_capacities_ah*self.capacity_retention
        self.state=self.read_state()

    def checkpoint(self):
        y=np.asarray(self.sim.solution.y)[:,-1]
        return {"physical":{name:y[sl].tolist() for name,sl in self._slices.items()},
                "current_a":float(self.current_a),"mode":self.mode,
                "aging":self.aging.state_dict() if self.aging else None}

    def _latest(self, name):
        values = np.asarray(self.sim.solution[name].entries)
        return values[..., -1].reshape(-1, order="F")

    def _circuit(self, state_vector, current):
        """Numeric output evaluation of exactly the same interpolated circuit.

        PyBaMM still integrates every physical state. Direct output evaluation
        avoids rebuilding a 3-D ProcessedVariable for every exported cell/step.
        """
        y = np.asarray(state_vector).reshape(-1)
        z = y[self._slices["soc"]]
        eta1 = y[self._slices["eta1"]]
        eta2 = y[self._slices["eta2"]]
        temp = y[self._slices["temperature"]]
        t = np.clip(temp, 0., 40.)
        zmap = np.clip(z, .1, .9)
        data = id3.cell_data()
        weight = (1 + np.tanh(current / self.parallel)) / 2
        directional = []
        for direction in ("charge", "discharge"):
            curves = []
            for temperature in (0, 20, 40):
                rows = sorted((r for r in data["rc_maps"] if r["temperature_c"] == temperature
                               and r["direction"] == direction), key=lambda r: r["soc"])
                curves.append(np.interp(zmap, [r["soc"] for r in rows],
                                        [r["r0_ohm"] for r in rows]))
            low = curves[0] + (curves[1] - curves[0]) * t / 20
            high = curves[1] + (curves[2] - curves[1]) * (t - 20) / 20
            directional.append(np.where(t <= 20, low, high))
        r0 = (directional[0] * (1 - weight) + directional[1] * weight) * self.factors["r0"]*self.resistance_multiplier
        e = np.interp(z, data["soc_nodes"], data["ocv_v"]) - eta1 - eta2
        conductance = (1 / r0).reshape(self.series, self.parallel)
        group_v = (np.sum((e / r0).reshape(self.series, self.parallel), axis=1)
                   - current) / np.sum(conductance, axis=1)
        terminal_v = np.repeat(group_v, self.parallel)
        cell_i = (e - terminal_v) / r0
        pack_v = np.sum(group_v) - current * self.config["bus_resistance_ohm"]
        return z, temp, cell_i, terminal_v, group_v, y[self._slices["jig"]], float(pack_v)

    def read_state(self):
        y = np.asarray(self.sim.solution.y)[:, -1]
        z, temp, cell_i, cell_v, group_v, jig, voltage = self._circuit(y, self.current_a)
        arrays = (z, temp, cell_i, cell_v, group_v, jig)
        if not all(np.all(np.isfinite(a)) for a in arrays) or not np.isfinite(voltage):
            raise RuntimeError("Non-finite cell-resolved PyBaMM output")
        cells = [
            {"cell_id": i + 1, "series_group": i // self.parallel + 1,
             "parallel_branch": i % self.parallel + 1,
             "module_id": i // self.cells_per_module + 1,
             "voltage_v": float(cell_v[i]), "current_a": float(cell_i[i]),
             "temperature_c": float(temp[i]), "soc_pct": float(z[i] * 100),
             "capacity_ah": float(self.capacities_ah[i]),
             "r0_factor": float(self.factors["r0"][i]),
             "r1_factor": float(self.factors["r1"][i])}
            for i in range(self.ncells)]
        modules = []
        for j in range(self.nmodules):
            a, b = j * self.cells_per_module, (j + 1) * self.cells_per_module
            q = (self.initial_soc[a:b] - z[a:b]) * self.capacities_ah[a:b]
            modules.append({
                "module_id": j + 1,
                "voltage_v": float(np.mean(group_v[j * self.series_per_module:
                                                  (j + 1) * self.series_per_module])),
                "temperature_c": float(np.mean(temp[a:b])),
                "temperature_min_c": float(np.min(temp[a:b])),
                "temperature_max_c": float(np.max(temp[a:b])),
                "net_discharge_ah": float(np.mean(q)),
                "soc_coulomb_reference_pct": float(np.mean(z[a:b]) * 100),
                "sei_capacity_loss_ah": 0.,
            })
        return {"modules": modules, "cells": cells,
                "group_voltages_v": group_v.tolist(), "pack_voltage_v": voltage,
                "pack_current_a": self.current_a, "jig_temperatures_c": jig.tolist(),
                "represented_cells": [self.cells_per_module] * self.nmodules,
                "thermal_parameters": self.thermal_parameters,
                "physical_cell_temperature_min_c": float(np.min(temp)),
                "physical_cell_temperature_max_c": float(np.max(temp)),
                "physical_cell_soc_min_pct": float(np.min(z) * 100),
                "physical_cell_soc_max_pct": float(np.max(z) * 100)}

    def step(self, dt, pack_current_a, ambient_c, mode=None):
        if mode is not None:
            self.set_mode(mode)
        from .operating import cooling_power
        command = cooling_power(self.mode, self.state, self.full_config)
        sol, mean_voltage = self._solve_interval(dt, pack_current_a, ambient_c, command)
        self._commit_interval(sol, pack_current_a, mean_voltage, command)
        return self.state

    def _solve_interval(self, dt, pack_current_a, ambient_c, command, starting_solution=None):
        """Integrate one physical interval, optionally from a fixed trial origin."""
        from .battery import SimulationLimit
        total_heat = float(command.get("pack_heat_rejection_w",
                                      command.get("heat_rejection_w", 0.)))
        node_heat = command.get("heat_rejection_per_node_w",
                                command.get("node_heat_rejection_w"))
        if node_heat is None:
            node_heat = [total_heat / self.nmodules] * self.nmodules
        current = float(pack_current_a)
        per_cell = np.asarray(node_heat, float) / self.cells_per_module
        sol = self.sim.step(
            float(dt), t_eval=np.array([0., dt / 2, dt]), save=False,
            starting_solution=starting_solution,
            inputs=self._inputs(current, ambient_c, per_cell))
        elapsed = float(sol.t[-1] - sol.t[0])
        if abs(elapsed - dt) > 1e-4 or sol.termination != "final time":
            raise SimulationLimit(f"Cell-resolved PyBaMM cutoff: {sol.termination}; interval not exported")
        state_values = np.asarray(sol.y)
        values = np.array([self._circuit(state_values[:, j], current)[-1]
                           for j in range(state_values.shape[1])])
        return sol, float(np.trapezoid(values, sol.t) / elapsed)

    def _commit_interval(self, solution, current, mean_voltage, command):
        """Only accepted trials update public pack state and observation inputs."""
        from .battery import SimulationLimit
        self.current_a = float(current)
        self.mean_voltage_v = float(mean_voltage)
        self.last_cooling_command = command
        self.state = self.read_state()
        if self.state["pack_voltage_v"] <= 0:
            raise SimulationLimit("Pack voltage became non-positive")

    def step_power(self, dt, requested_power_w, ambient_c, min_current_a=None,
                   max_current_a=None, mode=None):
        """Match interval-mean terminal power by solving for the held current.

        Each electrical trial starts from the *same* PyBaMM Solution using the
        public Simulation.step(starting_solution=...) API. Cooling heat and its
        electricity command are also frozen at the same pre-step state. Only
        the accepted trial updates public state and session counters. The
        physical known-current step() used for calibration remains available.

        Positive power beyond the discharge bound stops the trace. Negative
        power beyond the charging bound is curtailed and reported explicitly.
        No observed voltage, Ah, Wh or SOC is rescaled after integration.
        """
        from .battery import SimulationLimit
        from .operating import cooling_power
        if mode is not None:
            self.set_mode(mode)
        target = float(requested_power_w)
        duration = float(dt)
        lower = -float(self.config["pack_max_charge_a"]) if min_current_a is None else float(min_current_a)
        upper = float(self.config["pack_max_discharge_a"]) if max_current_a is None else float(max_current_a)
        if (not np.isfinite(target) or not np.isfinite(duration) or duration <= 0 or
                not np.isfinite(lower) or not np.isfinite(upper) or lower > 0 or upper < 0):
            raise ValueError("Power step requires finite positive dt and current bounds containing zero")
        start = self.sim.solution
        public_before = (self.current_a, self.mean_voltage_v, self.state, self.last_cooling_command)
        start_y = np.asarray(start.y)[:, -1]
        command = cooling_power(self.mode, self.state, self.full_config)
        # Absolute tolerance covers standby/near-zero power; relative tolerance
        # is 1 ppm of the requested load, far below the former ~1% bias.
        tolerance = max(1e-4, abs(target) * 1e-6)
        lo, hi = (0., upper) if target >= 0 else (lower, 0.)
        current = float(np.clip(target / self.state["pack_voltage_v"], lo, hi))
        previous = None
        accepted = None
        trials = 0
        try:
            for _ in range(10):
                solution, mean_voltage = self._solve_interval(
                    duration, current, ambient_c, command, starting_solution=start)
                trials += 1
                actual = current * mean_voltage
                error = actual - target
                at_charge_bound = target < 0 and abs(current - lower) <= 1e-10
                at_discharge_bound = target > 0 and abs(current - upper) <= 1e-10
                if abs(error) <= tolerance:
                    accepted = (solution, mean_voltage, actual, False, target)
                    break
                if at_charge_bound and error > 0:
                    accepted = (solution, mean_voltage, actual, True, actual)
                    break
                if at_discharge_bound and error < 0:
                    raise SimulationLimit("Discharge current limit; drive trace is infeasible")
                if error < 0:
                    lo = current
                else:
                    hi = current
                # First Newton predictor uses the exact frozen cell circuit's
                # voltage slope. Later iterations use the measured mean-power
                # secant, hence include diffusion/RC/temperature advancement.
                if previous is not None and abs(current - previous[0]) > 1e-12:
                    derivative = (actual - previous[1]) / (current - previous[0])
                else:
                    h = max(.01, abs(current) * 1e-4)
                    v0 = self._circuit(start_y, current)[-1]
                    v1 = self._circuit(start_y, current + h)[-1]
                    derivative = mean_voltage + current * (v1 - v0) / h
                previous = (current, actual)
                proposed = current - error / derivative if derivative > 1e-8 else float("nan")
                # Keep known hard bounds reachable (needed for explicit clipping)
                # while using bisection only for an invalid/non-monotone predictor.
                if not np.isfinite(proposed):
                    proposed = (lo + hi) / 2
                current = float(np.clip(proposed, lo, hi))
            if accepted is None:
                raise SimulationLimit("Interval power controller failed to converge; interval not exported")
            solution, mean_voltage, actual, limited, accepted_power = accepted
            self._commit_interval(solution, current, mean_voltage, command)
        except Exception:
            # Verified installed PyBaMM Simulation.step assigns _solution.
            # Restore that reference on a rejected interval; all trial solves
            # themselves use the public fixed-origin starting_solution API.
            self.sim._solution = start
            self.current_a, self.mean_voltage_v, self.state, self.last_cooling_command = public_before
            raise
        diagnostics = dict(
            requested_power_w=target, accepted_power_w=float(accepted_power),
            accepted_target_power_w=float(accepted_power), actual_power_w=float(actual),
            current_a=float(current), power_limited=bool(limited), iterations=trials,
            power_error_w=float(actual - accepted_power),
            unserved_regen_power_w=max(0.,float(actual - target)) if limited else 0.,
            power_tolerance_w=tolerance)
        self.last_power_control = diagnostics
        return diagnostics
