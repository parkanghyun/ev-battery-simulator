"""Grouped series/parallel pack of real PyBaMM SPMe representative cells."""
import os
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import numpy as np
import pybamm
from . import id3
from .config import ROOT
import json


class SimulationLimit(RuntimeError):
    pass


def create_pack(config, progress=print, checkpoint=None):
    """Keep historical presets reproducible; the UI enables physical-cell states."""
    if config["battery"]["model"] == "DFN":
        if config["battery"].get("parameter_set") == "M50T_COMPOSITE_DFN_RESEARCH":
            from .m50t_pack import M50TDFNPack
            return M50TDFNPack(config, progress=progress, checkpoint=checkpoint)
        raise ValueError("E78 배터리 모델은 제거됐습니다. M50T 설정과 새 배터리 ID를 사용하세요")
    if config["battery"].get("cell_variation_enabled", False):
        from .cell_pack import CellResolvedPack
        return CellResolvedPack(config, progress, checkpoint=checkpoint)
    if checkpoint:
        raise ValueError("Saved lifetime state requires the cell-resolved pack")
    return BatteryPack(config, progress)


class BatteryPack:
    """One independently solved representative cell per module.

    Each module represents Ns/modules identical series groups, each with Np
    identical parallel cells. No parallel imbalance or intra-module gradients.
    """
    def __init__(self, config, progress=print):
        self.config = b = config["battery"]
        self.series_per_module = b["series_groups"] // b["modules"]
        self.parallel = b["parallel_cells"]
        self.modules = []
        rng = np.random.default_rng(config["seed"])
        pybamm.set_logging_level("ERROR")
        for i in range(b["modules"]):
            progress(f"Building PyBaMM module {i+1}/{b['modules']}")
            options = {"thermal": "lumped"}
            if b["enable_sei"]:
                options["SEI"] = "solvent-diffusion limited"
            is_ecm = b["model"] == "Thevenin"
            model = (id3.make_model() if is_ecm else
                     pybamm.lithium_ion.SPMe(options=options))
            parameters = None if is_ecm else pybamm.ParameterValues(b["parameter_set"])
            soc = b["initial_soc_pct"] + rng.uniform(-b["initial_soc_spread_pct"],
                                                     b["initial_soc_spread_pct"])
            if is_ecm:
                mapping=id3.bms_data()
                soc=float(np.clip(100*mapping["physical_soc_low"]+mapping["physical_soc_span"]*soc,.1,99.9))
            initial_t = b["initial_temperature_c"] + rng.uniform(
                -b["initial_temperature_spread_c"], b["initial_temperature_spread_c"])
            h = b["heat_transfer_w_m2k"] * rng.uniform(0.9, 1.1)
            if is_ecm:
                thermal_path=ROOT/"calibration/id3_thermal.json"
                thermal=json.loads(thermal_path.read_text()) if thermal_path.exists() else None
                parameters=id3.parameters(soc/100,initial_t,h,thermal)
            else:
                parameters.update({
                "Current function [A]": "[input]",
                "Ambient temperature [K]": "[input]",
                "Initial temperature [K]": initial_t+273.15,
                "Total heat transfer coefficient [W.m-2.K-1]": h,
                })
            sim = pybamm.Simulation(
                model, parameter_values=parameters,
                var_pts=None if is_ecm else {"x_n":10,"x_s":8,"x_p":10,"r_n":12,"r_p":12},
                solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-7,
                                         options={"num_threads": 1}),
            )
            # Numerical initialisation only; all exported session counters start at zero.
            solve_options={} if is_ecm else {"initial_soc":soc/100}
            solution = sim.solve([0, 1e-6],inputs=self.inputs(0, initial_t),**solve_options)
            record = {"sim": sim, "initial_soc_pct": soc,
                      "nominal_capacity_ah": float(parameters["Nominal cell capacity [A.h]"]),
                      "initial_temperature_c": initial_t, "heat_transfer_w_m2k": h,
                      "initial_q": 0.0 if is_ecm else self.scalar(solution, "Discharge capacity [A.h]"),
                      "initial_sei": self.sei_loss(solution)}
            if is_ecm:
                record.pop("heat_transfer_w_m2k")
                record["thermal_parameters_source"]="calibration/id3_thermal.json"
            self.modules.append(record)
        self.nominal_cell_ah = self.modules[0]["nominal_capacity_ah"]
        self.nominal_pack_ah = self.nominal_cell_ah*self.parallel
        self.current_a = 0.0
        self.state = self.read_state()
        self.mean_voltage_v = self.state["pack_voltage_v"]

    @staticmethod
    def inputs(cell_current_a, ambient_c):
        return {"Current function [A]": cell_current_a,
                "Ambient temperature [K]": ambient_c+273.15}

    @staticmethod
    def scalar(solution, key):
        value = float(np.asarray(solution[key].entries).reshape(-1)[-1])
        if not np.isfinite(value):
            raise RuntimeError(f"Non-finite PyBaMM output: {key}")
        return value

    def sei_loss(self, solution):
        if not self.config["enable_sei"]:
            return 0.0
        return self.scalar(solution, "Loss of capacity to negative SEI [A.h]")

    def read_state(self):
        states = []
        for i, item in enumerate(self.modules):
            sol = item["sim"].solution
            is_ecm=self.config["model"]=="Thevenin"
            q = ((item["initial_soc_pct"]/100-self.scalar(sol,"SoC"))*item["nominal_capacity_ah"]
                 if is_ecm else self.scalar(sol, "Discharge capacity [A.h]") - item["initial_q"])
            states.append({
                "module_id": i+1, "voltage_v": self.scalar(sol, "Voltage [V]"),
                "temperature_c": self.scalar(sol, "Cell temperature [K]" if is_ecm else
                    "Volume-averaged cell temperature [K]")-273.15,
                "net_discharge_ah": q,
                "soc_coulomb_reference_pct": item["initial_soc_pct"]-100*q/item["nominal_capacity_ah"],
                "sei_capacity_loss_ah": max(0.0, self.sei_loss(sol)-item["initial_sei"]),
            })
        group_voltages = [m["voltage_v"] for m in states for _ in range(self.series_per_module)]
        return {
            "modules": states, "group_voltages_v": group_voltages,
            "pack_voltage_v": sum(group_voltages)-self.current_a*self.config["bus_resistance_ohm"],
            "pack_current_a": self.current_a,
        }

    def step(self, dt, pack_current_a, ambient_c):
        self.current_a = float(pack_current_a)
        mean_module_v = []
        for item in self.modules:
            sol = item["sim"].step(
                dt, t_eval=np.array([0, dt/2, dt]), save=False,
                inputs=self.inputs(pack_current_a/self.parallel, ambient_c))
            elapsed = float(sol.t[-1]-sol.t[0])
            if abs(elapsed-dt) > 1e-4 or sol.termination != "final time":
                raise SimulationLimit(f"PyBaMM cutoff: {sol.termination}; interval not exported")
            values = np.asarray(sol["Voltage [V]"].entries).reshape(-1)
            mean_module_v.append(float(np.trapezoid(values, sol.t)/elapsed))
        self.mean_voltage_v = (sum(mean_module_v)*self.series_per_module
                               - pack_current_a*self.config["bus_resistance_ohm"])
        self.state = self.read_state()
        if self.state["pack_voltage_v"] <= 0:
            raise SimulationLimit("Pack voltage became non-positive")
        return self.state
