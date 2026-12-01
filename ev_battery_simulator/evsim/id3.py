"""Measured 78 Ah ID.3 OCV and one-RC maps used by PyBaMM Thevenin."""
from functools import lru_cache
import json
import numpy as np
from .config import ROOT


@lru_cache(maxsize=1)
def cell_data():
    return json.loads((ROOT/"calibration/id3_cell.json").read_text(encoding="utf-8"))


def bms_data():
    return json.loads((ROOT/"calibration/id3_bms.json").read_text(encoding="utf-8"))


def make_model():
    import pybamm
    n=2 if (ROOT/"calibration/id3_long_rc.json").exists() else 1
    model=pybamm.equivalent_circuit.Thevenin(options={"number of rc elements":n})
    thermal_path=ROOT/"calibration/id3_thermal.json"
    thermal=json.loads(thermal_path.read_text()) if thermal_path.exists() else {}
    if "cooling_conductance_w_k" in thermal:
        jig=next(v for v in model.rhs if v.name=="Jig temperature [degC]")
        removal=pybamm.minimum(thermal["cooling_max_w_per_cell"],thermal["cooling_conductance_w_k"]*
            pybamm.maximum(jig-thermal["cooling_setpoint_c"],0))
        model.rhs[jig]-=removal/thermal["jig_mass_j_k"]
        model.variables["Active heat rejection [W]"]=removal
    return model


def rc_value(key, temperature_c, current_a, soc):
    """Numeric version for independent identification/validation tooling."""
    d=cell_data()
    values=[]
    for temp in [0,20,40]:
        directional=[]
        for direction in ["charge","discharge"]:
            rows=sorted((r for r in d["rc_maps"] if r["temperature_c"]==temp and
                         r["direction"]==direction),key=lambda r:r["soc"])
            directional.append(np.interp(soc,[r["soc"] for r in rows],[r[key] for r in rows]))
        weight=(1+np.tanh(current_a))/2
        values.append(directional[0]*(1-weight)+directional[1]*weight)
    return np.interp(temperature_c,[0,20,40],values)


def parameters(initial_soc, initial_temperature_c, heat_transfer, thermal=None):
    import pybamm
    d=cell_data()
    p=make_model().default_parameter_values
    def lookup(key):
        def function(temperature, current, soc):
            t=pybamm.minimum(40,pybamm.maximum(0,temperature))
            z=pybamm.minimum(.9,pybamm.maximum(.1,soc))
            curves=[]
            for direction in ["charge","discharge"]:
                grid=[]
                for temp in [0,20,40]:
                    rows=sorted((r for r in d["rc_maps"] if r["temperature_c"]==temp
                        and r["direction"]==direction),key=lambda r:r["soc"])
                    grid.append([r[key] for r in rows])
                curves.append(pybamm.Interpolant((np.array([0.,20.,40.]),np.arange(1,10)/10),
                    np.asarray(grid),[t,z],interpolator="linear"))
            w=(1+pybamm.tanh(current))/2
            return curves[0]*(1-w)+curves[1]*w
        return function
    thermal=thermal or {"cell_jig_w_k":2.0,"jig_air_w_k":.5,"jig_mass_j_k":1150.545}
    p.update({
        "Initial SoC":initial_soc,"Initial temperature [K]":initial_temperature_c+273.15,
        "Cell capacity [A.h]":78.0,"Nominal cell capacity [A.h]":78.0,
        "Current function [A]":"[input]","Ambient temperature [K]":"[input]",
        "Upper voltage cut-off [V]":4.25,"Lower voltage cut-off [V]":2.45,
        "Open-circuit voltage [V]":lambda soc:pybamm.Interpolant(
            np.array(d["soc_nodes"]),np.array(d["ocv_v"]),soc,interpolator="linear"),
        "R0 [Ohm]":lookup("r0_ohm"),"R1 [Ohm]":lookup("r1_ohm"),
        "C1 [F]":lookup("c1_f"),"Element-1 initial overpotential [V]":0.0,
        "Entropic change [V/K]":lambda ocv,temp:0.0,
        "Cell thermal mass [J/K]":d["cell_thermal_mass_j_k"],
        "Cell-jig heat transfer coefficient [W/K]":thermal["cell_jig_w_k"],
        "Jig thermal mass [J/K]":thermal["jig_mass_j_k"],
        "Jig-air heat transfer coefficient [W/K]":thermal["jig_air_w_k"],
    })
    long_path=ROOT/"calibration/id3_long_rc.json"
    if long_path.exists():
        long=json.loads(long_path.read_text())
        def r2(temp,current,soc):
            w=(1+pybamm.tanh(current))/2
            return long["r2_charge_ohm"]*(1-w)+long["r2_discharge_ohm"]*w
        p.update({"R2 [Ohm]":r2,
            "C2 [F]":lambda temp,current,soc:long["tau2_s"]/r2(temp,current,soc),
            "Element-2 initial overpotential [V]":0.0},check_already_exists=False)
    return p
