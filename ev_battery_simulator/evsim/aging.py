"""Cell-resolved experimental-surrogate aging, independent of the BMS observer.

The five-state Kokam 75 Ah NMC/graphite model is adapted from BLAST-Lite
(Paul Gasper/NREL, BSD-3-Clause; see datasets/id3_aging/BLAST_LICENSE.txt).
It is an analogue transferred to the ID.3 cells, not an ID.3 lifetime fit.
Exact constant-rate state transitions replace the upstream Euler increments.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATE_KEYS = ("q_loss_calendar", "q_loss_cycle", "q_loss_lam", "r_gain_calendar", "r_gain_cycle")


def graphite_potential(soc):
    """Safari/Delacourt graphite surrogate, as used by BLAST-Lite."""
    x = 0.0085 + np.clip(soc, 0, 1) * (0.78 - 0.0085)
    return (0.6379 + 0.5416 * np.exp(-305.5309*x)
            + 0.044*np.tanh(-(x-0.1958)/0.1088)
            - 0.1978*np.tanh((x-1.0571)/0.0854)
            - 0.6875*np.tanh((x+0.0117)/0.0529)
            - 0.0175*np.tanh((x-0.5692)/0.0875))


def power_transition(y, exposure, coefficient, exponent):
    """Integrate dy/dx=p*k**(1/p)*y**((p-1)/p), preserving step invariance."""
    y, exposure, coefficient = np.broadcast_arrays(y, exposure, coefficient)
    return np.maximum(0., np.maximum(y, 0.)**(1/exponent)
                      + np.maximum(coefficient, 0.)**(1/exponent)*exposure)**exponent


def sigmoid_transition(y, exposure, scale, exponent):
    """Exact transition for y=tanh((x/scale)**exponent / 2)."""
    effective_x = np.maximum(2*np.arctanh(np.clip(y, 0, 1-1e-12)), 0.)**(1/exponent)
    return np.tanh(0.5*(effective_x + exposure/np.maximum(scale, 1.))**exponent)


class CellAgingModel:
    """Record accepted plant samples, flush cycle wear at phase boundaries.

    Inputs: absolute simulated seconds; physical SOC fractions; cell Celsius;
    cell current positive on discharge. Public EFC is discharge Ah / fixed new
    capacity. Internal cycle exposure follows the source's two-way throughput
    convention: (charge Ah + discharge Ah)/(2*fixed new capacity).

    Calendar states update at every sample. The phase buffer retains weighted
    temperature/SOC and full phase SOC range, so DOD never means one-second dSOC.
    This block-DOD approximation does not perform nested rainflow counting.
    """
    def __init__(self, new_capacities_ah, config=None):
        self.new_capacities_ah = np.asarray(new_capacities_ah, float).reshape(-1)
        if (not len(self.new_capacities_ah) or not np.isfinite(self.new_capacities_ah).all()
                or np.any(self.new_capacities_ah <= 0)):
            raise ValueError("Aging requires finite positive new cell capacities")
        self.ncells = len(self.new_capacities_ah)
        self.reference = json.loads((ROOT / "calibration/id3_aging.json").read_text(encoding="utf-8"))
        self.config = dict(config or {})
        if "aging" in self.config:
            self.config = dict(self.config["aging"])
        self.enabled = bool(self.config.get("enabled", True))
        self.p = self.reference["parameters"]
        self.states = {key: np.zeros(self.ncells) for key in STATE_KEYS}
        self.charge_ah = np.zeros(self.ncells)
        self.discharge_ah = np.zeros(self.ncells)
        self.elapsed_s = 0.
        self.last_sample = None
        self.buffer = None
        self.phases_flushed = 0
        self.extrapolation_flags = set()

    def _array(self, value, name):
        value = np.asarray(value, float)
        if value.ndim == 0:
            value = np.full(self.ncells, float(value))
        value = value.reshape(-1)
        if value.shape != (self.ncells,) or not np.isfinite(value).all():
            raise ValueError(f"{name} must contain {self.ncells} finite cell values")
        return value

    @property
    def efc_discharge(self):
        return self.discharge_ah / self.new_capacities_ah

    @property
    def aging_throughput_efc(self):
        return (self.charge_ah + self.discharge_ah) / (2*self.new_capacities_ah)

    @property
    def age_days(self):
        return self.elapsed_s / 86400

    @property
    def q_retention(self):
        if not self.enabled:
            return np.ones(self.ncells)
        lli = 1-self.states["q_loss_calendar"]-self.states["q_loss_cycle"]
        lam = 1.01-self.states["q_loss_lam"]
        return np.clip(np.minimum(lli, lam), 0.05, 1.)

    @property
    def resistance_multiplier(self):
        if not self.enabled:
            return np.ones(self.ncells)
        lli = 1+self.states["r_gain_calendar"]+self.states["r_gain_cycle"]
        lam = self.p["r5"] + self.p["r6"] / np.maximum(1.01-self.states["q_loss_lam"], .05)
        return np.maximum(1., np.maximum(lli, lam))

    def outputs(self):
        return {"q_retention": self.q_retention.copy(),
                "resistance_multiplier": self.resistance_multiplier.copy(),
                "efc_discharge": self.efc_discharge.copy(),
                "aging_throughput_efc": self.aging_throughput_efc.copy(),
                "age_days": self.age_days,
                "extrapolation_flags": sorted(self.extrapolation_flags)}

    def update(self, time_s, z, temperature_c, current_a, mode="unknown"):
        t = float(time_s)
        if not np.isfinite(t) or t < 0:
            raise ValueError("Aging time must be finite nonnegative simulated seconds")
        z = self._array(z, "SOC")
        temperature = self._array(temperature_c, "temperature")
        current = self._array(current_a, "current")
        if np.any((z < -1e-6) | (z > 1+1e-6)):
            raise ValueError("Aging SOC must be a fraction in [0,1]")
        point = {"time_s": t, "z": np.clip(z, 0, 1), "temperature": temperature, "current": current, "mode": str(mode)}
        if self.last_sample is None:
            self.last_sample = point
            return self.outputs()
        previous = self.last_sample
        dt = t-previous["time_s"]
        if dt < 0:
            raise ValueError("Aging clock cannot run backwards")
        if dt == 0:
            # A boundary sample may deliberately change the current/mode.
            if point["mode"] != previous["mode"]:
                self.flush()
            self.last_sample = point
            return self.outputs()
        if point["mode"] != previous["mode"]:
            self.flush()
        # Each supplied after-sample current is the accepted interval current.
        # Do not trapezoid across an instantaneous command change at a boundary.
        charge = np.maximum(-current, 0)*dt/3600
        discharge = np.maximum(current, 0)*dt/3600
        self.charge_ah += charge
        self.discharge_ah += discharge
        self.elapsed_s += dt
        midpoint_z = (previous["z"] + point["z"])/2
        midpoint_t = (previous["temperature"] + temperature)/2
        if np.any((midpoint_t < 0) | (midpoint_t > 55)):
            self.extrapolation_flags.add("temperature_outside_0_to_55C_clipped_for_aging")
        if np.any(np.abs(current)/self.new_capacities_ah > 1+1e-8):
            self.extrapolation_flags.add("current_above_1C_source_test_range")
        if np.any((midpoint_t <= 0) & (-current/self.new_capacities_ah > 1/3+1e-8)):
            self.extrapolation_flags.add("charge_above_C3_at_or_below_0C")
        tn = (np.clip(midpoint_t, 0, 55)+273.15)/308.15
        ua = graphite_potential(midpoint_z)/.123
        if self.enabled:
            q1 = self.p["q1_0"] * np.exp(self.p["q1_1"]/tn + self.p["q1_2"]*ua/tn)
            self.states["q_loss_calendar"] = power_transition(self.states["q_loss_calendar"], dt/86400, q1, self.p["q2"])
            self.states["r_gain_calendar"] = power_transition(self.states["r_gain_calendar"], dt/86400, self.p["r1"]*q1, self.p["r2"])
        if self.buffer is None:
            self.buffer = {"duration_s": 0., "z_min": previous["z"].copy(), "z_max": previous["z"].copy(),
                           "temperature_sum": np.zeros(self.ncells), "soc_sum": np.zeros(self.ncells),
                           "temperature_max": midpoint_t.copy(),
                           "cycle_temp_sum": np.zeros(self.ncells), "throughput_efc": np.zeros(self.ncells)}
        b = self.buffer
        b["duration_s"] += dt
        b["z_min"] = np.minimum(b["z_min"], point["z"])
        b["z_max"] = np.maximum(b["z_max"], point["z"])
        b["temperature_sum"] += np.clip(midpoint_t, 0, 55)*dt
        b["temperature_max"] = np.maximum(b["temperature_max"], midpoint_t)
        b["soc_sum"] += midpoint_z*dt
        b["cycle_temp_sum"] += np.exp(self.p["q3_1"]/tn)*dt
        b["throughput_efc"] += (charge+discharge)/(2*self.new_capacities_ah)
        self.last_sample = point
        return self.outputs()

    record = update

    def flush(self):
        """Close a phase; apply its throughput wear once, preserving calendar state."""
        b = self.buffer
        if b is None or b["duration_s"] <= 0:
            return self.outputs()
        if self.enabled:
            duration = b["duration_s"]
            dod = b["z_max"]-b["z_min"]
            if np.any((b["throughput_efc"] > 1e-8) & (dod < .8)):
                self.extrapolation_flags.add("DOD_below_80pct_source_test_range")
            if np.any((b["throughput_efc"] > 1e-8) & (b["temperature_max"] > 45)):
                self.extrapolation_flags.add("cycling_temperature_above_45C_source_test_range")
            mean_soc = b["soc_sum"]/duration
            mean_t = b["temperature_sum"]/duration
            q3 = self.p["q3_0"] * b["cycle_temp_sum"]/duration * np.exp(self.p["q3_2"]*np.exp(dod**2))
            q5 = self.p["q5_0"] + self.p["q5_1"]*(mean_t-55)*dod*(mean_soc/.6)
            if np.any(q5 <= 0):
                self.extrapolation_flags.add("LAM_scale_outside_model_domain_clipped")
            exposure = b["throughput_efc"]
            self.states["q_loss_cycle"] = power_transition(self.states["q_loss_cycle"], exposure, q3, self.p["q4"])
            self.states["q_loss_lam"] = sigmoid_transition(self.states["q_loss_lam"], exposure, q5, self.p["p_LAM"])
            self.states["r_gain_cycle"] = power_transition(self.states["r_gain_cycle"], exposure, self.p["r3"]*q3, self.p["r4"])
        self.phases_flushed += 1
        self.buffer = None
        return self.outputs()

    finish_phase = flush

    def update_trace(self, times_s, soc, temperature_c, current_a, mode="unknown", flush=True):
        times = np.asarray(times_s, float).reshape(-1)
        soc, temperature_c, current_a = (np.asarray(x, float) for x in (soc, temperature_c, current_a))
        if len(times) < 2 or any(x.shape != (len(times), self.ncells) for x in (soc, temperature_c, current_a)):
            raise ValueError("Trace arrays must have shape (at least 2 times, number of cells)")
        modes = [mode]*len(times) if isinstance(mode, str) else list(mode)
        if len(modes) != len(times):
            raise ValueError("Trace modes must match trace length")
        for values in zip(times, soc, temperature_c, current_a, modes):
            self.update(*values)
        return self.flush() if flush else self.outputs()

    def state_dict(self):
        """JSON-serializable complete state, including the unflushed phase buffer."""
        def serializable(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, dict):
                return {k: serializable(v) for k, v in value.items()}
            return value
        return serializable({"schema_version": 1, "model_id": self.reference["model_id"],
            "new_capacities_ah": self.new_capacities_ah, "config": self.config,
            "states": self.states, "charge_ah": self.charge_ah, "discharge_ah": self.discharge_ah,
            "elapsed_s": self.elapsed_s, "last_sample": self.last_sample, "buffer": self.buffer,
            "phases_flushed": self.phases_flushed, "extrapolation_flags": sorted(self.extrapolation_flags)})

    @classmethod
    def from_state(cls, saved, config=None):
        if saved.get("schema_version") != 1:
            raise ValueError("Unsupported aging state version")
        result = cls(saved["new_capacities_ah"], saved.get("config") if config is None else config)
        if saved.get("model_id") != result.reference["model_id"]:
            raise ValueError("Aging model provenance differs from saved state")
        result.states = {key: result._array(saved["states"][key], key) for key in STATE_KEYS}
        if any(np.any(value < 0) for value in result.states.values()):
            raise ValueError("Aging losses cannot be negative")
        result.charge_ah = result._array(saved["charge_ah"], "charge_ah")
        result.discharge_ah = result._array(saved["discharge_ah"], "discharge_ah")
        result.elapsed_s = float(saved["elapsed_s"])
        if (not np.isfinite(result.elapsed_s) or result.elapsed_s < 0
                or np.any(result.charge_ah < 0) or np.any(result.discharge_ah < 0)):
            raise ValueError("Aging time and cumulative counters cannot be negative or nonfinite")
        result.last_sample = copy.deepcopy(saved["last_sample"])
        if result.last_sample is not None:
            for key in ("z", "temperature", "current"):
                result.last_sample[key] = result._array(result.last_sample[key], key)
        result.buffer = copy.deepcopy(saved["buffer"])
        if result.buffer is not None:
            for key in set(result.buffer)-{"duration_s"}:
                result.buffer[key] = result._array(result.buffer[key], key)
        result.phases_flushed = int(saved["phases_flushed"])
        result.extrapolation_flags = set(saved.get("extrapolation_flags", []))
        return result


AgingModel = CellAgingModel
