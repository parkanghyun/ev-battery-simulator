"""Measurement-only capacity learning; never accepts the plant's hidden states.

Two independently observed, relaxed OCV points anchor the SOC change. The
signed, observed current between those points supplies the charge. Inverting
the coulomb-counted BMS SOC instead would simply recover its assumed capacity.

This is an intentionally conservative MVP BMS algorithm, not an OEM algorithm.
Its capacity refers to the physical pack Ah basis (Np * nominal cell Ah).
The existing BMS display convention is mapped separately. Neither an immediate
load-voltage sag nor a cold-day resistance increase is treated as capacity loss.
"""
from collections import deque
from copy import deepcopy
import hashlib
import json
import math

import numpy as np


DEFAULT_SETTINGS = {
    "minimum_rest_s": 1800.0,
    "stability_window_s": 600.0,
    "rest_current_c": 0.002,
    "reference_temperature_c": 25.0,
    "temperature_tolerance_c": 5.0,
    "maximum_ocv_slope_v_s": 2e-7,
    "maximum_ocv_std_v": 0.002,
    "minimum_soc_span": 0.10,
    "minimum_anchor_soc": 0.10,
    "maximum_anchor_soc": 0.90,
    "minimum_capacity_fraction": 0.50,
    "maximum_capacity_fraction": 1.10,
    "subsequent_update_gain": 0.25,
}


class BmsSohEstimator:
    """Learn capacity from public calibration and measured pack V/I/T only.

    ``observe`` assumes current is the measured, held interval current, matching
    this simulator's observation contract. Time must continue across resumes.
    Qualified rest points must be separated by a useful SOC excursion; small
    trips keep the last estimate with a quality flag instead of fabricating loss.
    ``soh_confidence`` is a diagnostic evidence score, not a calibrated probability.
    """

    def __init__(self, series, parallel, nominal_cell_ah=78.0,
                 initial_soc_bms_pct=60.0, initial_soh_pct=100.0,
                 calibration=None, settings=None):
        if type(series) is not int or type(parallel) is not int or min(series, parallel) < 1:
            raise ValueError("series and parallel must be positive integers")
        self.series, self.parallel = series, parallel
        self.reference_capacity_ah = float(nominal_cell_ah) * parallel
        if not math.isfinite(self.reference_capacity_ah) or self.reference_capacity_ah <= 0:
            raise ValueError("nominal capacity must be finite and positive")
        if calibration is None:
            from .id3 import cell_data, bms_data
            data, mapping = cell_data(), bms_data()
            calibration = {"soc_nodes": data["soc_nodes"], "ocv_v": data["ocv_v"],
                           "physical_soc_low": mapping["physical_soc_low"],
                           "physical_soc_span": mapping["physical_soc_span"]}
        self.soc_nodes = np.asarray(calibration["soc_nodes"], dtype=float)
        self.ocv_v = np.asarray(calibration["ocv_v"], dtype=float)
        if (self.soc_nodes.ndim != 1 or len(self.soc_nodes) < 3 or
                self.ocv_v.shape != self.soc_nodes.shape or
                not np.all(np.isfinite(self.soc_nodes)) or not np.all(np.isfinite(self.ocv_v)) or
                np.any(np.diff(self.soc_nodes) <= 0) or np.any(np.diff(self.ocv_v) <= 0)):
            raise ValueError("OCV and SOC calibration must be finite, strictly increasing vectors")
        self.soc_low = float(calibration["physical_soc_low"])
        self.soc_span = float(calibration["physical_soc_span"])
        if not math.isfinite(self.soc_low) or not 0 < self.soc_span <= 1:
            raise ValueError("invalid physical-to-BMS SOC mapping")
        options = dict(settings or {})
        if set(options) - set(DEFAULT_SETTINGS):
            raise ValueError("unknown BMS SOH setting")
        self.settings = dict(DEFAULT_SETTINGS, **options)
        for key, value in self.settings.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"invalid BMS SOH setting: {key}")
        s = self.settings
        if not (0 < s["stability_window_s"] <= s["minimum_rest_s"] and
                0 < s["rest_current_c"] <= 0.02 and
                0 < s["temperature_tolerance_c"] <= 10 and
                0 < s["maximum_ocv_slope_v_s"] <= 1e-3 and
                0 < s["maximum_ocv_std_v"] <= 0.01 and
                0 < s["minimum_soc_span"] <= 0.8 and
                0 <= s["minimum_anchor_soc"] < s["maximum_anchor_soc"] <= 1 and
                0 < s["minimum_capacity_fraction"] < s["maximum_capacity_fraction"] <= 1.5 and
                0 < s["subsequent_update_gain"] <= 1):
            raise ValueError("invalid BMS SOH gate bounds")
        if not 0 <= float(initial_soc_bms_pct) <= 100 or not 0 < float(initial_soh_pct) <= 110:
            raise ValueError("invalid initial SOC/SOH prior")
        self.capacity_estimate_ah = self.reference_capacity_ah * float(initial_soh_pct) / 100
        self.soc_physical = float(np.clip(self.soc_low + self.soc_span *
                                         float(initial_soc_bms_pct) / 100, 0, 1))
        self.total_signed_ah = 0.0
        self.rest_elapsed_s = 0.0
        self.rest_window = deque()
        self.rest_anchor_emitted = False
        self.anchor = None
        self.capacity_updates = 0
        self.last_update_s = None
        self.last_time_s = None
        self.last_candidate_capacity_ah = None
        self.confidence = 0.0
        self.status = "prior_unverified"
        self.updated = False
        self.rejected_windows = 0
        signature = {"series": series, "parallel": parallel,
                     "reference_capacity_ah": self.reference_capacity_ah,
                     "soc_nodes": self.soc_nodes.tolist(), "ocv_v": self.ocv_v.tolist(),
                     "soc_low": self.soc_low, "soc_span": self.soc_span, "settings": self.settings}
        self.signature = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()

    @property
    def soc_bms_pct(self):
        return float(np.clip(100 * (self.soc_physical - self.soc_low) / self.soc_span, 0, 100))

    def _break_rest(self):
        self.rest_elapsed_s = 0.0
        self.rest_window.clear()
        self.rest_anchor_emitted = False

    def _invalid(self, status):
        self.status = status
        self.anchor = None  # Missing current would invalidate the Ah between anchors.
        self._break_rest()
        return self.snapshot()

    def observe(self, time_s, dt_s, pack_voltage_v, pack_current_a, temperature_c):
        self.updated = False
        values = [time_s, dt_s, pack_voltage_v, pack_current_a, temperature_c]
        if not all(isinstance(x, (int, float, np.number)) and math.isfinite(float(x)) for x in values):
            return self._invalid("invalid_measurement")
        time_s, dt_s, pack_voltage_v, pack_current_a, temperature_c = map(float, values)
        if dt_s < 0 or time_s < 0:
            raise ValueError("BMS time and interval must be nonnegative")
        if self.last_time_s is not None:
            if time_s < self.last_time_s - 1e-7:
                raise ValueError("BMS timestamps must continue monotonically across resumes")
            if abs(time_s - self.last_time_s - dt_s) > max(1e-5, dt_s * 1e-7):
                self.last_time_s = time_s
                return self._invalid("unobserved_time_gap")
        self.last_time_s = time_s
        # A clearly bad sensor sample must not become a new SOC/capacity anchor.
        cell_voltage = pack_voltage_v / self.series
        if not 2.0 <= cell_voltage <= 4.5 or not -50 <= temperature_c <= 90:
            return self._invalid("invalid_measurement")
        passed_ah = pack_current_a * dt_s / 3600
        self.total_signed_ah += passed_ah
        self.soc_physical = float(np.clip(self.soc_physical -
                                         passed_ah / self.capacity_estimate_ah, 0, 1))
        s = self.settings
        if abs(pack_current_a) > s["rest_current_c"] * self.reference_capacity_ah:
            self._break_rest()
            self.status = "valid_hold" if self.capacity_updates else "waiting_for_rest"
            return self.snapshot()
        # A passively cooling pack approaches the ambient boundary asymptotically.
        # Permit only a millikelvin numerical tolerance, not a wider cold/hot gate.
        # The OCV table itself was measured at 20C; using 20..30C is an explicit
        # MVP transfer assumption while no temperature-dependent OCV is available.
        if abs(temperature_c - s["reference_temperature_c"]) > s["temperature_tolerance_c"] + 1e-3:
            self._break_rest()
            self.status = "outside_reference_temperature"
            return self.snapshot()
        self.rest_elapsed_s += dt_s
        self.rest_window.append((time_s, cell_voltage))
        while len(self.rest_window) > 2 and self.rest_window[1][0] < time_s - s["stability_window_s"]:
            self.rest_window.popleft()
        self.status = "waiting_for_relaxation"
        if self.rest_elapsed_s < s["minimum_rest_s"] or len(self.rest_window) < 3:
            return self.snapshot()
        times, voltages = np.asarray(self.rest_window, dtype=float).T
        if times[-1] - times[0] < s["stability_window_s"] - 1e-7:
            return self.snapshot()
        centered = times - times.mean()
        slope = float(np.dot(centered, voltages - voltages.mean()) / np.dot(centered, centered))
        residual = voltages - (voltages.mean() + slope * centered)
        if abs(slope) > s["maximum_ocv_slope_v_s"] or float(np.std(residual)) > s["maximum_ocv_std_v"]:
            return self.snapshot()
        # Use the fitted voltage at the current instant, reducing sensor noise
        # without anchoring to the earlier mean time during a slow voltage drift.
        rested_voltage = float(voltages.mean() + slope * (times[-1] - times.mean()))
        if not self.ocv_v[0] < rested_voltage < self.ocv_v[-1]:
            self.status = "ocv_outside_calibration"
            return self.snapshot()
        z_ocv = float(np.interp(rested_voltage, self.ocv_v, self.soc_nodes))
        if not s["minimum_anchor_soc"] <= z_ocv <= s["maximum_anchor_soc"]:
            self.status = "soc_outside_anchor_range"
            return self.snapshot()
        self.soc_physical = z_ocv
        if self.rest_anchor_emitted:
            self.status = "valid_hold" if self.capacity_updates else "waiting_for_soc_span"
            return self.snapshot()
        self.rest_anchor_emitted = True
        new_anchor = {"soc": z_ocv, "signed_ah": self.total_signed_ah, "time_s": time_s}
        if self.anchor is None:
            self.anchor = new_anchor
            self.status = "waiting_for_soc_span"
            return self.snapshot()
        dz = self.anchor["soc"] - z_ocv
        if abs(dz) < s["minimum_soc_span"]:
            self.status = "waiting_for_soc_span"
            return self.snapshot()
        d_ah = self.total_signed_ah - self.anchor["signed_ah"]
        candidate = d_ah / dz
        self.last_candidate_capacity_ah = float(candidate)
        lower = self.reference_capacity_ah * s["minimum_capacity_fraction"]
        upper = self.reference_capacity_ah * s["maximum_capacity_fraction"]
        self.anchor = new_anchor
        if not lower <= candidate <= upper:
            self.rejected_windows += 1
            self.status = "rejected_capacity_window"
            return self.snapshot()
        gain = 1.0 if self.capacity_updates == 0 else s["subsequent_update_gain"]
        self.capacity_estimate_ah += gain * (candidate - self.capacity_estimate_ah)
        self.capacity_updates += 1
        self.last_update_s = time_s
        self.updated = True
        # Evidence indicator only. No probabilistic accuracy claim is implied.
        self.confidence = float(min(0.95, 0.35 + 0.12 * min(self.capacity_updates, 4) +
                                    0.2 * min(abs(dz) / 0.5, 1)))
        self.status = "updated_from_rest_ocv_and_charge"
        return self.snapshot()

    def snapshot(self):
        return {"soh_bms_pct": float(np.clip(100 * self.capacity_estimate_ah /
                                              self.reference_capacity_ah, 0, 100)),
                "soc_bms_pct": self.soc_bms_pct,
                "capacity_estimate_ah": float(self.capacity_estimate_ah),
                "usable_capacity_estimate_ah": float(self.soc_span * self.capacity_estimate_ah),
                "soh_estimation_status": self.status,
                "soh_estimate_valid": bool(self.capacity_updates),
                "soh_estimate_updated": self.updated,
                "soh_capacity_updates": self.capacity_updates,
                "soh_last_update_s": self.last_update_s,
                "soh_confidence": self.confidence}

    def state_dict(self):
        return {"schema_version": 1, "signature": self.signature,
                "capacity_estimate_ah": self.capacity_estimate_ah,
                "soc_physical": self.soc_physical, "total_signed_ah": self.total_signed_ah,
                "rest_elapsed_s": self.rest_elapsed_s, "rest_window": list(self.rest_window),
                "rest_anchor_emitted": self.rest_anchor_emitted, "anchor": deepcopy(self.anchor),
                "capacity_updates": self.capacity_updates, "last_update_s": self.last_update_s,
                "last_time_s": self.last_time_s,
                "last_candidate_capacity_ah": self.last_candidate_capacity_ah,
                "confidence": self.confidence, "status": self.status,
                "updated": self.updated, "rejected_windows": self.rejected_windows}

    def load_state(self, state):
        if state.get("schema_version") != 1 or state.get("signature") != self.signature:
            raise ValueError("BMS SOH checkpoint/calibration mismatch")
        # Reject NaN/Infinity before any mutation; serialized files remain portable.
        json.dumps(state, allow_nan=False)
        fields = ["capacity_estimate_ah", "soc_physical", "total_signed_ah", "rest_elapsed_s",
                  "rest_anchor_emitted", "anchor", "capacity_updates", "last_update_s",
                  "last_time_s", "last_candidate_capacity_ah", "confidence", "status",
                  "updated", "rejected_windows"]
        if any(key not in state for key in fields) or "rest_window" not in state:
            raise ValueError("incomplete BMS SOH checkpoint")
        if not (self.reference_capacity_ah * 0.3 <= state["capacity_estimate_ah"] <=
                self.reference_capacity_ah * 1.5 and 0 <= state["soc_physical"] <= 1 and
                type(state["capacity_updates"]) is int and state["capacity_updates"] >= 0):
            raise ValueError("invalid BMS SOH checkpoint state")
        for field in fields:
            setattr(self, field, deepcopy(state[field]))
        self.rest_window = deque(tuple(sample) for sample in state["rest_window"])
        return self
