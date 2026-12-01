"""Virtual sensors, BMS estimates, and cumulative observed counters."""
import math
import numpy as np
from .vehicle import Counters


class ObservationLayer:
    def __init__(self, config, pack, checkpoint=None, origin_pack_id=None):
        self.c = config
        self.rng = np.random.default_rng(config["seed"] + 1)
        self.counters = Counters(config["vehicle"]["initial_odometer_km"])
        self.soc_bms = config["battery"]["initial_soc_pct"] + config["bms"]["soc_initial_bias_pct"]
        self.soc_display = self.display_target()
        from .backend import is_m50t
        m50t = is_m50t(config)
        if not m50t:
            raise ValueError("Only the M50T observer is supported; legacy SOC/SOH maps cannot be restored")
        self.pack_capacity_ah = float(pack.reference_usable_pack_ah)
        self.origin_pack_id=origin_pack_id
        self.soh_estimator=None
        self.soh_records=[]
        if checkpoint:
            if m50t and checkpoint.get("soh_estimator") is not None:
                raise ValueError("An E78 SOH estimator cannot be restored into an M50T observer")
            self.soc_bms=float(checkpoint["soc_bms"])
            self.soc_display=float(checkpoint["soc_display"])
            for key,value in checkpoint["counters"].items():
                if key not in ("charge_ah","discharge_ah","charge_kwh","discharge_kwh","odometer_km"):
                    raise ValueError("Unknown saved counter")
                setattr(self.counters,key,float(value))
            self.rng.bit_generator.state=checkpoint["rng"]
            if self.soh_estimator:
                self.soh_estimator.load_state(checkpoint["soh_estimator"])

    def checkpoint(self):
        return {"soc_bms":self.soc_bms,"soc_display":self.soc_display,
                "counters":dict(vars(self.counters)),"rng":self.rng.bit_generator.state,
                "soh_estimator":self.soh_estimator.state_dict() if self.soh_estimator else None}

    def display_target(self):
        bms = self.c["bms"]
        return float(np.clip(100*(self.soc_bms-bms["display_reserve_low_pct"]) /
                             (bms["display_reserve_high_pct"]-bms["display_reserve_low_pct"]), 0, 100))

    def noise(self, key):
        return self.rng.normal(0, self.c["sensors"][key]) if self.c["sensors"]["enabled"] else 0.0

    def observe(self, pack, time_s, phase, dt=0, distance_km=0, speed_kph=0,
                requested_power_w=0, friction_brake_power_w=0, power_limited=False,
                *, include_series_voltages=True):
        state = pack.state
        if (len(state["group_voltages_v"])!=self.c["battery"]["series_groups"] or
                len(state["modules"])!=self.c["battery"]["modules"]):
            raise ValueError("M50T observations require all physical series-group voltages and module sensors; representative zones are not physical sensor IDs")
        voltage = state["pack_voltage_v"] + self.noise("pack_voltage_std_v")
        current = state["pack_current_a"] + self.noise("current_std_a")
        group_v = [v+self.noise("cell_voltage_std_v") for v in state["group_voltages_v"]]
        module_t = [m["temperature_c"]+self.noise("module_temperature_std_c") for m in state["modules"]]
        battery_t=([s["temperature_c"] for s in state["cells"]] if "cells" in state else module_t)
        if dt:
            # Session counters are simulated BMS counters, using measured current.
            self.counters.advance(current, pack.mean_voltage_v, dt, distance_km)
            if self.soh_estimator is None:
                self.soc_bms = float(np.clip(self.soc_bms-100*current*dt/3600/self.pack_capacity_ah, 0, 100))
        soh_value=float(np.clip(self.c["battery"]["initial_soh_estimate_pct"]+
                               self.c["bms"]["soh_initial_bias_pct"],0,100))
        if self.soh_estimator is not None:
            diagnostic=self.soh_estimator.observe(time_s,dt,voltage,current,float(np.mean(module_t)))
            self.soc_bms=diagnostic["soc_bms_pct"]
            self.pack_capacity_ah=diagnostic["usable_capacity_estimate_ah"]
            soh_value=diagnostic["soh_bms_pct"]
            cycle_labels=({"interval_s":dt,"cycle_id":self.c.get("cycle_context",{}).get("cycle_id",0),
                "cycle_stage":phase.get("cycle_stage",self.c.get("cycle_context",{}).get("cycle_stage","conditioning"))}
                if "cycling" in self.c else {})
            self.soh_records.append(dict(timestamp_s=time_s,**cycle_labels,**diagnostic))
        if dt:
            tau = self.c["bms"]["display_filter_tau_s"]
            gain = 1 if tau == 0 else 1-math.exp(-dt/tau)
            self.soc_display += gain*(self.display_target()-self.soc_display)
        connected = phase["mode"] == "charge"
        row = {
            "timestamp_s": time_s, "scenario_id": self.c["scenario_id"],
            "origin_pack_id": self.origin_pack_id or f"m50t_virtual_pack_seed_{self.c['seed']}",
            "phase": phase["name"], "mode": phase["mode"],
            "pack_voltage_v": voltage, "pack_current_a": current,
            "pack_power_kw": voltage*current/1000,
            "soc_bms_pct": self.soc_bms, "soc_display_pct": self.soc_display,
            "battery_temp_max_c": max(battery_t), "battery_temp_min_c": min(battery_t),
            "cell_voltage_max_v": max(group_v), "cell_voltage_min_v": min(group_v),
            "cell_voltage_max_id": group_v.index(max(group_v))+1,
            "cell_voltage_min_id": group_v.index(min(group_v))+1,
            "soh_bms_pct": soh_value,
            "cumulative_charge_ah": self.counters.charge_ah,
            "cumulative_discharge_ah": self.counters.discharge_ah,
            "cumulative_charge_kwh": self.counters.charge_kwh,
            "cumulative_discharge_kwh": self.counters.discharge_kwh,
            "charger_connected": int(connected),
            "is_charging": int(connected and state["pack_current_a"] < -1e-6),
            "charge_type": phase.get("charger_type", "none"),
            "charge_category": ("slow_ac" if phase.get("charger_type") == "AC" else
                                "fast_dc" if phase.get("charger_type") == "DC" else "none"),
            "is_regenerating": int(phase["mode"] == "drive" and state["pack_current_a"] < -1e-6),
            "speed_kph": speed_kph, "odometer_km": self.counters.odometer_km,
            "ambient_temperature_c": phase["ambient_temperature_c"],
            "requested_pack_power_kw": requested_power_w/1000,
            "friction_brake_power_kw": friction_brake_power_w/1000,
            "power_limited": int(power_limited),
        }
        if "cycling" in self.c:
            context=self.c.get("cycle_context",{})
            row["interval_s"]=dt
            row["cycle_id"]=context.get("cycle_id",0)
            row["cycle_stage"]=phase.get("cycle_stage",context.get("cycle_stage","conditioning"))
        for i, temperature in enumerate(module_t, 1):
            row[f"module_{i:02d}_temperature_c"] = temperature
        if include_series_voltages:
            for i, cell_voltage in enumerate(group_v, 1):
                row[f"cell_{i:03d}_voltage_v"] = cell_voltage
        return row


class M50TObservationLayer(ObservationLayer):
    """Current-counted SOC and an unvalidated initial SOH prior only.

    No ID.3 OCV/reserve/capacity map or SOH estimator is instantiated. The
    measured fresh usable-capacity reference is fixed across ageing; hidden
    plant retention is never copied into a BMS observation or raw CSV field.
    """

    def __init__(self, config, pack, checkpoint=None, origin_pack_id=None):
        from .backend import is_m50t
        if not is_m50t(config):
            raise ValueError("M50T observation layer requires the M50T research preset")
        super().__init__(config, pack, checkpoint, origin_pack_id)

    def checkpoint(self):
        return dict(super().checkpoint(), observer_kind="M50T_coulomb_prior_v1",
                    reference_usable_pack_ah=self.pack_capacity_ah)


def private_truth(pack, time_s):
    rows = []
    for module in pack.state["modules"]:
        rows.append({
            "timestamp_s": time_s, **module,
            "pack_current_true_a": pack.current_a,
            "cell_current_true_a": pack.current_a/pack.parallel,
            "pack_voltage_true_v": pack.state["pack_voltage_v"],
        })
    return rows
