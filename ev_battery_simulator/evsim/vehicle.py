"""Prescribed drive trace -> longitudinal traction and battery power demand."""
import bisect
import csv
import math
from pathlib import Path
from .config import ConfigError, ROOT, numeric


class DriveProfile:
    def __init__(self, path, preserve_time=False):
        path = Path(path)
        self.path = path if path.is_absolute() else ROOT / path
        with self.path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required={"time_s","speed_kph","grade_pct"}
            if not required <= set(reader.fieldnames or []) or set(reader.fieldnames)-required-{
                    "ambient_temperature_c","auxiliary_power_w"}:
                raise ConfigError("Profile requires time_s,speed_kph,grade_pct; optional ambient_temperature_c,auxiliary_power_w")
            records=list(reader)
            self.rows=[(float(r["time_s"]),float(r["speed_kph"]),float(r["grade_pct"])) for r in records]
            self.conditions={k:[float(r[k]) for r in records] for k in
                ["ambient_temperature_c","auxiliary_power_w"] if k in reader.fieldnames}
            self.preserve_time=preserve_time
        if len(self.rows) < 2:
            raise ConfigError("Drive profile needs >=2 points")
        for i, (time_s, speed, grade) in enumerate(self.rows):
            numeric(time_s, "profile time", 0, 86400)
            numeric(speed, "profile speed", 0, 200)
            numeric(grade, "profile grade", -20, 20)
            if i and time_s <= self.rows[i-1][0]:
                raise ConfigError("Profile times must be strictly increasing")
        if self.rows[0][0] != 0 or (not preserve_time and (self.rows[0][1] != 0 or self.rows[-1][1] != 0)):
            raise ConfigError("Profile must begin at t=0 and begin/end at speed=0")
        self.times = [r[0] for r in self.rows]
        for key,values in self.conditions.items():
            for v in values:
                numeric(v,key,-20 if key=="ambient_temperature_c" else 0,
                        50 if key=="ambient_temperature_c" else 25000)

    def at(self, elapsed_s, duration_s):
        # Fit one complete, stationary-to-stationary trace into each drive phase.
        t = min(self.times[-1], max(0, elapsed_s if self.preserve_time else elapsed_s / duration_s * self.times[-1]))
        i = min(len(self.rows)-2, max(0, bisect.bisect_right(self.times, t)-1))
        a, b = self.rows[i], self.rows[i+1]
        weight = (t-a[0])/(b[0]-a[0])
        return a[1] + weight*(b[1]-a[1]), a[2] + weight*(b[2]-a[2])

    def conditions_at(self, elapsed_s, duration_s):
        t=elapsed_s if self.preserve_time else elapsed_s/duration_s*self.times[-1]
        i=min(len(self.rows)-1,max(0,bisect.bisect_right(self.times,t)-1))
        return {k:v[i] for k,v in self.conditions.items()}


def drive_demand(vehicle, speed_start_kph, speed_end_kph, grade_pct, dt):
    v0, v1 = speed_start_kph/3.6, speed_end_kph/3.6
    speed = (v0+v1)/2
    theta = math.atan(grade_pct/100)
    acceleration = (v1-v0)/dt
    rolling = (vehicle["mass_kg"]*9.80665*vehicle["rolling_resistance"]*math.cos(theta)
               if speed > 0 else 0)
    aero = 0.5*1.225*vehicle["drag_coefficient"]*vehicle["frontal_area_m2"]*speed**2
    if "road_load_f0_n" in vehicle:
        rolling=(vehicle["road_load_f0_n"]+vehicle["road_load_f1_n_per_kph"]*speed*3.6)*math.cos(theta) if speed>0 else 0
        aero=vehicle["road_load_f2_n_per_kph2"]*(speed*3.6)**2
    slope = vehicle["mass_kg"]*9.80665*math.sin(theta)
    model = vehicle.get("power_model")
    mass_factor = model["effective_mass_factor"] if model else 1.0
    # For a linearly changing speed, m*a*v_mean is exactly Delta(KE)/dt.
    # Rotational inertia changes acceleration demand, not the static road load.
    wheel_w = (vehicle["mass_kg"]*mass_factor*acceleration + rolling + aero + slope)*speed
    if wheel_w >= 0:
        electrical_w = wheel_w/vehicle["drivetrain_efficiency"]
        friction_w = 0.0
    else:
        blend = (min(1., speed*3.6/model["regen_full_efficiency_speed_kph"])
                 if model and model["regen_full_efficiency_speed_kph"]>0 else 1.)
        available_regen_w = min(-wheel_w*vehicle["regen_efficiency"]*blend,
                               vehicle["max_regen_kw"]*1000)
        electrical_w = -available_regen_w
        friction_w = max(0, -wheel_w - available_regen_w/max(vehicle["regen_efficiency"], 1e-12))
    if model:
        # Inverter/motor losses occur outside the battery. Auxiliary power has
        # already incorporated any declared residual once, at the caller.
        electrical_w += model["motor_loss_w_at_100kph"]*(speed*3.6/100.)**2
    return {
        "requested_battery_power_w": electrical_w + vehicle["auxiliary_power_w"],
        "wheel_power_w": wheel_w, "friction_brake_power_w": friction_w,
        "distance_km": (speed_start_kph+speed_end_kph)/2*dt/3600,
        "speed_kph": speed_end_kph, "grade_pct": grade_pct,
    }


class Counters:
    def __init__(self, odometer_km=0):
        self.charge_ah = self.discharge_ah = 0.0
        self.charge_kwh = self.discharge_kwh = 0.0
        self.odometer_km = odometer_km

    def advance(self, current_a, mean_voltage_v, dt, distance_km):
        if current_a >= 0:
            self.discharge_ah += current_a*dt/3600
            self.discharge_kwh += current_a*mean_voltage_v*dt/3_600_000
        else:
            self.charge_ah += -current_a*dt/3600
            self.charge_kwh += -current_a*mean_voltage_v*dt/3_600_000
        self.odometer_km += distance_km
