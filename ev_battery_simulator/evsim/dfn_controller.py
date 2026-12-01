"""Shared held-current DFN power/voltage controller without a cell chemistry.

Every rejected trial restores the accepted plant state. The concrete plant
supplies state, snapshots, heat integration and current limits. No E78 cell
parameters or ageing calibration are loaded here.
"""
import math
import numpy as np
from .battery import SimulationLimit
from .operating import cooling_power
from echem.engine import StepRejectedError


class DFNPowerController:
    def close(self):
        """Release any process workers owned by the electrochemical pack."""
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()

    def _thermal_state(self):
        return {"jig_temperatures_c":self.jig.tolist(),
                "represented_cells":[self.cells_per_module]*self.nmodules,
                "thermal_parameters":self.thermal_parameters}

    @property
    def current_a(self):
        return self.inner.current_a

    def set_mode(self, mode):
        if mode not in ("drive","rest","charge"):
            raise ValueError("주행·주차·충전 모드를 확인하세요")
        self.mode=mode

    def record_aging(self,time_s,mode):
        self._refresh_aging()  # The DFN engine already advanced measured-history aging once.

    def flush_aging(self):
        self._refresh_aging()

    def step(self,dt,pack_current_a,ambient_c,mode=None):
        if mode is not None:self.set_mode(mode)
        before=self._snapshot();command=cooling_power(self.mode,self._thermal_state(),self.full_config)
        try:self._held_interval(float(dt),float(pack_current_a),float(ambient_c),command)
        except BaseException as error:
            self._restore(before)
            if isinstance(error,(StepRejectedError,ValueError)):raise SimulationLimit(str(error)) from error
            raise
        return self.state

    def _voltage_limited_power(self,dt,target,ambient,lower,upper,ceiling):
        """Accept one held-current interval only after testing DFN cell voltage.

        Searches always start from the same accepted state. The bound applies
        to every thermal-substep endpoint, not to an identified OEM pulse map.
        """
        before=self._snapshot()
        command=cooling_power(self.mode,self._thermal_state(),self.full_config)
        trials=0
        def trial(current):
            nonlocal trials
            self._restore(before);trials+=1
            self._held_interval(dt,current,ambient,command)
            return self.last_voltage_peak_v
        def voltage_event(error):
            text=str(error).lower()
            return "voltage" in text and any(word in text for word in ("maximum","upper","max voltage"))
        try:
            try:
                result=self.step_power(dt,target,ambient,lower,upper)
                desired=result["current_a"]
                unsafe_voltage=self.last_voltage_peak_v
                if unsafe_voltage<=ceiling+1e-8:
                    return {**result,"voltage_limited":False,"voltage_ceiling_v":ceiling,
                            "maximum_sampled_endpoint_cell_voltage_v":unsafe_voltage}
            except SimulationLimit as error:
                if not voltage_event(error):raise
                desired=max(lower,min(0.,target/self.state["pack_voltage_v"]))
                unsafe_voltage=None
            unsafe_current=desired
            safe_current=0.;safe_voltage=trial(0.)
            if safe_voltage>ceiling+1e-8:
                raise SimulationLimit("DFN voltage ceiling has no feasible noncharging interval")
            safe_state=self._snapshot()
            for _ in range(16):
                if abs(unsafe_current-safe_current)<1e-3 or ceiling-safe_voltage<2e-6:break
                fraction=((ceiling-safe_voltage)/(unsafe_voltage-safe_voltage)
                          if unsafe_voltage is not None and unsafe_voltage>safe_voltage else .5)
                fraction=min(.95,max(.1,fraction))
                chosen=safe_current+fraction*(unsafe_current-safe_current)
                try:
                    peak=trial(chosen)
                except (StepRejectedError,SimulationLimit) as error:
                    if not voltage_event(error):raise
                    unsafe_current,unsafe_voltage=chosen,None
                    continue
                if peak<=ceiling:
                    safe_current,safe_voltage,safe_state=chosen,peak,self._snapshot()
                else:
                    unsafe_current,unsafe_voltage=chosen,peak
            self._restore(safe_state)
            actual=safe_current*self.mean_voltage_v
            return {"current_a":safe_current,"actual_power_w":actual,"accepted_power_w":actual,
                    "power_limited":True,"iterations":trials,"power_error_w":actual-target,
                    "voltage_limited":True,"voltage_ceiling_v":ceiling,
                    "maximum_sampled_endpoint_cell_voltage_v":safe_voltage}
        except BaseException as error:
            self._restore(before)
            if isinstance(error,(StepRejectedError,ValueError)):raise SimulationLimit(str(error)) from error
            raise

    def _warm_power_slope(self, state, dt, ambient, initial_current):
        """Reuse a measured slope only while the previous interval is adjacent."""
        hint = getattr(self, "_power_search_hint", None)
        if hint is None or self.mode == "rest":
            return None
        mode, time_s, previous_dt, previous_ambient, current, mean_voltage, slope = hint
        if (mode != self.mode
                or not math.isclose(time_s, state["time_s"], rel_tol=0., abs_tol=1e-7)
                or current != state["pack_current_a"] or mean_voltage != self.mean_voltage_v
                or not 0.5 * previous_dt <= dt <= 2. * previous_dt
                or abs(ambient - previous_ambient) > 0.5
                or initial_current * current <= 0. or abs(initial_current) < 1.):
            return None
        if abs(initial_current - current) > 0.6 * max(abs(initial_current), abs(current)):
            return None
        return slope

    def _solve_held_power(self, before, command, dt, target, ambient, lower, upper,
                         initial_current, tolerance, slope=None, *, allow_discharge_curtailment=False):
        lo, hi = (0., upper) if target >= 0 else (lower, 0.)
        current, previous = initial_current, None
        for iteration in range(10):
            self._restore(before)
            self._held_interval(dt, current, ambient, command)
            voltage = self.mean_voltage_v
            actual = current * voltage
            error = actual - target
            limited = target < 0 and abs(current - lower) < 1e-9 and error > 0
            discharge_shortfall = target > 0 and abs(current - upper) < 1e-9 and error < 0
            limited = limited or (allow_discharge_curtailment and discharge_shortfall)
            if abs(error) <= tolerance or limited:
                result = {"current_a": current, "actual_power_w": actual,
                    "accepted_power_w": actual if limited else target, "power_limited": limited,
                    "iterations": iteration + 1, "power_error_w": error}
                if previous is not None and abs(current - previous[0]) > 1e-12:
                    measured = (voltage - previous[2]) / (current - previous[0])
                    if math.isfinite(measured) and -0.5 <= measured < 0.:
                        slope = measured
                return result, slope
            if discharge_shortfall:
                raise SimulationLimit("Discharge current limit; requested drive is infeasible")
            if error < 0:
                lo = current
            else:
                hi = current
            derivative = voltage
            if previous is not None and abs(current - previous[0]) > 1e-12:
                derivative = (actual - previous[1]) / (current - previous[0])
            proposed = current - error / derivative if derivative > 1e-8 else (lo + hi) / 2
            previous = current, actual, voltage
            current = float(np.clip(proposed, lo, hi))
        raise SimulationLimit("DFN held-current pack power iteration did not converge")

    def step_power(self,dt,requested_power_w,ambient_c,min_current_a=None,max_current_a=None,mode=None,voltage_ceiling_v=None,
                   *,allow_discharge_curtailment=False):
        if mode is not None:self.set_mode(mode)
        dt,target,ambient=float(dt),float(requested_power_w),float(ambient_c)
        lower=-float(self.config["pack_max_charge_a"]) if min_current_a is None else float(min_current_a)
        upper=float(self.config["pack_max_discharge_a"]) if max_current_a is None else float(max_current_a)
        if not all(math.isfinite(v) for v in (dt,target,ambient,lower,upper)) or dt<=0 or lower>0 or upper<0:
            raise ValueError("팩 시간·전력·전류 제한을 확인하세요")
        relative_tolerance=self.full_config["battery"].get("dfn_power_tolerance_relative",1e-6)
        if (isinstance(relative_tolerance,bool) or not isinstance(relative_tolerance,(int,float))
                or not math.isfinite(relative_tolerance) or not 1e-6<=relative_tolerance<=1e-3):
            raise ValueError("DFN relative power tolerance must be numeric and1e-6..1e-3")
        if voltage_ceiling_v is not None:
            if isinstance(voltage_ceiling_v,(bool,str,bytes)):
                raise ValueError("DFN predictive cell-voltage ceiling must be numeric")
            ceiling=float(voltage_ceiling_v)
            if not math.isfinite(ceiling) or not 3.8<=ceiling<=4.2:
                raise ValueError("DFN predictive cell-voltage ceiling must be finite and3.8..4.2V")
            if target<0:
                return self._voltage_limited_power(dt,target,ambient,lower,upper,ceiling)
        before=self._snapshot();command=cooling_power(self.mode,self._thermal_state(),self.full_config)
        lo,hi=(0.,upper) if target>=0 else (lower,0.)
        state = self.state
        terminal_voltage = state["pack_voltage_v"]
        current = float(np.clip(target / terminal_voltage, lo, hi))
        # Only the outer power-to-current search is configurable. DFN DAE
        # tolerances, weighted KCL and predictive cell-voltage guards stay fixed.
        tolerance=max(1e-4,abs(target)*relative_tolerance)
        fast_search = getattr(self, "_fast_current_search", False)
        try:
            slope = self._warm_power_slope(state, dt, ambient, current) if fast_search else None
            guess = current
            if slope is not None:
                correction = slope * (current - state["pack_current_a"])
                if abs(correction) <= 0.015 * terminal_voltage:
                    guess = float(np.clip(target / (terminal_voltage + correction), lo, hi))
            try:
                result, slope = self._solve_held_power(before, command, dt, target, ambient,
                    lower, upper, guess, tolerance, slope, allow_discharge_curtailment=allow_discharge_curtailment)
            except (StepRejectedError, SimulationLimit):
                if guess == current:
                    raise
                result, slope = self._solve_held_power(before, command, dt, target, ambient,
                    lower, upper, current, tolerance, allow_discharge_curtailment=allow_discharge_curtailment)
            if fast_search and slope is not None and not result["power_limited"]:
                self._power_search_hint = (self.mode, state["time_s"] + dt, dt, ambient,
                    result["current_a"], self.mean_voltage_v, slope)
            return result
        except BaseException as error:
            self._restore(before)
            if isinstance(error,(StepRejectedError,ValueError)):raise SimulationLimit(str(error)) from error
            raise
