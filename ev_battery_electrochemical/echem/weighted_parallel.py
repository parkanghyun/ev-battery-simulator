"""Transactional, weighted parallel coupling of independently owned cell engines.

An engine represents ``weights[i]`` identical physical cells. This is a model
reduction assumption, not an assertion that every represented cell was solved.
Every trial integrates the same interval from the still-accepted cell states;
only a converged common endpoint voltage and weighted KCL permit a commit.
"""
from __future__ import annotations

import math
import time
from numbers import Integral

import numpy as np

from .engine import StepRejectedError


def _finite(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite numeric data") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


class WeightedParallelPack:
    """One parallel group of physical or representative single-cell engines.

    Engines must implement the DFNCellEngine preview/commit/snapshot interface.
    Currents are per represented cell, positive for discharge. Capacity retention
    and extra contact resistance are caller-supplied *states*, not a fitted aging
    law. Boundary temperatures may differ by representative engine.
    """

    def __init__(self, engines, weights=None, *, voltage_tolerance_v=1e-6,
                 current_tolerance_a=1e-7, max_iterations=64,
                 max_abs_cell_current_a=15.0, slope_probe_a=0.1, use_native_batch=True):
        self.engines = list(engines)
        if type(use_native_batch) is not bool:
            raise ValueError("use_native_batch must be a bool")
        self.use_native_batch=use_native_batch
        if not self.engines:
            raise ValueError("At least one cell engine is required")
        if len({id(engine) for engine in self.engines}) != len(self.engines):
            raise ValueError("Each representative needs a distinct cell engine")
        values = [1] * len(self.engines) if weights is None else list(weights)
        if len(values) != len(self.engines) or any(
                isinstance(w, bool) or not isinstance(w, Integral) or w < 1 for w in values):
            raise ValueError("weights must be positive integers, one per engine")
        self.weights = np.asarray(values, dtype=float)
        self.physical_cell_count = int(sum(values))
        self.voltage_tolerance_v = _finite(voltage_tolerance_v, "voltage tolerance")
        self.current_tolerance_a = _finite(current_tolerance_a, "current tolerance")
        self.current_bound = _finite(max_abs_cell_current_a, "cell current bound")
        self.slope_probe_a = _finite(slope_probe_a, "slope probe")
        if min(self.voltage_tolerance_v, self.current_tolerance_a,
               self.current_bound, self.slope_probe_a) <= 0:
            raise ValueError("Tolerances, current bound and slope probe must be positive")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral) or max_iterations < 2:
            raise ValueError("max_iterations must be an integer >=2")
        self.max_iterations = int(max_iterations)
        self._last_currents = np.array([float(e.state["cell_current_a"]) for e in self.engines])
        times = [float(e.state["time_s"]) for e in self.engines]
        if not np.isfinite(self._last_currents).all():
            raise ValueError("Initial cell currents must be finite")
        if not np.isfinite(times).all() or min(times) < 0 or max(times) - min(times) > 1e-7:
            raise ValueError("All cell engine times must match")
        self.time_s = times[0]
        self.current_a = float(self.weights @ self._last_currents)
        self.discharge_ah = self.charge_ah = 0.0
        self.accepted_steps = 0
        self.last_diagnostics = {}

    def _vector(self, value, default, name):
        if value is None:
            result = np.full(len(self.engines), default, dtype=float)
        elif np.isscalar(value):
            result = np.full(len(self.engines), _finite(value, name), dtype=float)
        else:
            result = np.asarray([_finite(v, name) for v in value], dtype=float)
        if result.shape != (len(self.engines),) or not np.isfinite(result).all():
            raise ValueError(f"{name} needs one finite value per engine")
        return result

    def _project_kcl(self, currents, target):
        """Bounded common shift preserves weighted KCL without banning circulation."""
        currents = np.asarray(currents, dtype=float)
        if not np.isfinite(currents).all():
            raise StepRejectedError("Non-finite parallel current iterate")
        bound = self.current_bound
        # Most Newton iterates do not touch a branch bound. In that region the
        # weighted common-shift projection has this exact closed-form root.
        # Keep the original bounded solve when clipping would be necessary.
        shifted=currents+(target-float(self.weights@currents))/float(self.weights.sum())
        if (np.all(np.abs(shifted)<=bound) and
                abs(float(self.weights@shifted-target))<=self.current_tolerance_a*.05):
            return shifted
        low, high = -bound - float(currents.max()), bound - float(currents.min())
        for _ in range(70):
            middle = (low + high) / 2
            result = np.clip(currents + middle, -bound, bound)
            residual = float(self.weights @ result - target)
            if abs(residual) <= self.current_tolerance_a * 0.05:
                return result
            if residual > 0:
                high = middle
            else:
                low = middle
        return np.clip(currents + (low + high) / 2, -bound, bound)

    @staticmethod
    def _soc(state):
        value = state.get("soc_electrode_reference")
        return float(state["reference_soc"] if value is None else value)

    def _aggregate(self, states, *, heat=None):
        weights, count = self.weights, self.physical_cell_count
        voltages = np.asarray([s["voltage_v"] for s in states], dtype=float)
        currents = np.asarray([s["cell_current_a"] for s in states], dtype=float)
        temperatures = np.asarray([s["temperature_c"] for s in states], dtype=float)
        socs = np.asarray([self._soc(s) for s in states], dtype=float)
        if not all(np.isfinite(x).all() for x in (voltages, currents, temperatures, socs)):
            raise StepRejectedError("Non-finite parallel cell observation")
        result = dict(time_s=self.time_s, pack_voltage_v=float(weights @ voltages / count),
                      pack_current_a=float(weights @ currents),
                      temperature_c=float(weights @ temperatures / count),
                      soc_reference_pct=float(100 * (weights @ socs / count)),
                      max_temperature_c=float(temperatures.max()),
                      min_temperature_c=float(temperatures.min()),
                      min_soc_pct=float(100 * socs.min()), max_soc_pct=float(100 * socs.max()),
                      voltage_spread_v=float(np.ptp(voltages)),
                      independently_solved_cells=len(states), represented_physical_cells=count,
                      weights=self.weights.astype(int).tolist(),
                      currents_a=currents.tolist(), cell_voltages_v=voltages.tolist(),
                      cell_temperatures_c=temperatures.tolist(), cell_soc_pct=(100 * socs).tolist(),
                      cumulative_discharge_ah=self.discharge_ah,
                      cumulative_charge_ah=self.charge_ah, accepted_steps=self.accepted_steps,
                      extrema_basis="representative_engines_not_unresolved_physical_cells",
                      cells=states)
        for name in ("net_discharge_ah", "discharge_ah", "charge_ah", "throughput_ah"):
            result[f"weighted_cell_{name}"] = float(sum(
                weight * state.get("counters", {}).get(name, 0.0)
                for weight, state in zip(weights, states)))
        if all("nominal_capacity_ah" in state for state in states):
            result["nominal_pack_capacity_ah"] = float(sum(
                weight * state["nominal_capacity_ah"] for weight, state in zip(weights, states)))
        if heat is not None:
            heat = np.asarray(heat, dtype=float)
            if heat.shape != weights.shape or not np.isfinite(heat).all():
                raise StepRejectedError("Non-finite or incomplete cell boundary heat")
            result["mean_heat_to_boundary_w"] = float(weights @ heat)
        return result

    @property
    def state(self):
        return self._aggregate([engine.state for engine in self.engines])

    def runtime_snapshot(self):
        return dict(cells=[e.runtime_snapshot() for e in self.engines],
                    scalars=(self.time_s, self.current_a, self.discharge_ah, self.charge_ah,
                             self.accepted_steps), currents=self._last_currents.copy(),
                    diagnostics=dict(self.last_diagnostics))

    def restore_runtime(self, saved):
        for engine, snapshot in zip(self.engines, saved["cells"]):
            engine.restore_runtime(snapshot)
        (self.time_s, self.current_a, self.discharge_ah, self.charge_ah,
         self.accepted_steps) = saved["scalars"]
        self._last_currents = saved["currents"].copy()
        self.last_diagnostics = dict(saved["diagnostics"])

    def step_current(self, dt, current_a, ambient_c=25.0, *, capacity_retention=None,
                     extra_resistance_ohm=None, boundary_temperatures_c=None,
                     initial_currents_a=None):
        """Accept one current-held interval or preserve all accepted state.

        Returns accepted observations plus solver timing, voltage/KCL residuals,
        trial count and iteration count. No trial is a physical accepted step.
        """
        dt, target = _finite(dt, "dt"), _finite(current_a, "pack current")
        ambient = _finite(ambient_c, "ambient temperature")
        if dt <= 0 or ambient <= -273.15:
            raise ValueError("Positive dt and physical temperature are required")
        if abs(target) > self.physical_cell_count * self.current_bound:
            raise ValueError("Requested pack current exceeds branch current bounds")
        retention = self._vector(capacity_retention, 1.0, "capacity retention")
        resistance = self._vector(extra_resistance_ohm, 0.0, "extra resistance")
        boundary = self._vector(boundary_temperatures_c, ambient, "thermal boundary")
        if np.any((retention < 0.1) | (retention > 1.05)) or np.any(resistance < 0) or np.any(boundary <= -273.15):
            raise ValueError("Aging factors or thermal boundaries are outside supported bounds")
        # An execution-only initial guess never changes the endpoint equations,
        # trial integration, residual tolerances or the physical commit path.
        seed=(self._last_currents if initial_currents_a is None else
              self._vector(initial_currents_a,0.,"initial branch current"))
        if np.any(np.abs(seed)>self.current_bound):
            raise ValueError("Initial branch current exceeds the declared bounds")
        saved = self.runtime_snapshot()
        started = time.perf_counter()
        trial_count = 0
        batch_calls=batch_rows=0

        def trial(index, amperes):
            nonlocal trial_count
            trial_count += 1
            engine = self.engines[index]
            candidate = engine.preview_step(dt, float(amperes), float(boundary[index]),
                capacity_retention=float(retention[index]), extra_resistance_ohm=float(resistance[index]))
            state = engine.preview_state(candidate)
            voltage = _finite(state["voltage_v"], "trial voltage")
            return candidate, state, voltage

        def trials(indices,amperes):
            nonlocal trial_count,batch_calls,batch_rows
            indices=list(indices);amperes=list(amperes)
            engines=[self.engines[j] for j in indices]
            eligible=getattr(type(engines[0]),"batch_eligible",None) if engines else None
            if not (self.use_native_batch and eligible and eligible(engines)):
                return [trial(j,i) for j,i in zip(indices,amperes)]
            trial_count+=len(indices);batch_calls+=1;batch_rows+=len(indices)
            candidates=type(engines[0]).preview_batch(engines,dt,[float(v) for v in amperes],
                [float(boundary[j]) for j in indices],[float(retention[j]) for j in indices],
                [float(resistance[j]) for j in indices])
            if len(candidates)!=len(indices):raise StepRejectedError("Native batch omitted a cell trial")
            result=[]
            for engine,candidate in zip(engines,candidates):
                state=engine.preview_state(candidate)
                result.append((candidate,state,_finite(state["voltage_v"],"trial voltage")))
            return result

        try:
            currents = self._project_kcl(seed, target)
            slopes = None
            previous_i = previous_v = None
            cached_trials = None
            last_change = math.inf
            line_search_trials = slope_refreshes = 0

            def local_slopes(at, voltages):
                """Small local probes must resolve the composite OCP near zero.

                A fixed 0.1 A secant can straddle an arbitrarily steep current
                sigmoid and badly underestimate its derivative. Scale probes
                locally, then use backtracking to verify the actual residual.
                """
                nonlocal slope_refreshes
                slope_refreshes += 1
                result = np.empty(len(at))
                eligible=getattr(type(self.engines[0]),"batch_eligible",None)
                batching=bool(self.use_native_batch and eligible and eligible(self.engines))
                probes=[];symmetric=[];magnitudes=[]
                for j, amperes in enumerate(at):
                    magnitude = min(self.slope_probe_a, max(1e-6, abs(amperes)*1e-3))
                    if abs(amperes) < .01 and abs(amperes) + magnitude <= self.current_bound:
                        # Symmetric probes reduce bias on the steep silicon OCP
                        # switch without changing that constitutive function.
                        if batching:
                            probes.append(amperes+magnitude);symmetric.append(j);magnitudes.append(magnitude)
                        else:
                            _,_,plus=trial(j,amperes+magnitude)
                            _,_,minus=trial(j,amperes-magnitude)
                            result[j]=(plus-minus)/(2*magnitude)
                        continue
                    probe = magnitude if amperes + magnitude <= self.current_bound else -magnitude
                    if abs(amperes + probe) > self.current_bound:
                        probe = -amperes if amperes else self.current_bound / 2
                    if batching:
                        probes.append(amperes+probe);magnitudes.append(probe)
                    else:
                        _,_,vp=trial(j,amperes+probe)
                        result[j]=(vp-voltages[j])/probe
                if batching:
                    plus_trials=trials(range(len(at)),probes)
                    minus_trials=trials(symmetric,[at[j]-magnitudes[j] for j in symmetric]) if symmetric else []
                    minus={j:item[2] for j,item in zip(symmetric,minus_trials)}
                    for j,(_,_,vp) in enumerate(plus_trials):
                        result[j]=((vp-minus[j])/(2*magnitudes[j]) if j in minus else
                                   (vp-voltages[j])/magnitudes[j])
                if not np.isfinite(result).all() or np.any(result >= -1e-8):
                    raise StepRejectedError("Parallel branch voltage/current slopes must be finite and negative")
                return result

            for iteration in range(1, self.max_iterations + 1):
                tried = cached_trials if cached_trials is not None else trials(range(len(currents)),currents)
                cached_trials = None
                candidates = [item[0] for item in tried]
                states = [item[1] for item in tried]
                voltages = np.array([item[2] for item in tried])
                spread = float(np.ptp(voltages))
                kcl = abs(float(self.weights @ currents - target))
                if spread <= self.voltage_tolerance_v and kcl <= self.current_tolerance_a:
                    break
                if slopes is None or iteration % 4 == 0:
                    slopes = local_slopes(currents, voltages)
                elif previous_i is not None:
                    changes = currents - previous_i
                    useful = np.abs(changes) > 1e-7
                    estimates = np.zeros_like(slopes)
                    estimates[useful] = (voltages[useful] - previous_v[useful]) / changes[useful]
                    valid = useful & np.isfinite(estimates) & (estimates < -1e-7)
                    slopes[valid] = estimates[valid]
                if not np.isfinite(slopes).all() or np.any(slopes >= -1e-8):
                    raise StepRejectedError("Parallel branch voltage/current slopes must be finite and negative")
                accepted = False
                # Reuse cheap secants while useful. If they stop predicting a
                # descent direction, refresh local derivatives at the unchanged
                # accepted iterate before declaring nonconvergence.
                for refresh_attempt in range(2):
                    if refresh_attempt:
                        slopes = local_slopes(currents, voltages)
                    common_voltage = float((target - self.weights @ currents +
                                            self.weights @ (voltages / slopes)) /
                                           np.sum(self.weights / slopes))
                    correction = (common_voltage - voltages) / slopes
                    damping = 1.0
                    for _ in range(14):
                        next_currents = self._project_kcl(currents + damping * correction, target)
                        last_change = float(np.max(np.abs(next_currents - currents)))
                        if last_change < 1e-12:
                            break
                        line_search_trials += 1
                        try:
                            next_tried = trials(range(len(next_currents)),next_currents)
                            next_spread = float(np.ptp([item[2] for item in next_tried]))
                        except StepRejectedError:
                            # A trial may hit a cell voltage event even though
                            # the common-voltage root is within current bounds.
                            damping *= .5
                            continue
                        if next_spread <= max(self.voltage_tolerance_v, spread*(1.-1e-4*damping)):
                            previous_i, previous_v = currents.copy(), voltages.copy()
                            currents, cached_trials = next_currents, next_tried
                            accepted = True
                            break
                        damping *= .5
                    if accepted:
                        break
                if not accepted:
                    raise StepRejectedError(
                        f"Parallel coupling line search stalled: iteration={iteration}, "
                        f"voltage_spread_v={spread:.9g}, kcl_residual_a={kcl:.9g}, "
                        f"last_current_change_a={last_change:.9g}, "
                        f"current_range_a=[{currents.min():.9g},{currents.max():.9g}]")
                # The final permitted Newton update may already satisfy both
                # equations; do not require a redundant seventeenth iteration.
                next_kcl = abs(float(self.weights @ currents - target))
                if next_spread <= self.voltage_tolerance_v and next_kcl <= self.current_tolerance_a:
                    candidates = [item[0] for item in cached_trials]
                    states = [item[1] for item in cached_trials]
                    spread, kcl = next_spread, next_kcl
                    break
            else:
                raise StepRejectedError(
                    f"Parallel common voltage did not converge in {self.max_iterations} iterations: "
                    f"voltage_spread_v={spread:.9g}, kcl_residual_a={kcl:.9g}, "
                    f"last_current_change_a={last_change:.9g}, "
                    f"current_range_a=[{currents.min():.9g},{currents.max():.9g}], "
                    f"slope_refreshes={slope_refreshes}, line_search_trials={line_search_trials}")
            # A commit can itself fail. The enclosing rollback also covers that
            # case and restores already-committed peers and pack counters.
            for engine, candidate in zip(self.engines, candidates):
                engine.commit_preview(candidate)
            self.time_s += dt
            self.current_a = target
            self._last_currents = currents.copy()
            ah = target * dt / 3600
            self.discharge_ah += max(ah, 0.0)
            self.charge_ah += max(-ah, 0.0)
            self.accepted_steps += 1
            diagnostics = dict(iterations=iteration, preview_integrations=trial_count,
                               native_batch_calls=batch_calls,native_batch_rows=batch_rows,
                               kcl_residual_a=kcl, common_voltage_residual_v=spread,
                               slope_refreshes=slope_refreshes, line_search_trials=line_search_trials,
                               solver_policy="local_fd_backtracking_refresh4_v3",
                               max_iterations=self.max_iterations,
                               solve_seconds=time.perf_counter() - started)
            self.last_diagnostics = diagnostics
            result = self._aggregate([e.state for e in self.engines],
                                     heat=[c["mean_heat_to_boundary_w"] for c in candidates])
            result.update(diagnostics)
            result["mean_heat_to_boundary_w_by_engine"] = [float(c["mean_heat_to_boundary_w"]) for c in candidates]
            if abs(result["pack_current_a"] - target) > self.current_tolerance_a:
                raise StepRejectedError("Committed parallel currents violate weighted KCL")
            if result["voltage_spread_v"] > self.voltage_tolerance_v:
                raise StepRejectedError("Committed parallel voltages violate common voltage")
            if max(abs(s["time_s"] - self.time_s) for s in result["cells"]) > 1e-7:
                raise StepRejectedError("Committed parallel cells have inconsistent times")
            return result
        except BaseException:
            self.restore_runtime(saved)
            # Diagnostic work is not an accepted battery counter. Preserve it
            # separately so a seeded retry cannot hide failed DFN evaluations.
            self._last_rejected_trial_info=dict(preview_integrations=trial_count,
                native_batch_calls=batch_calls,native_batch_rows=batch_rows,
                solve_seconds=time.perf_counter()-started)
            raise
