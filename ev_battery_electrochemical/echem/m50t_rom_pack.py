"""Bounded experimental pack of independently owned, batched local DFN ROMs.

The parallel circuits are solved together from the same accepted prefix. Series
multiplicities affect voltage, capacity-weighted observations and heat, never
branch KCL. This does not replace the production full-DFN battery engine.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from .checkpoint import SCHEMA_VERSION, content_hash, seal_checkpoint, validate_checkpoint
from .engine import StepRejectedError, CURRENT_INPUT, AMBIENT_INPUT
from .m50t_rom import LocalDFNROM, ROMDomainError
from .m50t_rom_batch import BatchedLocalDFNROM, _array_digest


def _number(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(name + " must be finite numeric data")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return value


class ArrayBatchedLocalDFNROM(BatchedLocalDFNROM):
    """Same local-ROM integrator/guards with an explicitly selected array backend."""
    def __init__(self, cells, backend):
        cells = list(cells)
        if not cells:
            raise ValueError("At least one original local ROM is required")
        first = cells[0]
        actual = {name:hashlib.sha256(getattr(first,name).serialize().encode()).hexdigest()
            for name in ("_f", "_g", "_g_jac", "_inventory", "_stoichiometry", "_observer")}
        if (backend.capacity_rows < len(cells) or (backend.nd,backend.na) != (first._nd,first._na)
                or tuple(backend.input_names) != tuple(first._input_names)
                or backend.source_function_sha256 != actual):
            raise ValueError("Array backend does not match the actual frozen local-ROM source functions")
        self.array_backend = backend
        super().__init__(cells)
        self.identity = dict(self.identity, map_backend=backend.identity)
        self._fingerprint = content_hash(self.identity)

    def _mapped(self, name, y, u, rows=None):
        times = (self._times if rows is None else self._times[rows]) if name == "_observer" else None
        return self.array_backend.mapped(name, y, u, times=times)

    def _consistent(self, x, u, guess):
        solved, statistics = self.array_backend.consistent(x, u, guess)
        self.last_kernel_statistics = statistics
        return solved


class BatchedROMPack:
    """Short-horizon pack integrator with all-row atomic circuit acceptance."""
    @classmethod
    def from_pack(cls, source, *, backend="casadi", order=16):
        if backend not in ("casadi", "jax_cpu"):
            raise ValueError("Explicit backend must be casadi or jax_cpu")
        before = content_hash(source.checkpoint())
        tick = time.perf_counter()
        cells = [LocalDFNROM.from_cell(cell, order=order, compile_online=False)
                 for cell in source.engines]
        build_seconds = time.perf_counter() - tick
        if backend == "jax_cpu":
            from .m50t_rom_array_backend import M50TROMArrayBackend
            array = M50TROMArrayBackend.from_cell(cells[0], capacity_rows=len(cells), device="cpu")
            batch = ArrayBatchedLocalDFNROM(cells, array)
        else:
            batch = BatchedLocalDFNROM(cells)
        obj = cls(batch, source)
        obj.build_statistics = dict(independent_operator_build_seconds=build_seconds,
            whole_constructor_seconds=time.perf_counter()-tick,
            source_checkpoint_unchanged=before == content_hash(source.checkpoint()))
        if not obj.build_statistics["source_checkpoint_unchanged"]:
            raise RuntimeError("ROM construction changed the accepted full-DFN source")
        return obj

    def __init__(self, batch, source):
        # Retain numerical copies only. The source pack is not a live dependency.
        self.batch = batch
        for key in ("series", "parallel", "nmodules", "series_zones", "parallel_representatives",
                    "bus_resistance_ohm", "nominal_pack_ah", "initial_age_days", "initial_efc",
                    "series_per_module", "mapping", "mapping_sha256", "source_cell_ids",
                    "zone_series_group_ids", "zone_serial_multiplicities", "series_grouping"):
            setattr(self, key, copy.deepcopy(getattr(source, key)))
        self.count = batch.count
        self.weights = np.stack([z.weights for z in source.zones]).astype(float)
        if self.weights.shape != (self.series_zones, self.parallel_representatives):
            raise ValueError("A uniform number of representatives per circuit is required")
        if self.count != self.weights.size or np.any(self.weights <= 0):
            raise ValueError("Incomplete parallel circuit membership")
        if np.any(np.sum(self.weights, axis=1) != self.parallel):
            raise ValueError("Every series circuit must contain the physical parallel count")
        self.voltage_tolerance_v = min(z.voltage_tolerance_v for z in source.zones)
        self.current_tolerance_a = min(z.current_tolerance_a for z in source.zones)
        self.max_iterations = min(z.max_iterations for z in source.zones)
        self.current_bound = min(z.current_bound for z in source.zones)
        self.slope_probe_a = min(z.slope_probe_a for z in source.zones)
        self.base_extra_resistance_ohm = np.asarray(source.base_extra_resistance_ohm, float).copy()
        self.capacity_retention = np.asarray(source.capacity_retention, float).copy()
        self.resistance_growth_ohm = np.asarray(source.resistance_growth_ohm, float).copy()
        self.last_boundary_c = np.asarray(source.last_boundary_c, float).copy()
        self.time_s = float(source.time_s)
        self.current_a = float(source.current_a)
        self.charge_ah = float(source.charge_ah)
        self.discharge_ah = float(source.discharge_ah)
        if np.max(np.abs(batch._times-self.time_s)) > 1e-7:
            raise ValueError("Source pack and all row clocks must match")
        # q/R have to be established by the actual accepted source integration.
        if (not np.allclose(batch._anchor_retention, self.capacity_retention, rtol=0, atol=1e-12)
                or not np.allclose(batch._anchor_extra_r,
                    self.base_extra_resistance_ohm+self.resistance_growth_ohm, rtol=0, atol=1e-12)):
            raise ValueError("Prepare the full DFN at its requested q/contact-R before anchoring ROM")
        self._metadata = dict(copy.deepcopy(source._metadata), model="experimental_batched_M50T_local_DFN_ROM",
            independently_solved_cells=0, independent_ROM_states=self.count,
            accepted_state_policy="bounded_projected_DFN_ROM; not_full_DFN",
            long_horizon_or_lifetime_qualified=False,
            ROM_identity=copy.deepcopy(batch.identity),
            checkpoint_scope="same frozen per-row operators and original anchor required")
        self._fingerprint = content_hash(dict(source_signature=source.signature,
            source_mapping=self.mapping_sha256, ROM=batch._fingerprint,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        self._revision = 0
        self._epoch = 0
        self._receipts = OrderedDict()
        self.last_step_diagnostics = {}
        self._physical_weights = np.array([m["represented_physical_cells"] for m in self.mapping], float)
        self._module_rows = tuple(np.flatnonzero([m["module_id"] == module for m in self.mapping])
                                  for module in range(1, self.nmodules + 1))
        self._state_cache = None
        self.mean_voltage_v = self.state["pack_voltage_v"]

    def _vector(self, value, default, name):
        if value is None:
            return np.asarray(default, float).copy()
        return self.batch._vector(value, name)

    def _project_kcl(self, currents, target):
        at = np.asarray(currents, float).reshape(self.weights.shape)
        low = np.maximum(-self.current_bound, self.batch._domain_current_min_a).reshape(at.shape)
        high = np.minimum(self.current_bound, self.batch._domain_current_max_a).reshape(at.shape)
        if (not np.isfinite(at).all() or np.any(self.weights*low > self.weights*high)
                or np.any(np.sum(self.weights*low, axis=1) > target+self.current_tolerance_a)
                or np.any(np.sum(self.weights*high, axis=1) < target-self.current_tolerance_a)):
            raise StepRejectedError("Pack current exceeds a circuit's bounded ROM current domain")
        shifted = at + ((target-np.sum(self.weights*at, axis=1))/self.parallel)[:, None]
        if np.all((shifted >= low) & (shifted <= high)):
            return shifted
        left = np.min(low-at, axis=1)
        right = np.max(high-at, axis=1)
        for _ in range(70):
            mid = (left+right)/2
            values = np.clip(at+mid[:, None], low, high)
            residual = np.sum(self.weights*values, axis=1)-target
            if np.max(np.abs(residual)) <= self.current_tolerance_a*.05:
                return values
            left = np.where(residual < 0, mid, left)
            right = np.where(residual >= 0, mid, right)
        values = np.clip(at+((left+right)/2)[:, None], low, high)
        if np.max(np.abs(np.sum(self.weights*values, axis=1)-target)) > self.current_tolerance_a:
            raise StepRejectedError("Bounded ROM KCL projection did not converge")
        return values

    def _aggregate(self, rows, *, time_s, current_a, charge_ah, discharge_ah):
        voltages = rows["voltage_v"].reshape(self.weights.shape)
        zone_v = np.sum(self.weights*voltages, axis=1)/self.parallel
        groups = np.full(self.series, np.nan)
        for v, ids in zip(zone_v, self.zone_series_group_ids, strict=True):
            groups[np.asarray(ids, int)-1] = v
        if not np.isfinite(groups).all():
            raise StepRejectedError("Incomplete physical series-voltage mapping")
        soc = np.where(rows["electrode_SOC_available"], rows["soc_electrode_reference"], rows["reference_soc"])*100
        cells = [dict(mapping, cell_id=j+1, voltage_v=float(rows["voltage_v"][j]),
            current_a=float(rows["cell_current_a"][j]), temperature_c=float(rows["temperature_c"][j]),
            soc_pct=float(soc[j]), capacity_ah=float(self.batch.nominal_capacity_ah[j]*self.capacity_retention[j]),
            capacity_retention=float(self.capacity_retention[j]), source_cell_id=self.source_cell_ids[j])
            for j, mapping in enumerate(self.mapping)]
        physical_weights = self._physical_weights
        modules = []
        for module, indices in enumerate(self._module_rows, 1):
            w = physical_weights[indices]
            mean = lambda x: float(w@np.asarray(x)[indices]/w.sum())
            part = groups[(module-1)*self.series_per_module:module*self.series_per_module]
            modules.append(dict(module_id=module, temperature_c=mean(rows["temperature_c"]),
                temperature_min_c=float(np.min(rows["temperature_c"][indices])),
                temperature_max_c=float(np.max(rows["temperature_c"][indices])),
                voltage_v=float(np.mean(part)), module_total_voltage_v=float(np.sum(part)),
                soc_coulomb_reference_pct=mean(soc), sei_capacity_loss_ah=0.,
                net_discharge_ah=mean(rows["counters"]["net_discharge_ah"]),
                represented_physical_cells=self.series_per_module*self.parallel))
        mean_soc = float(physical_weights@soc/physical_weights.sum())
        return dict(time_s=float(time_s), pack_voltage_v=float(np.sum(groups)-current_a*self.bus_resistance_ohm),
            pack_current_a=float(current_a), group_voltages_v=groups.tolist(), cells=cells, modules=modules,
            soc_reference_pct=mean_soc, soc_coulomb_reference_pct=mean_soc,
            capacity_soh_model_pct=float(100*physical_weights@self.capacity_retention/physical_weights.sum()),
            bms_soh_pct=None, soh_estimation_status="no_M50T_SOH_estimator_added",
            cumulative_charge_ah=float(charge_ah), cumulative_discharge_ah=float(discharge_ah),
            age_days=self.initial_age_days+time_s/86400,
            efc=self.initial_efc+(charge_ah+discharge_ah)/(2*self.nominal_pack_ah),
            physical_cell_temperature_min_c=float(np.min(rows["temperature_c"])),
            physical_cell_temperature_max_c=float(np.max(rows["temperature_c"])),
            physical_cell_soc_min_pct=float(np.min(soc)), physical_cell_soc_max_pct=float(np.max(soc)),
            extrema_basis="bounded_ROM_representatives; unresolved groups and clusters remain",
            _metadata=copy.deepcopy(self._metadata))

    @property
    def state(self):
        if self._state_cache is None:
            self._state_cache = self._aggregate(self.batch.state, time_s=self.time_s,
                current_a=self.current_a, charge_ah=self.charge_ah, discharge_ah=self.discharge_ah)
        return copy.deepcopy(self._state_cache)

    def preview_step_current(self, dt, current_a, ambient_c, *, boundary_temperatures_c=None,
                             capacity_retention=None, extra_resistance_ohm=None):
        return self._preview_step_current(dt, current_a, ambient_c,
            boundary_temperatures_c=boundary_temperatures_c, capacity_retention=capacity_retention,
            extra_resistance_ohm=extra_resistance_ohm, expose=True)

    def _preview_step_current(self, dt, current_a, ambient_c, *, boundary_temperatures_c=None,
                              capacity_retention=None, extra_resistance_ohm=None, expose=False):
        started = time.perf_counter()
        dt = _number(dt, "interval")
        current = _number(current_a, "pack current")
        ambient = _number(ambient_c, "ambient")
        if dt <= 0 or ambient <= -273.15:
            raise ValueError("Positive interval and physical ambient required")
        q = self._vector(capacity_retention, self.capacity_retention, "retention")
        growth = self._vector(extra_resistance_ohm, self.resistance_growth_ohm, "resistance")
        boundary = self._vector(boundary_temperatures_c, np.full(self.count, ambient), "boundary")
        if (np.any(q != self.capacity_retention) or np.any(growth != self.resistance_growth_ohm)):
            raise ROMDomainError("Material change requires a new DFN anchor; no fixed-operator ageing shortcut")
        currents = self._project_kcl(self.batch.state["cell_current_a"], current)
        shape = self.weights.shape
        evaluations = 0
        def evaluate(at):
            nonlocal evaluations
            evaluations += 1
            trial = self.batch.preview_step(dt, np.asarray(at).reshape(-1), boundary,
                capacity_retention=q, extra_resistance_ohm=self.base_extra_resistance_ohm+growth)
            return trial, trial["state"]["voltage_v"].reshape(shape)
        def slopes(at, voltages):
            magnitude = np.minimum(self.slope_probe_a, np.maximum(1e-6, np.abs(at)*1e-3))
            upper = np.minimum(self.current_bound, self.batch._domain_current_max_a).reshape(shape)
            lower = np.maximum(-self.current_bound, self.batch._domain_current_min_a).reshape(shape)
            delta = np.where(at+magnitude <= upper, magnitude, -magnitude)
            _, plus = evaluate(at+delta)
            symmetric = (np.abs(at) < .01) & (at+magnitude <= upper) & (at-magnitude >= lower)
            values = (plus-voltages)/delta
            if symmetric.any():
                _, minus = evaluate(np.where(symmetric, at-magnitude, at))
                values[symmetric] = (plus[symmetric]-minus[symmetric])/(2*magnitude[symmetric])
            if not np.isfinite(values).all() or np.any(values >= -1e-8):
                raise StepRejectedError("ROM branch voltage/current slopes must be finite and negative")
            return values
        trial, voltages = evaluate(currents)
        derivative = None
        previous_i = previous_v = None
        line_trials = 0
        for iteration in range(1, self.max_iterations+1):
            spread = np.ptp(voltages, axis=1)
            kcl = np.abs(np.sum(self.weights*currents, axis=1)-current)
            done = (spread <= self.voltage_tolerance_v) & (kcl <= self.current_tolerance_a)
            if done.all():
                break
            if derivative is None or iteration % 4 == 0:
                derivative = slopes(currents, voltages)
            elif previous_i is not None:
                change = currents-previous_i
                useful = np.abs(change) > 1e-7
                estimate = np.divide(voltages-previous_v, change, out=np.zeros_like(change), where=useful)
                valid = useful & np.isfinite(estimate) & (estimate < -1e-7)
                derivative = np.where(valid, estimate, derivative)
            accepted = False
            for refresh in range(2):
                if refresh:
                    derivative = slopes(currents, voltages)
                common = (current-np.sum(self.weights*currents, axis=1)
                    +np.sum(self.weights*voltages/derivative, axis=1))/np.sum(self.weights/derivative, axis=1)
                correction = (common[:, None]-voltages)/derivative
                pending = ~done
                damping = np.ones(self.series_zones)
                next_i = currents.copy()
                for _ in range(14):
                    if not pending.any():
                        break
                    proposed = self._project_kcl(currents+damping[:, None]*correction, current)
                    proposed = np.where(pending[:, None], proposed, next_i)
                    line_trials += 1
                    try:
                        candidate, next_v = evaluate(proposed)
                    except StepRejectedError:
                        damping[pending] *= .5
                        continue
                    next_spread = np.ptp(next_v, axis=1)
                    improved = pending & (next_spread <= np.maximum(self.voltage_tolerance_v,
                        spread*(1.-1e-4*damping)))
                    next_i[improved] = proposed[improved]
                    pending[improved] = False
                    damping[pending] *= .5
                if not pending.any():
                    previous_i, previous_v = currents.copy(), voltages.copy()
                    currents = next_i
                    # The last trial includes the previously accepted groups
                    # and the final accepted proposals at exactly these currents.
                    trial, voltages = candidate, next_v
                    accepted = True
                    break
            if not accepted:
                raise StepRejectedError("Batched ROM circuit line search did not converge")
            if (np.max(np.ptp(voltages, axis=1)) <= self.voltage_tolerance_v
                    and np.max(np.abs(np.sum(self.weights*currents, axis=1)-current)) <= self.current_tolerance_a):
                break
        else:
            raise StepRejectedError("Batched ROM circuits exceeded the convergence iteration limit")
        # Validate the all-row receipt before using its state.
        self.batch.preview_state(trial)
        kcl = float(np.max(np.abs(np.sum(self.weights*currents, axis=1)-current)))
        common = float(np.max(np.ptp(voltages, axis=1)))
        if kcl > self.current_tolerance_a or common > self.voltage_tolerance_v:
            raise StepRejectedError("Final ROM endpoint violates original circuit tolerances")
        charge = self.charge_ah+max(-current, 0.)*dt/3600
        discharge = self.discharge_ah+max(current, 0.)*dt/3600
        state = self._aggregate(trial["state"], time_s=self.time_s+dt, current_a=current,
                                charge_ah=charge, discharge_ah=discharge)
        physical_weights = self._physical_weights
        heat = trial["mean_heat_to_boundary_w"]
        diagnostics = dict(max_kcl_residual_a=kcl, max_common_voltage_residual_v=common,
            iterations=iteration, circuit_batch_previews=evaluations, line_search_trials=line_trials,
            independent_ROM_states=self.count, independent_DFN_integrations=0,
            mean_heat_to_boundary_w_by_engine=heat.tolist(),
            mean_heat_to_boundary_w_total=float(physical_weights@heat),
            solve_seconds=time.perf_counter()-started,
            heat_quadrature="local_ROM_frozen_linear_interval_average; physical_multiplicities_once")
        result = dict(batch=trial, state=state, fields=(self.time_s+dt, current, charge, discharge),
                      boundary=boundary, diagnostics=diagnostics)
        if expose:
            result.update(owner=self, revision=self._revision, token=object())
            self._receipts[result["token"]] = (self._epoch, self._digest(result))
            if len(self._receipts) > 128:
                self._receipts.popitem(last=False)
        return result

    @staticmethod
    def _digest(candidate):
        return _array_digest(dict({key:candidate[key] for key in ("revision", "state", "fields", "boundary", "diagnostics")},
            batch_digest=BatchedLocalDFNROM._candidate_digest(candidate["batch"])))

    def preview_state(self, candidate):
        if (candidate.get("owner") is not self or candidate.get("revision") != self._revision
                or self._receipts.get(candidate.get("token")) != (self._epoch, self._digest(candidate))):
            raise ValueError("Foreign, modified or stale ROM-pack trial")
        self.batch.preview_state(candidate["batch"])
        return copy.deepcopy(candidate["state"])

    def commit_preview(self, candidate):
        if (candidate.get("owner") is not self or candidate.get("revision") != self._revision
                or self._receipts.get(candidate.get("token")) != (self._epoch, self._digest(candidate))):
            raise ValueError("Foreign, modified or stale ROM-pack trial")
        return self._commit(candidate, copy.deepcopy(candidate["state"]))

    def _commit(self, candidate, state):
        # The row-batch receipt is still verified by its own commit, once.
        self.batch.commit_preview(candidate["batch"])
        self.time_s, self.current_a, self.charge_ah, self.discharge_ah = candidate["fields"]
        self.last_boundary_c = candidate["boundary"].copy()
        self.mean_voltage_v = state["pack_voltage_v"]
        self.last_step_diagnostics = copy.deepcopy(candidate["diagnostics"])
        self._revision += 1
        self._epoch += 1
        self._receipts.clear()
        self._state_cache = state
        return copy.deepcopy(state)

    def step_current(self, *args, **kwargs):
        candidate = self._preview_step_current(*args, **kwargs)
        return self._commit(candidate, candidate["state"])

    step = step_current

    def step_power(self, dt, power_w, ambient_c, *, relative_tolerance=.001, **kwargs):
        """Transactional held-power outer solve; intermediate pack trials do not advance time."""
        power = _number(power_w, "power")
        tolerance = _number(relative_tolerance, "power tolerance")
        if not 0 < tolerance < 1:
            raise ValueError("Power relative tolerance must lie between zero and one")
        current = power/self.state["pack_voltage_v"]
        previous = None
        for _ in range(24):
            trial = self.preview_step_current(dt, current, ambient_c, **kwargs)
            actual = trial["state"]["pack_voltage_v"]*current
            residual = actual-power
            if abs(residual) <= max(1e-6, abs(power)*tolerance):
                return self.commit_preview(trial)
            if previous is not None and abs(residual-previous[1]) > 1e-12:
                next_current = current-residual*(current-previous[0])/(residual-previous[1])
            else:
                next_current = power/trial["state"]["pack_voltage_v"]
            previous = current, residual
            current = next_current
        raise StepRejectedError("ROM held-power request did not converge")

    def runtime_snapshot(self):
        return dict(batch=self.batch.runtime_snapshot(),
            fields=[self.time_s, self.current_a, self.charge_ah, self.discharge_ah, self.mean_voltage_v],
            boundary=self.last_boundary_c.copy(), diagnostics=copy.deepcopy(self.last_step_diagnostics),
            revision=self._revision)

    def _trusted_runtime_snapshot(self):
        """Retain an accepted in-process state across held-power trials."""
        batch = self.batch
        # The batch replaces these arrays and caches on commit. Retaining
        # references keeps rollback separate from validation of saved input.
        row = (batch._z, batch._u, batch._counters, batch._times, batch._revision, batch._state_cache)
        pack = (self.time_s, self.current_a, self.charge_ah, self.discharge_ah,
                self.mean_voltage_v, self.last_boundary_c, self.last_step_diagnostics,
                self._revision, self._state_cache)
        return self, batch, row, pack

    def _restore_trusted_runtime(self, saved):
        owner, batch, row, pack = saved
        if owner is not self or batch is not self.batch:
            raise ValueError("Foreign in-process ROM rollback state")
        batch._z, batch._u, batch._counters, batch._times, batch._revision, batch._state_cache = row
        batch._receipts.clear()
        batch._epoch += 1
        (self.time_s, self.current_a, self.charge_ah, self.discharge_ah,
         self.mean_voltage_v, self.last_boundary_c, self.last_step_diagnostics,
         self._revision, self._state_cache) = pack
        self._receipts.clear()
        self._epoch += 1

    def restore_runtime(self, saved):
        fields = [_number(v, "saved pack scalar") for v in saved["fields"]]
        boundary = self._vector(saved["boundary"], self.last_boundary_c, "saved boundary")
        if (len(fields) != 5 or min(fields[0], fields[2], fields[3]) < 0
                or type(saved["revision"]) is not int or saved["revision"] < 0):
            raise ValueError("Invalid saved ROM-pack fields")
        row = saved["batch"]
        counter_net = np.asarray(row["counters"], float)[:,1].reshape(self.weights.shape)
        if (np.max(np.abs(np.asarray(row["times"])-fields[0])) > 1e-7
                or np.max(np.abs(np.sum(self.weights*np.asarray(row["inputs"])[:,self.batch._indices[
                    CURRENT_INPUT]].reshape(self.weights.shape), axis=1)-fields[1])) > self.current_tolerance_a
                or np.max(np.abs(np.asarray(row["inputs"])[:,self.batch._indices[AMBIENT_INPUT]]-273.15-boundary)) > 1e-10
                or np.max(np.abs(np.sum(self.weights*counter_net, axis=1)-(fields[3]-fields[2]))) > 1e-9+2e-11*(fields[2]+fields[3])):
            raise ValueError("Saved ROM-pack row clocks/KCL differ")
        before = self.batch.runtime_snapshot()
        try:
            self.batch.restore_runtime(row)
            state = self._aggregate(self.batch.state, time_s=fields[0], current_a=fields[1],
                                    charge_ah=fields[2], discharge_ah=fields[3])
            if abs(state["pack_voltage_v"]-fields[4]) > 1e-9:
                raise ValueError("Saved ROM-pack voltage differs from its row states")
            voltages = self.batch.state["voltage_v"].reshape(self.weights.shape)
            if saved["revision"] and np.max(np.ptp(voltages, axis=1)) > self.voltage_tolerance_v:
                raise ValueError("Saved ROM-pack cells violate common voltage")
        except BaseException:
            self.batch.restore_runtime(before)
            raise
        self.time_s, self.current_a, self.charge_ah, self.discharge_ah, self.mean_voltage_v = fields
        self.last_boundary_c = boundary
        self.last_step_diagnostics = copy.deepcopy(saved["diagnostics"])
        self._revision = saved["revision"]
        self._receipts.clear()
        self._epoch += 1
        self._state_cache = state

    def checkpoint(self):
        saved = self.runtime_snapshot()
        saved["boundary"] = saved["boundary"].tolist()
        saved["batch"] = {k:(v.tolist() if isinstance(v, np.ndarray) else v) for k,v in saved["batch"].items()}
        return seal_checkpoint(dict(schema_version=SCHEMA_VERSION, engine="M50TBatchedROMPack",
            fingerprint_sha256=self._fingerprint, state=saved,
            state_basis="independent_local_ROM_states; requires_identical_frozen_operators_and_anchor"))

    def restore_checkpoint(self, saved):
        validate_checkpoint(saved)
        if saved.get("engine") != "M50TBatchedROMPack" or saved.get("fingerprint_sha256") != self._fingerprint:
            raise ValueError("ROM-pack checkpoint requires identical operators, source and mapping")
        self.restore_runtime(saved["state"])
