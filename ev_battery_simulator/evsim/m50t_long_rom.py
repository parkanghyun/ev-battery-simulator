"""Long ROM vehicle plant for explicitly isolated durable studies."""
import copy
import hashlib
import math
from pathlib import Path

import numpy as np

from .m50t_pack import M50TDFNPack
from .operating import cooling_power, operating_policy
from echem.checkpoint import content_hash, finite_json
from echem.engine import StepRejectedError
from echem.m50t_long_rom import LongROMPack, PARK_MAX_EXPERIMENTAL_STEP_S, PARK_PACK_CURRENT_A
from echem.m50t_study_evidence import bind_cycling_curve

PARK_TRANSIENT_S = 300.
PARK_STEP_S = 60.


class M50TLongROMVehiclePack(M50TDFNPack):
    def __init__(self,config,progress=print,checkpoint=None,*,backend="jax_cpu",
                 adaptive_active=False,adaptive_parking=False,parking_step_cap_s=None):
        super().__init__(config,progress)
        source=self.inner
        self._park_precise_until = None
        self.adaptive_active = bool(adaptive_active)
        park_domain_limit = PARK_MAX_EXPERIMENTAL_STEP_S if adaptive_parking else PARK_STEP_S
        self.adaptive_step_stats = {
            mode: dict(attempted=0, accepted=0, fallback=0) for mode in ("drive", "charge", "park")
        }
        try:
            self.park_step_cap_s = park_domain_limit if parking_step_cap_s is None else float(parking_step_cap_s)
            if not PARK_STEP_S <= self.park_step_cap_s <= park_domain_limit:
                raise ValueError("Parking step cap must be within the initialized guarded domain")
            self._cycling_curve = bind_cycling_curve(self.evidence, "kirkaldy2024", self.aging_reference)
            self._operating_policy = operating_policy()
            aging_origin = self._cycling_curve.state(efc=0.)
            self.identity = dict(model="M50TLongROMVehiclePack_v1", origin=self.identity, backend=backend,
                adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                cycling_evidence_sha256=aging_origin["artifact"]["sha256"],
                cycling_receipt_sha256=aging_origin["artifact"]["extraction_report_sha256"],
                cycling_raw_sha256=aging_origin["raw_source_sha256"],
                operating_policy_sha256=content_hash(self._operating_policy))
            if checkpoint is not None:
                finite_json(checkpoint)
                if checkpoint.get("engine")!="M50TLongROMVehiclePack" or checkpoint.get("identity")!=self.identity:
                    raise ValueError("Saved plant is not this long ROM study")
            self.inner=LongROMPack.from_pack(source,backend=backend,park_max_step_s=park_domain_limit,
                checkpoint=checkpoint["dfn"] if checkpoint is not None else None)
        finally:
            source.close()
        self.variation_provenance.update(independently_solved_cells=0,independent_ROM_states=self.inner.batch.count)
        if checkpoint is not None:
            self.jig=np.asarray(checkpoint["jig_temperatures_c"],float)
            self.initial_soc=np.asarray(checkpoint["initial_representative_soc"],float)
            if (self.jig.shape!=(self.nmodules,) or self.initial_soc.shape!=(self.inner.batch.count,)
                    or not np.isfinite(self.jig).all() or not np.isfinite(self.initial_soc).all()):
                raise ValueError("Incomplete saved ROM vehicle thermal state")
            self.set_mode(checkpoint["mode"])
            self.last_cooling_command=copy.deepcopy(checkpoint["last_cooling_command"])
            self.last_thermal_balance=copy.deepcopy(checkpoint["thermal_balance"])
            self.last_voltage_peak_v=float(checkpoint["last_voltage_peak_v"])
            self.aging_projection=copy.deepcopy(checkpoint["aging_projection"])
        self.mean_voltage_v=float(checkpoint["mean_voltage_v"]) if checkpoint else self.inner.mean_voltage_v
        self._refresh_aging()

    def _terminal_voltage(self):
        return self.inner.mean_voltage_v

    def _aging_state(self, efc):
        return self._cycling_curve.state(efc=efc)

    def cooling_for_phase(self, phase):
        return cooling_power(phase, self._thermal_state(), self.full_config)

    def _thermal_state(self):
        thermal = super()._thermal_state()
        if hasattr(self, "_operating_policy"):
            thermal["_frozen_operating_policy"] = self._operating_policy
        return thermal

    def configure_phase(self, phase, phase_elapsed):
        # Only the explicit off-park stage qualifies. Powered waiting retains
        # the normal thermal/electrical integration and controller behavior.
        if phase["mode"] == "rest" and phase["name"] == "depot_off_park":
            self._park_precise_until = self.inner.time_s + max(0., PARK_TRANSIENT_S-phase_elapsed)
        else:
            self._park_precise_until = None

    def _try_park_step(self, remaining, current, ambient, boundary):
        if (self._park_precise_until is not None and self.inner.time_s >= self._park_precise_until-1e-8
                and remaining > 10. and 0. <= current <= PARK_PACK_CURRENT_A):
            # The original 60 s path remains the first fallback. Longer
            # attempts require a tighter thermal envelope at the jig boundary.
            baseline = min(PARK_STEP_S, remaining)
            proposed = min(self.park_step_cap_s, remaining)
            durations = ((proposed, baseline) if proposed > baseline
                         and np.max(np.abs(boundary-ambient)) <= .15 else (baseline,))
            for duration in durations:
                stats = self.adaptive_step_stats["park"] if duration > baseline else None
                if stats is not None:
                    stats["attempted"] += 1
                projection = self._project_aging(current, duration)
                try:
                    result = self.inner.step_park_current(duration,current,ambient,
                        boundary_temperatures_c=boundary,
                        capacity_retention=projection["capacity_retention_fraction"] if projection is not None else 1.)
                except StepRejectedError:
                    if stats is not None:
                        stats["fallback"] += 1
                    continue
                if stats is not None:
                    stats["accepted"] += 1
                return duration, result, projection
        return None

    def _project_aging(self, current, duration):
        if not self.aging_enabled:
            return None
        efc = (self.inner.charge_ah+self.inner.discharge_ah+abs(current)*duration/3600)/(2*self.reference_usable_pack_ah)
        return self._aging_state(efc)

    def _held_interval(self, dt, current, ambient, command):
        left = float(dt)
        voltage_integral = heat_total = air_total = jig_energy = 0.
        peak = -math.inf
        gair = self.thermal_parameters["jig_air_w_k"]
        cj = self.thermal_parameters["jig_mass_j_k"]
        node_cooling = np.asarray(command["heat_rejection_per_node_w"], float)
        passive = not np.any(node_cooling)
        while left > 1e-9:
            boundary = self.jig[self._module_ids]
            parked = self._try_park_step(left, current, ambient, boundary) if passive else None
            if parked is None:
                duration = min(10., left)
                projection = self._project_aging(current, duration)
                result = self.inner.step_current(duration, current, ambient, boundary_temperatures_c=boundary,
                    capacity_retention=projection["capacity_retention_fraction"] if projection is not None else 1.)
            else:
                duration, result, projection = parked
            if projection is not None:
                self.aging_projection = projection
            voltage_integral += self.inner.mean_voltage_v*duration
            peak = max(peak, max(cell["voltage_v"] for cell in result["cells"]))
            node_heat = np.bincount(self._module_ids,
                weights=np.array(result["mean_heat_to_boundary_w_by_engine"])*self._physical_weights,
                minlength=self.nmodules)
            before = self.jig
            per_cell = (node_heat-node_cooling)/self.cells_per_module
            decay = math.exp(-gair*duration/cj)
            self.jig = ambient+(before-ambient)*decay+per_cell/gair*(1-decay)
            energy = float(np.sum((self.jig-before)*cj*self.cells_per_module))
            heat_total += float(sum(node_heat))*duration
            jig_energy += energy
            air_total += float(sum(node_heat-node_cooling))*duration-energy
            left -= duration
        self.mean_voltage_v = voltage_integral/dt
        self.last_voltage_peak_v = peak
        self.last_cooling_command = copy.deepcopy(command)
        active = float(sum(node_cooling))*dt
        self.last_thermal_balance = dict(interval_s=dt, cell_to_jig_j=heat_total, jig_energy_change_j=jig_energy,
            jig_to_air_j=air_total, active_cooling_j=active,
            energy_residual_j=heat_total-jig_energy-air_total-active)
        self._refresh_aging()

    def _refresh_aging(self):
        if not isinstance(self.inner,LongROMPack):return super()._refresh_aging()
        self.capacity_retention=self.inner.capacity_retention.copy()
        self.new_capacities_ah=self.inner.batch.nominal_capacity_ah.copy()
        self.capacities_ah=self.new_capacities_ah*self.capacity_retention
        self.resistance_multiplier=np.ones(self.inner.batch.count)

    @property
    def dfn_provenance(self):
        return dict(super().dfn_provenance,model="conservative_M50T_local_ROM",
            cell_state_storage="per_representative_anchor_and_reduced_state",
            thermal_coupling="ROM_interval_heat_to_existing_weighted_module_jig",
            parallel_coupling="ROM_endpoint_weighted_parallel_solution",
            experimental_active_time_step=self.adaptive_active,
            off_parking_step_cap_s=self.park_step_cap_s,
            independently_solved_cells=0,independent_ROM_states=self.inner.batch.count,
            real_vehicle_lifetime_validated=False)

    def checkpoint(self):
        return dict(super().checkpoint(),engine="M50TLongROMVehiclePack",mean_voltage_v=self.mean_voltage_v)
