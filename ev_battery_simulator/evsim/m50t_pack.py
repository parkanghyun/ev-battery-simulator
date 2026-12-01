"""M50T grouped DFN plant behind the existing vehicle simulator interface.

Application defaults represent3456 physical cells with216 guarded DFNs and
explicit nonuniform membership; the independent reference retains864 states.
The measured
ageing trajectory is an effective property projection, never a BMS estimate,
mechanistic degradation inference, or independent real-world RUL truth.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from types import SimpleNamespace

import numpy as np

from .config import ROOT
LIBRARY_ROOT = ROOT.parent / "ev_battery_electrochemical"
if str(LIBRARY_ROOT) not in sys.path:
    sys.path.insert(0, str(LIBRARY_ROOT))
from .dfn_controller import DFNPowerController
from .m50t_reference import model_identity, REFERENCE_USABLE_CELL_AH, MESH_PROFILES, series_layout
from .operating import cooling_power
from echem.m50t_pack import M50TPack
from echem.m50t_evidence import M50TEvidence
from echem.checkpoint import finite_json


class M50TDFNPack(DFNPowerController):
    """Keep physical topology explicit under either declared DFN resolution."""

    def __init__(self, config, progress=print, checkpoint=None):
        self.full_config = copy.deepcopy(config)
        self.config = b = self.full_config["battery"]
        self.mesh_profile = b.get("dfn_mesh_profile", "reference")
        if not isinstance(self.mesh_profile, str) or self.mesh_profile not in MESH_PROFILES:
            raise ValueError("M50T DFN mesh profile must be reference or fast")
        self.dfn_mesh = dict(MESH_PROFILES[self.mesh_profile])
        self.series_layout = series_layout(self.full_config)
        self.series_grouping = self.series_layout["series_grouping"]
        self.series, self.parallel, self.nmodules = b["series_groups"], b["parallel_cells"], b["modules"]
        self.ncells = self.series * self.parallel
        self.series_per_module = self.series // self.nmodules
        self.cells_per_module = self.ncells // self.nmodules
        self.nominal_cell_ah, self.nominal_pack_ah = 5., 5. * self.parallel
        self.reference_usable_pack_ah = REFERENCE_USABLE_CELL_AH * self.parallel
        thermal_path = ROOT / "calibration/m50t_virtual_pack_thermal.json"
        self.thermal_parameters = json.loads(thermal_path.read_text(encoding="utf-8"))
        self.identity = model_identity(self.full_config)
        self.aging_enabled = bool(config.get("lifetime", {}).get("enabled", False))
        self.aging_reference = b.get("m50t_aging_reference_cell", "Expt4_E")
        self.evidence = M50TEvidence()
        # Verify measured data and the selected condition before creating a pack.
        self.aging_projection = self.evidence.cycling_state("kirkaldy2024", self.aging_reference, efc=0.)
        requested = dict(series=self.series, parallel=self.parallel, modules=self.nmodules,
            series_zones=self.series_layout["resolved_series_zones"], series_grouping=self.series_grouping,
            parallel_representatives=b["dfn_parallel_representatives"],
            parallel_workers=b.get("dfn_parallel_workers",1), compile_solver=b.get("dfn_solver_compile","auto"),
            native_batch=b.get("dfn_native_batch",True),
            # Cheap convergence seed only. Every accepted cell state remains a
            # full DFN integration; no ROM trajectory is accepted by the app.
            rom_current_predictor=True,current_seed_policy="equal_current_transition",
            mesh=dict(self.dfn_mesh),
            seed=config["seed"], initial_soc_pct=b["initial_soc_pct"],
            initial_soc_spread_pct=b.get("initial_soc_spread_pct", 0.),
            initial_temperature_c=b["initial_temperature_c"],
            initial_temperature_spread_c=b.get("initial_temperature_spread_c", 0.),
            bus_resistance_ohm=b["bus_resistance_ohm"], max_abs_cell_current_a=12.,
            cell_boundary_conductance_w_k=self.thermal_parameters["cell_surface_area_m2"] * b["heat_transfer_w_m2k"])
        if checkpoint:
            if checkpoint.get("engine") != "M50TDFNPack" or checkpoint.get("identity") != self.identity:
                raise ValueError("저장된 배터리가 이 M50T 모델·노화/열 설정과 다릅니다. 새 배터리 ID를 사용하세요")
            requested = copy.deepcopy(checkpoint["initial_dfn_config"])
            if (requested.get("series_grouping", "independent") != self.series_grouping or
                    requested.get("series_zones") != self.series_layout["resolved_series_zones"]):
                raise ValueError("저장된 DFN 직렬 그룹화와 선택한 방식이 다릅니다. 새 배터리 ID를 사용하세요")
            saved_mesh = {**MESH_PROFILES["reference"], **requested.get("mesh", {})}
            if saved_mesh != self.dfn_mesh:
                raise ValueError("저장된 DFN 메시와 선택한 프로필이 다릅니다. 새 배터리 ID를 사용하세요")
        # Restore the original physical initialization while honoring the
        # present run's execution policy. Worker count is not battery state.
        requested["parallel_workers"] = b.get("dfn_parallel_workers",1)
        requested["compile_solver"] = b.get("dfn_solver_compile","auto")
        requested["native_batch"] = b.get("dfn_native_batch",True)
        requested["rom_current_predictor"] = True
        requested["current_seed_policy"] = "equal_current_transition"
        # Mesh changes alter the DAE dimension. The explicit comparison above
        # prevents a saved reference state from silently becoming a fast state.
        requested["mesh"] = dict(self.dfn_mesh)
        self.initial_dfn_config = requested
        self.inner = M50TPack(requested, checkpoint=checkpoint["dfn"] if checkpoint else None, progress=progress)
        self.mode = checkpoint.get("mode", "rest") if checkpoint else "rest"
        self.jig = np.array(checkpoint["jig_temperatures_c"] if checkpoint else
                            [requested["initial_temperature_c"]] * self.nmodules, float)
        if self.jig.shape != (self.nmodules,) or not np.isfinite(self.jig).all():
            raise ValueError("M50T module thermal checkpoint is incomplete")
        self._module_ids = np.array([m["module_id"] - 1 for m in self.inner.mapping])
        self._physical_weights = np.array([m["represented_physical_cells"] for m in self.inner.mapping], float)
        self.initial_soc = np.array(checkpoint["initial_representative_soc"] if checkpoint else
                                   [c["soc_pct"] / 100 for c in self.inner.state["cells"]], float)
        if self.initial_soc.shape != (len(self.inner.engines),) or not np.isfinite(self.initial_soc).all():
            raise ValueError("M50T representative initial state is incomplete")
        self.cell_parameters = [dict(m, cell_id=i+1, source_cell_id=self.inner.source_cell_ids[i],
            capacity_ah=e.nominal_capacity_ah, initial_soc_pct=100*self.initial_soc[i],
            initial_temperature_c=self.inner.initial_representatives[i]["initial_temperature_c"],
            capacity_scatter_basis="paired_M50T_measured_cohort_relative_accessible_area",
            r0_factor=1., r1_factor=1.) for i, (m, e) in enumerate(zip(self.inner.mapping, self.inner.engines))]
        self.variation_provenance = dict(method="thermal_stratified_weighted_paired_cohort",
            independently_solved_cells=len(self.inner.engines), physical_cell_count=self.ncells,
            series_grouping=self.series_grouping,
            source_sha256=self.inner._metadata["cohort_sha256"],
            limitations=["19 measured fresh cells resampled into virtual populations; not3456 measured cells.",
                         "Unresolved within-zone series variation and within-cluster parallel extrema remain."])
        if self.series_grouping=="guarded_module3":
            self.variation_provenance["limitations"].append(
                "Per module two initially selected guard groups are singleton states; ten normal series groups share one medoid. Guards are not a guarantee of future worst-cell identity.")
        self.modules = [dict(module_id=i+1, nominal_capacity_ah=self.nominal_cell_ah,
            initial_soc_pct=requested["initial_soc_pct"], initial_temperature_c=requested["initial_temperature_c"],
            represented_physical_cells=self.cells_per_module, independent_cell_states=False,
            thermal_parameters_source="calibration/m50t_virtual_pack_thermal.json") for i in range(self.nmodules)]
        self.aging = SimpleNamespace(extrapolation_flags=set())
        if checkpoint:
            self.aging_projection = copy.deepcopy(checkpoint["aging_projection"])
        self.mean_voltage_v = self.inner.mean_voltage_v
        self.last_cooling_command = (copy.deepcopy(checkpoint["last_cooling_command"]) if checkpoint else
                                     cooling_power("rest", self._thermal_state(), self.full_config))
        self.last_thermal_balance = copy.deepcopy(checkpoint.get("thermal_balance", {})) if checkpoint else {}
        self.last_voltage_peak_v = (float(checkpoint["last_voltage_peak_v"]) if checkpoint else
                                   max(c["voltage_v"] for c in self.inner.state["cells"]))
        self._refresh_aging()

    @property
    def dfn_provenance(self):
        return dict(self.inner._metadata, execution_policy=self.inner.execution_policy,
            mesh_profile=self.mesh_profile,finite_volume_mesh=dict(self.dfn_mesh),
            series_grouping=self.series_grouping,
            resolved_series_zones=self.series_layout["resolved_series_zones"],
            physical_series_groups=self.series,
            series_group_count_distribution=self.series_layout["series_group_count_distribution"],
            physical_series_membership=copy.deepcopy(getattr(self.inner,"zone_series_group_ids",[])),
            series_selection_scope="initial population guards only; normal series evolution shares a medoid" if self.series_grouping=="guarded_module3" else "every physical series group has an independent parallel DFN zone",
            thermal_coupling="DFN_integrated_heat_to_weighted_module_jig_with_electrical_cooling_load",
            thermal_coefficients="M50_family_cell_prior_and_transferred_pack_hardware_totals_not_M50T_vehicle_fit",
            thermal_operator_split_max_s=10., cell_state_storage="separate_y_yp_per_representative",
            usable_capacity_reference_ah=self.reference_usable_pack_ah,
            voltage_quadrature="held_current_endpoint_voltage_times_dt",
            ageing_scope="fixed_measured_condition_trajectory_capacity_projection_only",
            aging_reference_cell=self.aging_reference, public_SOH_estimator=False,
            virtual_pack_OEM_vehicle_verified=False)

    @property
    def dfn_cell_mapping(self):
        rows=[];branches={}
        for m in self.inner.mapping:
            ids=m.get("physical_series_group_ids")
            if ids is None and self.series_grouping=="independent" and m["series_multiplicity"]==1:
                ids=[m["series_group"]]
            if (not isinstance(ids,list) or len(ids)!=m["series_multiplicity"] or len(set(ids))!=len(ids)
                    or any(type(s) is not int or not 1<=s<=self.series for s in ids)
                    or any((s-1)//self.series_per_module+1!=m["module_id"] for s in ids)
                    or m["represented_physical_cells"]!=len(ids)*m["parallel_multiplicity"]):
                raise ValueError("M50T explicit physical series membership is incomplete or inconsistent")
            for series in ids:
                for _ in range(m["parallel_multiplicity"]):
                    branch=branches.get(series,0)+1;branches[series]=branch
                    rows.append(dict(cell_id=(series-1)*self.parallel+branch,series_group=series,
                        parallel_branch=branch,module_id=m["module_id"],
                        independent_engine_id=m["independent_engine_id"],
                        source_physical_series_group_id=m.get("source_physical_series_group_id",m["series_group"]),
                        state_basis="shared_representative_not_independent_physical_cell",
                        parallel_multiplicity=m["parallel_multiplicity"],series_multiplicity=m["series_multiplicity"]))
        if branches!={s:self.parallel for s in range(1,self.series+1)} or len(rows)!=self.ncells:
            raise ValueError("M50T physical mapping must cover every series group and parallel branch exactly once")
        return sorted(rows,key=lambda row:row["cell_id"])

    @property
    def aging_diagnostics(self):
        source_efc = (self.inner.charge_ah+self.inner.discharge_ah)/(2*self.reference_usable_pack_ah)
        return dict(capacity_soh_model_pct=float(100*np.average(self.capacity_retention, weights=self._physical_weights)),
            source_profile=self.aging_reference, source_condition=self.aging_projection["condition"],
            measured_projection=self.aging_projection, aging_enabled=self.aging_enabled,
            age_days=self.inner.age_days, efc_rated=self.inner.efc, efc_measured_reference=source_efc,
            efc_definition="terminal charge+discharge Ah/(2*fresh calibrated usable pack Ah); reference-source RPT excluded",
            resistance_usable_as_cell_aging=False, aging_in_domain=True,
            aging_extrapolation_flags=sorted(self.aging.extrapolation_flags),
            scope="private_effective_property_not_BMS_SOH_RPT_truth_or_training_label",
            limitations=["Fixed source25C/0..100SOC/drive-cycle trajectory is not an identified dynamic taxi ageing law.",
                "Calendar loss is already present in the cycling trajectory and is not added again.",
                "Calendar dataset is retained for standalone condition comparison, not unvalidated additive fade.",
                "Measured0.1s resistance growth is not added to contact R: effective-area changes already alter DFN resistance.",
                "Native SEI/plating and mechanism inference are disabled; no independent lifetime validation."])

    def _refresh_aging(self):
        self.capacity_retention = self.inner.capacity_retention.copy()
        self.new_capacities_ah = np.array([e.nominal_capacity_ah for e in self.inner.engines])
        self.capacities_ah = self.new_capacities_ah * self.capacity_retention
        self.resistance_multiplier = np.ones(len(self.inner.engines))  # no identified scalar DCIR-growth law
        self.aging.extrapolation_flags = {"M50T_fixed_source_condition_projection",
            "dynamic_temperature_SOC_ageing_not_identified", "calendar_not_added_to_total_cycling_fade",
            "resistance_growth_not_separately_identified", "grouped_extrema_not_full_cell_truth"}

    @property
    def state(self):
        return dict(self.inner.state, **self._thermal_state(), dfn_aging_diagnostics=self.aging_diagnostics)

    def _snapshot(self):
        return (self.inner.runtime_snapshot(), self.jig.copy(), self.mean_voltage_v,
            copy.deepcopy(self.last_cooling_command), copy.deepcopy(self.last_thermal_balance),
            self.last_voltage_peak_v, copy.deepcopy(self.aging_projection))

    def _restore(self, saved):
        self.inner.restore_runtime(saved[0]); self.jig=saved[1].copy(); self.mean_voltage_v=saved[2]
        self.last_cooling_command=copy.deepcopy(saved[3]); self.last_thermal_balance=copy.deepcopy(saved[4])
        self.last_voltage_peak_v=saved[5]; self.aging_projection=copy.deepcopy(saved[6]); self._refresh_aging()

    def _held_interval(self, dt, current, ambient, command):
        left=float(dt); voltage_integral=heat_total=air_total=jig_energy=0.; peak=-math.inf
        th=self.thermal_parameters; gair=th["jig_air_w_k"]; cj=th["jig_mass_j_k"]
        node_cooling=np.asarray(command["heat_rejection_per_node_w"], float)
        while left>1e-9:
            duration=min(10., left)
            q=1.
            if self.aging_enabled:
                # Evaluate once for the proposed accepted endpoint. All power
                # trials restore this state, so neither time nor ageing doubles.
                efc=(self.inner.charge_ah+self.inner.discharge_ah+abs(current)*duration/3600)/(2*self.reference_usable_pack_ah)
                self.aging_projection=self.evidence.cycling_state("kirkaldy2024",self.aging_reference,efc=efc)
                q=self.aging_projection["capacity_retention_fraction"]
            result=self.inner.step_current(duration,current,ambient,
                boundary_temperatures_c=self.jig[self._module_ids], capacity_retention=q)
            voltage_integral+=self.inner.mean_voltage_v*duration
            peak=max(peak,max(c["voltage_v"] for c in result["cells"]))
            node_heat=np.bincount(self._module_ids,
                weights=np.array(result["mean_heat_to_boundary_w_by_engine"])*self._physical_weights,
                minlength=self.nmodules)
            before=self.jig.copy(); per_cell=(node_heat-node_cooling)/self.cells_per_module
            decay=math.exp(-gair*duration/cj)
            self.jig=ambient+(before-ambient)*decay+per_cell/gair*(1-decay)
            energy=float(np.sum((self.jig-before)*cj*self.cells_per_module))
            heat_total+=float(sum(node_heat))*duration; jig_energy+=energy
            air_total+=float(sum(node_heat-node_cooling))*duration-energy
            left-=duration
        self.mean_voltage_v=voltage_integral/dt; self.last_voltage_peak_v=peak
        self.last_cooling_command=copy.deepcopy(command)
        active=float(sum(node_cooling))*dt
        self.last_thermal_balance=dict(interval_s=dt,cell_to_jig_j=heat_total,jig_energy_change_j=jig_energy,
            jig_to_air_j=air_total,active_cooling_j=active,
            energy_residual_j=heat_total-jig_energy-air_total-active)
        self._refresh_aging()

    def checkpoint(self):
        value=dict(engine="M50TDFNPack",version=1,identity=self.identity,
            initial_dfn_config=self.initial_dfn_config,dfn=self.inner.checkpoint(),
            initial_representative_soc=self.initial_soc.tolist(),jig_temperatures_c=self.jig.tolist(),
            mode=self.mode,last_cooling_command=self.last_cooling_command,thermal_balance=self.last_thermal_balance,
            last_voltage_peak_v=self.last_voltage_peak_v,aging_projection=self.aging_projection)
        finite_json(value)
        return value
