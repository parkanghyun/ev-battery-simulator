"""Traceable M50T identity; no solver or OEM BMS mapping is loaded here."""
import hashlib
from .config import ROOT

PARAMETER_SET = "M50T_COMPOSITE_DFN_RESEARCH"
CHEMISTRY = "LG_M50T_NMC811_graphite_SiOx"
RATED_CELL_AH = 5.0
REFERENCE_USABLE_CELL_AH = 4.8421280913
THERMAL_STRATEGY = "108_independent_series_groups_x_8_thermal_stratified_parallel_representatives_v2"
MESH_PROFILES = {
    "reference": {"x_n": 10, "x_s": 8, "x_p": 10, "r_n": 12,
                  "r_n_prim": 12, "r_n_sec": 12, "r_p": 12},
    "fast": {"x_n": 4, "x_s": 4, "x_p": 4, "r_n": 6,
             "r_n_prim": 6, "r_n_sec": 6, "r_p": 6},
}


def series_layout(config):
    """Separate physical topology from optional nonuniform representative zones."""
    b=config["battery"]
    grouping=b.get("dfn_series_grouping", "independent")
    if not isinstance(grouping,str) or grouping not in ("independent", "guarded_module3"):
        raise ValueError("M50T series grouping must be independent or guarded_module3")
    guarded=grouping=="guarded_module3"
    return dict(series_grouping=grouping,
        resolved_series_zones=3*b["modules"] if guarded else b["dfn_series_zones"],
        configured_physical_series_groups=b["dfn_series_zones"],
        series_groups_per_zone=None if guarded else b["series_groups"]//b["dfn_series_zones"],
        series_group_count_distribution={"1":2*b["modules"], "10":b["modules"]} if guarded else {"1":b["series_groups"]},
        thermal_strategy=("9_module_weak_singleton_highR_singleton_normal_medoid_1_1_10_x8_v1" if guarded else THERMAL_STRATEGY))


def model_identity(config):
    b = config["battery"]
    layout=series_layout(config)
    mesh_profile = b.get("dfn_mesh_profile", "reference")
    if mesh_profile not in MESH_PROFILES:
        raise ValueError("M50T DFN mesh profile must be reference or fast")
    library = ROOT.parent / "ev_battery_electrochemical"
    names = ("echem/m50t_pack.py", "echem/m50t_series_grouping.py", "echem/m50t_parallel_worker.py", "echem/m50t_execution.py", "echem/m50t_native_batch.py", "echem/checkpoint.py", "echem/parameters.py", "echem/m50t_calibrated.py", "echem/m50t_evidence.py",
             "echem/m50t_population.py", "echem/m50t_candidate.py", "echem/weighted_parallel.py",
             "echem/m50t_rom_coupling.py", "echem/m50t_rom_predictor.py", "echem/m50t_rom.py", "echem/m50t_rom_batch.py",
             "echem/shared_engine.py", "echem/engine.py", "calibration/m50t_initial_state.json",
             "datasets/m50t_parallel/source/cohort.json",
             "datasets/m50t_cycling/cycling_loss_table.json",
             "datasets/m50t_calendar/calendar_loss_table.json")
    # Missing evidence is an error, never an implicit substitute calibration.
    sources = {name: hashlib.sha256((library / name).read_bytes()).hexdigest() for name in names}
    policy_names = ("m50t_virtual_pack_thermal.json", "m50t_regen_charge_policy.json")
    policies = {name: hashlib.sha256((ROOT / "calibration" / name).read_bytes()).hexdigest()
                for name in policy_names}
    adapter = ROOT / "evsim/m50t_pack.py"
    return {"model": "grouped_M50T_DFN_108S32P_research_v1", "chemistry": CHEMISTRY,
            "parameter_set": PARAMETER_SET, "seed": config["seed"],
            "series": b["series_groups"], "parallel": b["parallel_cells"],
            "modules": b["modules"], "series_zones": layout["resolved_series_zones"],
            "series_grouping": layout["series_grouping"],
            "configured_physical_series_groups":layout["configured_physical_series_groups"],
            "parallel_representatives": b["dfn_parallel_representatives"],
            "mesh_profile": mesh_profile, "mesh": dict(MESH_PROFILES[mesh_profile]),
            "solver_backend_policy": b.get("dfn_solver_compile", "auto"),
            "thermal_strategy": layout["thermal_strategy"], "bus_resistance_ohm": b["bus_resistance_ohm"],
            "heat_transfer_w_m2k":b["heat_transfer_w_m2k"],
            "measured_capacity_trajectory":{"reference_cell":b.get("m50t_aging_reference_cell", "Expt4_E"),
                "enabled":bool(config.get("lifetime", {}).get("enabled", False)),
                "resistance_growth_added":False,"calendar_loss_added":False},
            "state_schema": "grouped_DFN_and_conditioned_empirical_aging_v1",
            "rated_cell_capacity_ah": RATED_CELL_AH,
            "reference_usable_cell_capacity_ah": REFERENCE_USABLE_CELL_AH,
            "bms_capacity_estimator": {"enabled": False, "soh": "unvalidated_initial_prior"},
            "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
            "controller_sha256": hashlib.sha256((ROOT / "evsim/dfn_controller.py").read_bytes()).hexdigest(),
            "source_sha256": sources, "operating_policy_sha256":policies}
