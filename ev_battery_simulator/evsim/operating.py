"""Source-labelled operating policies; no implicit free active cooling.

These helpers do not themselves step a battery or update its temperatures.
The caller must apply the returned node heat removal and electric power in
the same interval. Parking transfers Tesla owner guidance to a 58 kWh energy
reference at the user's request; it is not a measured ID.3 sleep profile.
"""
import json
import math
from bisect import bisect_right
from .config import ROOT, ConfigError


def operating_policy():
    return json.loads((ROOT / "calibration/operating_policies.json").read_text(encoding="utf-8"))


def regen_charge_policy(config=None):
    """Load the declared approximate drive-regeneration map and provenance.

    Load once per run and pass it to regen_charge_limit(policy=...) to avoid
    disk access at every interval. The numeric table is an engineering
    hypothesis, not a digitized BMW map or an identified ID.3 calibration.
    """
    dfn=bool(config and config.get("battery",{}).get("model")=="DFN")
    m50t=bool(config and config.get("battery",{}).get("parameter_set")=="M50T_COMPOSITE_DFN_RESEARCH")
    filename=("m50t_regen_charge_policy.json" if m50t else
              "dfn_regen_charge_policy.json" if dfn else "regen_charge_policy.json")
    policy = json.loads((ROOT / "calibration" / filename).read_text(encoding="utf-8"))
    temperatures, socs = policy["temperature_knots_c"], policy["soc_knots_pct"]
    factors = policy["charge_current_factors"]
    for name, knots in (("temperature", temperatures), ("SOC", socs)):
        if (len(knots) < 2 or not all(isinstance(x, (int, float))
                and not isinstance(x, bool) and math.isfinite(x) for x in knots)
                or any(b <= a for a, b in zip(knots, knots[1:]))):
            raise ConfigError(f"Regeneration {name} knots must be finite and increasing")
    if (len(factors) != len(temperatures)
            or any(len(row) != len(socs) for row in factors)
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) or not 0 <= x <= 1
                   for row in factors for x in row)):
        raise ConfigError("Regeneration table must have T rows, SOC columns, and factors in [0,1]")
    if dfn:
        _dfn_drive_soc_guard(policy,0.)
        _dfn_drive_voltage_ceiling(policy)
    return policy


def _dfn_drive_soc_guard(policy,soc_pct):
    """Separate full-SOC taper; a labelled engineering rule, not an OEM map."""
    guard=policy.get("drive_soc_guard",{})
    start,stop=guard.get("taper_start_pct"),guard.get("stop_pct")
    if (any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
            for v in (start,stop)) or not 0<=start<stop<=100):
        raise ConfigError("DFN regeneration requires a separate finite drive SOC taper in [0,100]")
    return max(0.,min(1.,(stop-soc_pct)/(stop-start)))


def _dfn_drive_voltage_ceiling(policy):
    """A required physical trial constraint, not an OEM current-limit map.

    The retained E78 DFN upper event is4.2V. Do not silently turn a missing
    or invalid policy into unlimited charge permission, or raise this boundary
    in order to match a real-vehicle energy measurement.
    """
    control=policy.get("drive_voltage_control",{})
    ceiling=control.get("upper_voltage_v")
    if (control.get("method")!="DFN_trial_endpoint_ceiling"
            or isinstance(ceiling,bool) or not isinstance(ceiling,(int,float))
            or not math.isfinite(ceiling) or not 3.8<=ceiling<=4.2):
        raise ConfigError("DFN drive regeneration requires a finite trial voltage ceiling in [3.8,4.2]V")
    return float(ceiling)


def _bracket(knots, value):
    """Clamped interval and normalized position for piecewise interpolation."""
    value = max(knots[0], min(knots[-1], value))
    index = min(len(knots) - 2, max(0, bisect_right(knots, value) - 1))
    fraction = (value - knots[index]) / (knots[index + 1] - knots[index])
    return index, fraction


def regen_charge_limit(config, temperature_c, soc_pct, high_cell_voltage_v,
                       mode="drive", policy=None, highest_temperature_c=None):
    """Return a positive PACK charge-current magnitude in A.

    temperature_c must be the caller's lowest battery-cell temperature, not
    ambient temperature; soc_pct is the existing BMS estimate. The drive
    map is an approximate trend policy only. DFN driving uses its own
    full-SOC guard, independent of the external charge target. Its voltage
    permission is provisional: the caller MUST enforce the returned ceiling
    by a DFN trial step with rollback. A previously loaded terminal voltage
    is not itself an unconditional charge rejection. Legacy models and
    external charge/rest retain their previous proportional voltage guards.
    Neither the battery state nor measured current is modified here.
    """
    if mode not in ("drive", "charge", "rest"):
        raise ConfigError("Regeneration policy requires drive/charge/rest mode")
    values = {"battery temperature": temperature_c, "BMS SOC": soc_pct,
              "maximum cell voltage": high_cell_voltage_v}
    for name, value in values.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ConfigError(f"Regeneration {name} must be finite")
    if not 0 <= soc_pct <= 100:
        raise ConfigError("Regeneration BMS SOC must be in [0,100]")
    b = config["battery"]
    dfn=b.get("model")=="DFN"
    policy = regen_charge_policy(config) if policy is None else policy
    soc_guard = (_dfn_drive_soc_guard(policy,soc_pct) if dfn and mode=="drive" else
                 max(0., min(1., (b["charge_target_soc_pct"] - soc_pct) / 5.)))
    predictive_ceiling=(_dfn_drive_voltage_ceiling(policy) if dfn and mode=="drive" else None)
    voltage_guard = (1. if predictive_ceiling is not None else
        max(0., min(1., (b["voltage_guard_high_v"] - high_cell_voltage_v) / .15)))
    if mode == "drive":
        ti, tf = _bracket(policy["temperature_knots_c"], temperature_c)
        si, sf = _bracket(policy["soc_knots_pct"], soc_pct)
        table = policy["charge_current_factors"]
        lower = table[ti][si] * (1 - sf) + table[ti][si + 1] * sf
        upper = table[ti + 1][si] * (1 - sf) + table[ti + 1][si + 1] * sf
        factor = lower * (1 - tf) + upper * tf
    else:
        factor = 0. if temperature_c < 0 else 1.
    # M50T uses its own conservative charge-temperature domain for both
    # driving regeneration and external charging, not E78's warm map.
    if config.get("battery",{}).get("parameter_set")=="M50T_COMPOSITE_DFN_RESEARCH":
        low,high=policy["temperature_limits_c"]
        highest=temperature_c if highest_temperature_c is None else float(highest_temperature_c)
        if temperature_c<low or highest>high:
            factor=0.
    baseline_limit = b["pack_max_charge_a"] * min(factor, soc_guard, voltage_guard)
    advisory = config.get("twin_advisory", {})
    requested_limit = advisory.get("charge_current_limit_a")
    advisory_fields = {} if requested_limit is None else {
        "twin_advisory_source": advisory["source"],
        "twin_advisory_charge_limit_a": requested_limit,
        "baseline_current_limit_a": baseline_limit,
        "twin_advisory_binding": requested_limit < baseline_limit,
    }
    return {
        "policy_id": policy["policy_id"],
        "mode": mode,
        "current_limit_a": min(baseline_limit, requested_limit) if requested_limit is not None else baseline_limit,
        "temperature_soc_factor": factor,
        "soc_guard_factor": soc_guard,
        "voltage_guard_factor": voltage_guard,
        "battery_temperature_c": temperature_c,
        "soc_pct": soc_pct,
        "approximate_map_applied": mode == "drive",
        **advisory_fields,
        **({"soc_guard_basis":"separate_drive_full_soc_taper" if mode=="drive" else
                                  "external_charge_target"} if dfn else {}),
        **({"predictive_voltage_ceiling_v":predictive_ceiling,
            "voltage_guard_basis":("DFN_trial_endpoint_constraint_required" if predictive_ceiling is not None
                                    else "external_charge_target_guard"),
            "voltage_constraint_required":predictive_ceiling is not None,
            "voltage_permission_note":("Current permission is provisional; caller must enforce the DFN trial ceiling with rollback, not use factor1 as an unbounded voltage bypass"
                if predictive_ceiling is not None else "External charge/rest retain the original charge-target and0.15V proportional voltage-current guards")}
           if dfn else {}),
    }


def parking_reference(config=None):
    """Return constant HV-equivalent energy/day policy and provenance.

    The optional config keeps an explicit public API. The energy reference
    is the policy's labelled 58 kWh usable energy, not rated Ah times a
    guessed battery voltage.
    """
    policy = operating_policy()
    p = policy["parking"]
    power = (p["reference_energy_kwh"] * 1000 * p["daily_energy_fraction"]
             / p["reference_period_hours"])
    return {
        "policy_id": policy["policy_id"],
        "reference_energy_kwh": p["reference_energy_kwh"],
        "daily_energy_fraction": p["daily_energy_fraction"],
        "equivalent_power_w": power,
        "equivalent_energy_kwh_per_day": power * 24 / 1000,
        "source_kind": p["source_kind"],
        "source_url": p["source_url"],
        "active_cooling_enabled": False,
        "scope": p["application_scope"],
        "limitations": p["limitations"],
    }


def parking_power_w(config=None):
    return parking_reference(config)["equivalent_power_w"]


def thermal_parameters():
    """Prefer the TRAIN-refitted boundary; retain legacy fallback."""
    preferred=ROOT/"calibration/id3_realistic_thermal.json"
    path=preferred if preferred.exists() else ROOT/"calibration/id3_thermal.json"
    return json.loads(path.read_text(encoding="utf-8"))


def cooling_power(phase, thermal_state, config=None):
    """Compute one interval's thermal/electrical cooling command.

    phase is a mode string or phase dictionary. thermal_state contains:
      {"jig_temperatures_c": [...], "represented_cells": [...]}
    For physical-cell nodes use weights of 1; for nine equal module nodes
    use weights of 24. Weights may be omitted only when config permits an
    unambiguous inference from physical-cell or module node count.

    heat_rejection_per_node_w is TOTAL heat removal at each node. Divide
    by represented-cell counts if the downstream model evolves per-cell
    representative variables.
    """
    mode = phase.get("mode") if isinstance(phase, dict) else phase
    if mode not in ("drive", "rest", "charge"):
        raise ConfigError("Cooling policy requires drive/rest/charge mode")
    if not isinstance(thermal_state, dict) or "jig_temperatures_c" not in thermal_state:
        raise ConfigError("Cooling requires explicit jig_temperatures_c")
    temperatures = [float(t) for t in thermal_state["jig_temperatures_c"]]
    if not temperatures or not all(math.isfinite(t) for t in temperatures):
        raise ConfigError("Cooling jig temperatures must be finite and nonempty")
    represented = thermal_state.get("represented_cells")
    if represented is None:
        if config is None:
            raise ConfigError("Supply represented_cells or battery topology")
        b = config["battery"]
        count = b["series_groups"] * b["parallel_cells"]
        if len(temperatures) == count:
            represented = [1] * count
        elif len(temperatures) == b["modules"]:
            represented = [count / b["modules"]] * b["modules"]
        else:
            raise ConfigError("Cooling node count does not match battery topology")
    represented = [float(n) for n in represented]
    if len(represented) != len(temperatures) or not all(
            math.isfinite(n) and n > 0 for n in represented):
        raise ConfigError("Cooling represented_cells must be positive and match nodes")
    if config is not None:
        b = config["battery"]
        expected = b["series_groups"] * b["parallel_cells"]
        if not math.isclose(sum(represented), expected, rel_tol=0, abs_tol=1e-8):
            raise ConfigError("Cooling node weights must cover physical battery cells")
    policy = thermal_state.get("_frozen_operating_policy") or operating_policy()
    c = policy["cooling"]
    cop = c["cop"]
    if not math.isfinite(cop) or cop <= 0:
        raise ConfigError("Cooling COP must be positive")
    thermal = thermal_state.get("thermal_parameters") or thermal_parameters()
    permitted = mode in c["enabled_modes"]
    baseline_setpoint = thermal["cooling_setpoint_c"]
    advisory = config.get("twin_advisory", {}) if config is not None else {}
    requested_setpoint = advisory.get("cooling_setpoint_c")
    setpoint = min(baseline_setpoint, requested_setpoint) if requested_setpoint is not None else baseline_setpoint
    advisory_fields = {} if requested_setpoint is None else {
        "twin_advisory_source": advisory["source"],
        "twin_advisory_cooling_setpoint_c": requested_setpoint,
        "baseline_cooling_setpoint_c": baseline_setpoint,
        "effective_cooling_setpoint_c": setpoint,
    }
    per_cell = [
        min(thermal["cooling_max_w_per_cell"],
            thermal["cooling_conductance_w_k"] *
            max(t - setpoint, 0.0)) if permitted else 0.0
        for t in temperatures
    ]
    per_node = [q * n for q, n in zip(per_cell, represented)]
    total = sum(per_node)
    return {
        "policy_id": policy["policy_id"],
        "mode": mode,
        "cooling_permitted": permitted,
        "cooling_enabled": total > 0,
        "heat_rejection_w_per_physical_cell": per_cell,
        "heat_rejection_per_node_w": per_node,
        "represented_cells": represented,
        "pack_heat_rejection_w": total,
        "cooling_electric_power_w": total / cop,
        "cop": cop,
        "thermal_parameters_source": (
            "explicit thermal_state override" if thermal_state.get("thermal_parameters") else
            "calibration/id3_realistic_thermal.json" if (ROOT/"calibration/id3_realistic_thermal.json").exists()
            else c["heat_rejection_source"]),
        "source_kind": c["cop_evidence_kind"],
        "source_url": c["cop_source_url"],
        **advisory_fields,
    }
