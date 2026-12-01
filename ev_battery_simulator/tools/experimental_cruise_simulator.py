# Experimental numerical validation copy; NOT imported by the production UI.
# Source: evsim/simulator.py SHA256: aa417b43636a42b966e44133dfe3fadf1a4111e3cb00791505ce80fc7e91b58e
# Only source-relative imports and the explicitly marked cruise-step policy differ.
"""EV demand, charge limits, real PyBaMM state stepping, and OBD observations."""
import numpy as np
from evsim.battery import create_pack, SimulationLimit
from evsim.config import validate_config
from evsim.signals import ObservationLayer, private_truth
from evsim.vehicle import DriveProfile, drive_demand
from evsim.route import RouteProfile
from evsim.data_drive import DataDriveProfile,HardEventCounter
from evsim.operating import regen_charge_limit, regen_charge_policy


def run_simulation(config, progress=print, history_db=None, *, steady_drive_step_s=1, steady_transition_window_s=1):
    if not isinstance(steady_drive_step_s, (int, float)) or not 1 <= steady_drive_step_s <= 10:
        raise ValueError("Experimental steady_drive_step_s must be 1..10")
    if steady_transition_window_s not in (1, 10, 30):
        raise ValueError("Experimental steady_transition_window_s must be 1,10,30")
    c = validate_config(config)
    lifetime_enabled=c.get("lifetime",{}).get("enabled",False)
    store=opened=None
    saved={}
    if lifetime_enabled:
        import hashlib
        from evsim.config import ROOT
        from evsim.history import HistoryStore
        from evsim.soh import DEFAULT_SETTINGS
        calibration_files=["id3_cell.json","id3_bms.json","id3_cell_variation.json",
                           "id3_long_rc.json","id3_realistic_thermal.json","id3_aging.json"]
        compatibility={"model":"cell_resolved_2RC_aging_v1","chemistry":"ID3_E78_NMC_graphite",
            "seed":c["seed"],"series":c["battery"]["series_groups"],
            "parallel":c["battery"]["parallel_cells"],"modules":c["battery"]["modules"],
            "bus_resistance_ohm":c["battery"]["bus_resistance_ohm"],
            "bms_capacity_estimator":{"version":1,"settings":DEFAULT_SETTINGS},
            "calibration_sha256":{name:hashlib.sha256((ROOT/"calibration"/name).read_bytes()).hexdigest()
                                  for name in calibration_files}}
        store=HistoryStore(history_db)
        opened=store.open_session(c["lifetime"]["battery_id"],compatibility,
            initial_state={"version":1,"uninitialized":True,"elapsed_s":0.})
        saved=opened["snapshot"]
    offset=float(saved.get("elapsed_s",0.))
    profiles = {i: (DataDriveProfile(p["data_drive"],c["vehicle"],c["seed"]) if "data_drive" in p else RouteProfile(p["drive_plan"],c["vehicle"]) if "drive_plan" in p else
                   DriveProfile(p["profile_csv"],p.get("profile_time_mode")=="original")) for i, p in enumerate(c["phases"])
                if p["mode"] == "drive"}
    for i,p in profiles.items():
        if p.preserve_time and not c["phases"][i].get("repeat_profile",False) and c["phases"][i]["duration_s"] > p.times[-1]:
            raise ValueError("Original-time replay duration exceeds recorded input trace")
    pack = create_pack(c, progress, checkpoint=saved.get("pack"))
    cell_resolved=c["battery"].get("cell_variation_enabled",False)
    observer = ObservationLayer(c, pack, checkpoint=saved.get("observer"),
                                origin_pack_id=opened["origin_pack_id"] if opened else None)
    rows = [observer.observe(pack, offset, c["phases"][0])]
    truth = private_truth(pack, offset)
    if lifetime_enabled:
        pack.record_aging(offset,c["phases"][0]["mode"])
    cell_samples=[]
    thermal_events=[]
    power_control_events=[]
    regen_limit_events=[]
    regen_policy=regen_charge_policy()
    progressive_regen=c["battery"]["parameter_set"]=="TUM_ID3_78Ah"
    def capture_cells():
        if cell_resolved:
            cell_samples.append(np.asarray([
                [s["voltage_v"],s["current_a"],s["temperature_c"],s["soc_pct"]]
                for s in pack.state["cells"]],dtype=float))
    capture_cells()
    elapsed = 0.0
    cycle_context=c.get("cycle_context",{})
    cycle_finished=False
    phase_terminations=[]
    active_phase=None
    phase_elapsed=0.
    events=[]
    event_counter=HardEventCounter()
    status, reason = "completed", ""
    total = sum(p["duration_s"] for p in c["phases"])
    next_progress = 0
    revision=opened["revision"] if opened else 0
    last_saved=0.
    def state_snapshot():
        return {"version":1,"elapsed_s":offset+elapsed,"pack":pack.checkpoint(),
                "observer":observer.checkpoint(),
                "last_cycle_id":max(saved.get("last_cycle_id",0),cycle_context.get("cycle_id",0)),
                "completed_cycles":saved.get("completed_cycles",0)+int(cycle_finished),
                "completed_sessions":saved.get("completed_sessions",0)+1}
    def history_summary():
        last=rows[-1]
        summary=dict(scenario_id=c["scenario_id"],duration_s=elapsed,
            lifetime_elapsed_s=offset+elapsed,odometer_km=last["odometer_km"],
            cumulative_charge_ah=last["cumulative_charge_ah"],
            cumulative_discharge_ah=last["cumulative_discharge_ah"],
            cumulative_charge_kwh=last["cumulative_charge_kwh"],
            cumulative_discharge_kwh=last["cumulative_discharge_kwh"],
            efc_discharge=last["cumulative_discharge_ah"]/pack.nominal_pack_ah,
            soc_bms_pct=last["soc_bms_pct"],soh_bms_pct=last["soh_bms_pct"],
            soh_estimation_status=observer.soh_estimator.snapshot()["soh_estimation_status"],
            driving_distance_km=last["odometer_km"]-rows[0]["odometer_km"])
        if cycle_context:
            summary.update(cycle_id=cycle_context["cycle_id"],
                cycle_stage=last.get("cycle_stage",cycle_context["cycle_stage"]),
                completed_cycles=saved.get("completed_cycles",0)+int(cycle_finished),
                last_cycle_id=max(saved.get("last_cycle_id",0),cycle_context["cycle_id"]))
        return summary
    def save_checkpoint(save_status):
        nonlocal revision,last_saved
        if store is None:
            return
        revision=store.commit_session(c["lifetime"]["battery_id"],revision,state_snapshot(),
            history_summary(),save_status,session_id=opened["session_id"])
        last_saved=elapsed
    def target_reached(phase):
        if "stop_soc_pct" not in phase:
            return False
        if phase["stop_when"]=="above":
            return observer.soc_bms>=phase["stop_soc_pct"]-phase_soc_tolerance
        return observer.soc_bms<=phase["stop_soc_pct"]+phase_soc_tolerance
    def record_phase(reason,reached):
        if active_phase is None:
            return
        last=rows[-1]
        phase_terminations.append(dict(phase=active_phase["name"],mode=active_phase["mode"],
            cycle_stage=active_phase.get("cycle_stage",cycle_context.get("cycle_stage","")),
            reason=reason,target_reached=bool(reached),
            endpoint_tolerance_pp=phase_soc_tolerance,
            target_soc_pct=active_phase.get("stop_soc_pct"),
            start_timestamp_s=offset+phase_start_elapsed,end_timestamp_s=offset+elapsed,
            duration_s=phase_elapsed,soc_bms_start_pct=phase_start_soc,
            soc_bms_pct=observer.soc_bms,
            distance_km=last["odometer_km"]-phase_start_odometer,
            charge_ah=last["cumulative_charge_ah"]-phase_start_charge_ah))
    try:
        for phase_index, original_phase in enumerate(c["phases"]):
            phase=dict(original_phase)
            cycle_labels=({"cycle_id":cycle_context.get("cycle_id",0),
                "cycle_stage":phase.get("cycle_stage",cycle_context.get("cycle_stage","conditioning"))}
                if c.get("cycling") else {})
            active_phase=phase
            phase_start_elapsed=elapsed
            phase_start_soc=observer.soc_bms
            # A small distance cycle must still replenish its actual SOC loss.
            # Keep the maximum .05pp endpoint tolerance while tightening tiny charges.
            phase_soc_tolerance=(min(.05,max(1e-6,.1*max(0.,phase.get("stop_soc_pct",0)-phase_start_soc)))
                if phase.get("stop_when")=="above" else .05)
            phase_start_odometer=rows[-1]["odometer_km"]
            phase_start_charge_ah=rows[-1]["cumulative_charge_ah"]
            charge_progress_start=(0.,observer.soc_bms)
            if cell_resolved:
                pack.set_mode(phase["mode"])
            phase_elapsed = 0.0
            while phase_elapsed < phase["duration_s"]-1e-9:
                if target_reached(phase):
                    break
                dt = min(phase.get("sample_period_s",c["sample_period_s"]),phase["duration_s"]-phase_elapsed)
                profile_time=phase_elapsed
                profile_duration=phase["duration_s"]
                if phase["mode"]=="drive":
                    profile=profiles[phase_index]
                    if phase.get("repeat_profile",False):
                        profile_duration=float(profile.times[-1])
                        profile_time=phase_elapsed%profile_duration
                        if profile_duration-profile_time<1e-7:
                            profile_time=0.
                        dt=min(dt,profile_duration-profile_time)
                    # EXPERIMENTAL: only constant-speed/constant-grade anchor spans
                    # use a larger held-command interval. Acceleration/braking
                    # anchor spans keep the original one-second cadence.
                    if steady_drive_step_s > 1 and isinstance(profile, RouteProfile):
                        next_anchor = profile.next_event_after(profile_time)
                        cruise_v0, cruise_g0 = profile.at(profile_time, profile_duration)
                        cruise_v1, cruise_g1 = profile.at(next_anchor, profile_duration)
                        if abs(cruise_v1-cruise_v0) < 1e-9 and abs(cruise_g1-cruise_g0) < 1e-9:
                            anchor_index = max(0, int(np.searchsorted(profile.times, profile_time+1e-8, side="right"))-1)
                            flat_start = profile.times[anchor_index]
                            # Retain explicit 1s observations immediately after a
                            # speed/current transition. Otherwise interpolation
                            # across the first 10s interval smears the voltage jump.
                            if profile_time-flat_start >= steady_transition_window_s-1e-8:
                                dt = min(float(steady_drive_step_s), phase["duration_s"]-phase_elapsed,
                                         next_anchor-profile_time)
                                if phase.get("repeat_profile", False):
                                    dt = min(dt, profile_duration-profile_time)
                    if phase.get("stop_when")=="below" and observer.soc_bms-phase["stop_soc_pct"]<.2:
                        remaining=max(0.,observer.soc_bms-phase["stop_soc_pct"])
                        dt=min(dt,max(.05,remaining/100*observer.pack_capacity_ah*3600/
                                      c["battery"]["pack_max_discharge_a"]))
                    if isinstance(profile,RouteProfile):
                        dt=min(dt,profile.next_event_after(profile_time)-profile_time)
                # Controller reads virtual sensors/BMS estimate, not private plant SOC.
                low_v, high_v = rows[-1]["cell_voltage_min_v"], rows[-1]["cell_voltage_max_v"]
                demand = {"requested_battery_power_w": c["vehicle"]["auxiliary_power_w"],
                          "distance_km": 0, "speed_kph": 0, "friction_brake_power_w": 0}
                acceleration=0.0
                if phase["mode"]=="rest" and "park_power_w" in phase:
                    demand["requested_battery_power_w"]=phase["park_power_w"]
                if phase["mode"] == "drive":
                    profile = profiles[phase_index]
                    v0, g0 = profile.at(profile_time, profile_duration)
                    v1, g1 = profile.at(profile_time+dt, profile_duration)
                    conditions=profile.conditions_at(profile_time,profile_duration)
                    phase["ambient_temperature_c"]=conditions.get("ambient_temperature_c",phase["ambient_temperature_c"])
                    vehicle=dict(c["vehicle"])
                    if "auxiliary_power_w" in conditions:
                        vehicle["auxiliary_power_w"]=max(0,conditions["auxiliary_power_w"]+
                            vehicle.get("auxiliary_offset_w",0))
                    demand = drive_demand(vehicle, v0, v1, (g0+g1)/2, dt)
                    acceleration=(v1-v0)/3.6/dt
                elif phase["mode"] == "charge":
                    demand["requested_battery_power_w"] = (
                        -phase["charger_power_kw"]*1000*phase["charger_efficiency"]
                        + c["vehicle"]["auxiliary_power_w"])
                cooling=None
                if cell_resolved:
                    from evsim.operating import cooling_power
                    cooling=cooling_power(phase,{
                        "jig_temperatures_c":pack.state["jig_temperatures_c"],
                        "represented_cells":pack.state["represented_cells"],
                        "thermal_parameters":pack.state["thermal_parameters"]},c)
                    demand["requested_battery_power_w"]+=cooling["cooling_electric_power_w"]
                requested_w = demand["requested_battery_power_w"]
                current = requested_w/pack.state["pack_voltage_v"]
                b = c["battery"]
                limited = False
                # Read observed battery temperature/BMS SOC, never ambient or private SOC.
                # Keep the archived non-ID3 chemistry on its previous charge policy.
                charge_limit=regen_charge_limit(c,rows[-1]["battery_temp_min_c"],
                    observer.soc_bms,high_v,
                    mode=phase["mode"] if progressive_regen else "charge",policy=regen_policy)
                max_charge=charge_limit["current_limit_a"]
                if phase.get("stop_when")=="above" and current<0 and max_charge>0:
                    remaining=max(0.,phase["stop_soc_pct"]-observer.soc_bms)
                    expected_charge=min(-current,max_charge)
                    dt=min(dt,max(.05,remaining/100*observer.pack_capacity_ah*3600/expected_charge))
                if (phase.get("stop_when")=="above" and max_charge<=1e-10
                        and rows[-1]["battery_temp_min_c"]<0):
                    raise SimulationLimit("External charging blocked below 0C; cycle is incomplete")
                if cell_resolved:
                    if requested_w>=0 and (
                        observer.soc_bms<=b["minimum_soc_pct"] or low_v<=b["voltage_guard_low_v"]):
                        raise SimulationLimit("Low SOC/voltage guard; requested drive trace stopped")
                    command=pack.step_power(dt,requested_w,phase["ambient_temperature_c"],
                        min_current_a=-max_charge,max_current_a=b["pack_max_discharge_a"])
                    current=command["current_a"]
                    limited=command["power_limited"]
                    if limited and phase["mode"]=="drive" and requested_w<0:
                        rejected_regen_w=max(0,command["actual_power_w"]-requested_w)
                        demand["friction_brake_power_w"]+=rejected_regen_w/max(
                            c["vehicle"]["regen_efficiency"],1e-12)
                    power_control_events.append(dict(cycle_labels,timestamp_s=offset+(elapsed+dt),interval_s=dt,
                        mode=phase["mode"],requested_power_w=requested_w,
                        accepted_target_power_w=command["accepted_power_w"],
                        actual_mean_power_w=command["actual_power_w"],
                        current_a=current,power_limited=int(limited),
                        charge_current_limit_a=max_charge,
                        temperature_soc_factor=charge_limit["temperature_soc_factor"],
                        policy_id=charge_limit["policy_id"],
                        iterations=command["iterations"],power_error_w=command["power_error_w"]))
                elif current < 0:
                    # Apply the same declared limit to the legacy representative solver.
                    chosen = max(current, -max_charge)
                    limited = chosen != current
                    if limited and phase["mode"] == "drive":
                        rejected_regen_w = (chosen-current)*pack.state["pack_voltage_v"]
                        demand["friction_brake_power_w"] += rejected_regen_w / max(
                            c["vehicle"]["regen_efficiency"], 1e-12)
                    current = chosen
                else:
                    if observer.soc_bms <= b["minimum_soc_pct"] or low_v <= b["voltage_guard_low_v"]:
                        raise SimulationLimit("Low SOC/voltage guard; requested drive trace stopped")
                    if current > b["pack_max_discharge_a"]:
                        raise SimulationLimit("Discharge current limit; drive trace is infeasible")
                # Cell-resolved mode applies the same held cooling heat/electric
                # command over this interval; historical presets keep their model.
                if not cell_resolved:
                    pack.step(dt, current, phase["ambient_temperature_c"])
                regen_limit_events.append(dict(charge_limit,**cycle_labels,
                    timestamp_s=offset+(elapsed+dt),interval_s=dt,mode=phase["mode"],
                    high_cell_voltage_v=high_v,actual_pack_current_a=current))
                elapsed += dt
                phase_elapsed += dt
                if lifetime_enabled:
                    pack.record_aging(offset+elapsed,phase["mode"])
                rows.append(observer.observe(
                    pack, offset+elapsed, phase, dt, demand["distance_km"], demand["speed_kph"],
                    requested_w, demand["friction_brake_power_w"], limited))
                capture_cells()
                if phase.get("stop_when")=="above":
                    if phase_elapsed-charge_progress_start[0]>=600:
                        if observer.soc_bms-charge_progress_start[1]<.0001:
                            raise SimulationLimit("Charge target unreachable under current voltage/temperature/power limits")
                        charge_progress_start=(phase_elapsed,observer.soc_bms)
                if cell_resolved:
                    actual_command=pack.last_cooling_command
                    if abs(actual_command["cooling_electric_power_w"]-cooling["cooling_electric_power_w"])>1e-8:
                        raise RuntimeError("Thermal and electrical cooling commands differ")
                    thermal_events.append(dict(cycle_labels,timestamp_s=offset+elapsed,interval_s=dt,mode=phase["mode"],
                        cooling_heat_rejection_w=actual_command["pack_heat_rejection_w"],
                        cooling_electric_power_w=actual_command["cooling_electric_power_w"],
                        cop=actual_command["cop"],
                        parked_baseline_power_w=phase.get("park_power_w",0) if phase["mode"]=="rest" else 0))
                if phase["mode"]=="drive":
                    hard_kind,hard_id=event_counter.observe(acceleration)
                    events.append(dict(cycle_labels,timestamp_s=offset+elapsed,interval_s=dt,phase=phase["name"],
                        speed_kph=demand["speed_kph"],acceleration_mps2=acceleration,
                        driving_event="accelerating" if acceleration>.05 else "braking" if acceleration<-.05
                                      else "stopped" if demand["speed_kph"]<.01 else "cruising",
                        wheel_power_kw=demand["wheel_power_w"]/1000,
                        pack_current_a=rows[-1]["pack_current_a"],
                        friction_brake_power_kw=demand["friction_brake_power_w"]/1000,
                        power_limited=int(limited),hard_event_type=hard_kind,hard_event_id=hard_id))
                truth.extend(private_truth(pack, offset+elapsed))
                if lifetime_enabled and elapsed-last_saved>=900:
                    save_checkpoint("running")
                if c.get("cycling"):
                    if "stop_soc_pct" in phase:
                        span=abs(phase["stop_soc_pct"]-phase_start_soc)
                        moved=(observer.soc_bms-phase_start_soc if phase["stop_when"]=="above"
                               else phase_start_soc-observer.soc_bms)
                        fraction=min(1.,max(0.,moved/max(span,1e-9)))
                    else:
                        fraction=phase_elapsed/phase["duration_s"]
                    percent=int(100*(phase_index+fraction)/len(c["phases"]))
                else:
                    percent = int(100*elapsed/total)
                if percent >= next_progress:
                    progress(f"PROGRESS {percent}% | {phase['name']} | t={elapsed:g}s | SOC={observer.soc_bms:.6f}%")
                    next_progress = (percent//10+1)*10
            reached=target_reached(phase) if "stop_soc_pct" in phase else True
            record_phase("soc_target" if reached and "stop_soc_pct" in phase else
                         "time_limit" if not reached else "duration",reached)
            active_phase=None
            if not reached:
                raise SimulationLimit("SOC target not reached before the phase time limit; cycle is incomplete")
            if lifetime_enabled:
                pack.flush_aging()
                save_checkpoint("running")
        if cycle_context.get("complete_cycle_on_success"):
            drove=any(p["mode"]=="drive" and p["distance_km"]>1e-9 for p in phase_terminations)
            charged=any(p["mode"]=="charge" and p["charge_ah"]>1e-9 for p in phase_terminations)
            if not drove or not charged or not all(p["target_reached"] for p in phase_terminations):
                raise SimulationLimit("Cycle requires actual driving discharge and recharge to its target")
            cycle_finished=True
    except SimulationLimit as exc:
        record_phase("limit",False)
        status, reason = "stopped_at_limit", str(exc)
        progress(f"STOPPED: {reason}")
    except KeyboardInterrupt:
        record_phase("interrupted",False)
        status,reason="interrupted","Interrupted; last accepted physical and BMS state saved"
    except BaseException:
        if lifetime_enabled:
            pack.flush_aging()
            save_checkpoint("failed")
        raise
    if lifetime_enabled:
        pack.flush_aging()
        save_checkpoint(status)
    data_profiles=[p for p in profiles.values() if isinstance(p,DataDriveProfile)]
    event_summary={}
    if data_profiles:
        requested={kind:sum(p.event_summary["requested"][kind] for p in data_profiles) for kind in event_counter.counts}
        planned={kind:sum(p.event_summary["planned"][kind] for p in data_profiles) for kind in event_counter.counts}
        event_summary=dict(requested=requested,planned=planned,actual=dict(event_counter.counts),
            complete=status=="completed",thresholds_mps2=data_profiles[0].event_summary["thresholds_mps2"])
        if c.get("cycling"):
            event_summary.update(count_scope="per_pattern_requested; actual counts cover the computed cycle leg",
                                 partial_or_repeated_profile=True)
        if status=="completed" and not c.get("cycling") and event_counter.counts!=requested:
            raise RuntimeError("Completed drive does not match requested hard-event counts.")
    lifetime={}
    if lifetime_enabled:
        lifetime=dict(battery_id=c["lifetime"]["battery_id"],revision=revision,
            session_count=saved.get("completed_sessions",0)+1,
            total_age_days=(offset+elapsed)/86400,
            total_efc=rows[-1]["cumulative_discharge_ah"]/pack.nominal_pack_ah,
            start_timestamp_s=offset,end_timestamp_s=offset+elapsed,
            repeat_days=c["lifetime"]["repeat_days"],
            completed_cycles=saved.get("completed_cycles",0)+int(cycle_finished),
            last_cycle_id=max(saved.get("last_cycle_id",0),cycle_context.get("cycle_id",0)),
            origin_pack_id=opened["origin_pack_id"],
            history_summary=history_summary())
    return {"config": c, "observations": rows, "private_truth": truth,
            "lifetime":lifetime,"lifetime_history":store.sessions(c["lifetime"]["battery_id"]) if store else [],
            "phase_terminations":phase_terminations,
            "cycle_completed":cycle_finished,
            "soh_estimation":observer.soh_estimator.snapshot() if observer.soh_estimator else None,
            "soh_records":observer.soh_records,
            "aging_extrapolation_flags":sorted(pack.aging.extrapolation_flags) if lifetime_enabled else [],
            "final_checkpoint":state_snapshot() if lifetime_enabled else None,
            "aging_truth":({"capacity_parameter_retention_pct":float(np.mean(pack.capacity_retention)*100),
                            "resistance_multiplier_mean":float(np.mean(pack.resistance_multiplier)),
                            "source":"transferred_Kokam75Ah_NMC_graphite_experimental_model",
                            "rpt_validated":False} if lifetime_enabled else None),
            "status": status, "stop_reason": reason, "duration_s": elapsed,
            "requested_duration_s": total,
            "nominal_cell_capacity_ah": pack.nominal_cell_ah,
            "nominal_pack_capacity_ah": pack.nominal_pack_ah,
            "module_parameters": [
                {key: value for key, value in m.items() if key != "sim"}
                for m in pack.modules],
            "drive_events":events,
            "cell_samples":cell_samples,
            "cell_parameters":getattr(pack,"cell_parameters",[]),
            "cell_variation_provenance":getattr(pack,"variation_provenance",{}),
            "thermal_events":thermal_events,
            "power_control_events":power_control_events,
            "regen_limit_events":regen_limit_events,
            "regen_charge_policy":regen_policy if progressive_regen else None,
            "driving_event_summary":event_summary,
            "driving_provenance":[p.metadata for p in data_profiles],
            "driving_schedule":[dict(phase=c["phases"][i]["name"],**event) for i,p in profiles.items() if isinstance(p,DataDriveProfile) for event in p.schedule],
            "generated_profiles":[dict(name=f"custom_route_{i:02d}.csv",rows=[
                dict(time_s=t,speed_kph=v,grade_pct=g) for t,v,g in p.rows]) for i,p in profiles.items() if p.path is None],
            "profile_paths": [str(p.path) for p in profiles.values() if p.path is not None]}
