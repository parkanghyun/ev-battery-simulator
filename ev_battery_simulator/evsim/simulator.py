"""EV demand, charge limits, real PyBaMM state stepping, and OBD observations."""
from bisect import bisect_right
import numpy as np
import time
from contextlib import ExitStack
from .backend import aging_truth, is_dfn, is_m50t
from .battery import create_pack, SimulationLimit
from .config import validate_config
from .signals import ObservationLayer, private_truth
from .vehicle import DriveProfile, drive_demand
from .route import RouteProfile
from .data_drive import DataDriveProfile,HardEventCounter
from .operating import regen_charge_limit, regen_charge_policy
from .vehicle_calibration import auxiliary_power_for_mode
from .durable_run import DurablePause


def _is_rom_step_rejection(exc):
    from echem.engine import StepRejectedError
    from echem.m50t_rom import ROMDomainError

    cause, reason = exc.__cause__, str(exc)
    if isinstance(cause, ROMDomainError):
        return reason.startswith(("BatchedROM voltage/concentration guard failed in rows",
                                  "BatchedROM originalDFN consistency rejected in rows"))
    return (isinstance(cause, StepRejectedError)
            and reason == "ROM branch voltage/current slopes must be finite and negative")


def _retry_rom_power_step(pack, error, dt, power, ambient, min_current, max_current, *,
                          off_park=False, driving=False, **power_policy):
    """Retry an out-of-domain ROM prediction from the still-accepted state."""
    from .m50t_long_rom import M50TLongROMVehiclePack

    if not isinstance(pack, M50TLongROMVehiclePack) or not _is_rom_step_rejection(error):
        raise error
    inner = pack.inner
    normal_horizon = inner._normal_horizon_s
    last_error = error
    if off_park and dt > 30.:
        try:
            return 30., pack.step_power(30., power, ambient, min_current_a=min_current, max_current_a=max_current)
        except SimulationLimit as rejected:
            if not _is_rom_step_rejection(rejected):
                raise
            last_error = rejected
    # The vehicle already computed speed, distance and power for the drive
    # interval. Rebuild its chart without altering the drive time or demand.
    if off_park:
        retry_intervals = (5., 1., .25, .0625, .015625)
    else:
        retry_intervals = (dt,) if driving else (5., 1.)
    for retry_dt in dict.fromkeys(min(dt, interval) for interval in retry_intervals):
        # Force a new chart for this single substep. All existing material,
        # algebraic, concentration and circuit guards still decide acceptance.
        inner._normal_horizon_s = retry_dt / 2.
        try:
            command = pack.step_power(retry_dt, power, ambient,
                min_current_a=min_current, max_current_a=max_current, **power_policy)
        except SimulationLimit as rejected:
            if not _is_rom_step_rejection(rejected):
                raise
            last_error = rejected
        else:
            return retry_dt, command
        finally:
            inner._normal_horizon_s = normal_horizon
    raise last_error


def _drive_interval(profile, profile_time, profile_duration, vehicle, speed_start, grade_start, dt):
    speed_end, grade_end = profile.at(profile_time + dt, profile_duration)
    demand = drive_demand(vehicle, speed_start, speed_end, (grade_start + grade_end) / 2, dt)
    return demand, (speed_end - speed_start) / 3.6 / dt


def _rom_drive_trials(dt, charge_limit_a, terminal_voltage_v, interval_for):
    """Exhaust the original BMS limit at smaller steps before cutting regen."""
    regen_trials = []
    for divisor in (1, 2, 4, 8):
        candidate_dt = dt / divisor
        demand, acceleration = interval_for(candidate_dt)
        power = demand["requested_battery_power_w"]
        if power < 0. and charge_limit_a > 0.:
            regen_trials.append((candidate_dt, demand, acceleration, power))
        yield candidate_dt, demand, acceleration, power, -charge_limit_a

    for candidate_dt, demand, acceleration, power in regen_trials:
        desired = min(charge_limit_a, -power / terminal_voltage_v)
        for lower in dict.fromkeys(-desired * factor for factor in (.75, .5, .25, .125, 0.)):
            yield candidate_dt, demand, acceleration, power, lower


def _regen_shortfall_reasons(command, charge_limit, rom_retry):
    """Describe the active limits on an accepted, curtailed regen interval."""
    nominal_limit = charge_limit["current_limit_a"]
    reasons = []
    if (rom_retry is not None
            and rom_retry["accepted_charge_current_limit_a"] < nominal_limit-1e-8):
        reasons.append("numerical_retry_reduced_current_cap")
    if command.get("voltage_limited"):
        reasons.append("predictive_cell_voltage_ceiling")
    if abs(command["current_a"]+nominal_limit) <= 1e-8:
        if charge_limit.get("twin_advisory_binding"):
            return [*reasons, "twin_advisory_charge_limit"]
        factors = {
            "bms_temperature_soc_limit": charge_limit["temperature_soc_factor"],
            "bms_soc_limit": charge_limit["soc_guard_factor"],
            "bms_voltage_limit": charge_limit["voltage_guard_factor"],
        }
        minimum = min(factors.values())
        reasons.extend(name for name, value in factors.items()
                       if minimum < 1.-1e-8 and abs(value-minimum) <= 1e-8)
        if minimum >= 1.-1e-8:
            reasons.append("bms_nominal_charge_current_limit")
    return reasons or ["unattributed"]


def _coarse_active_duration(phase, phase_elapsed, profile, profile_time, dt):
    remaining = phase["duration_s"] - phase_elapsed
    if phase["mode"] == "charge":
        return min(60., 2. * dt, remaining) if phase_elapsed >= 30. else dt
    if profile is None or not profile.preserve_time or profile_time < 2.:
        return dt
    index = bisect_right(profile.times, profile_time + 1e-8) - 1
    if not 0 <= index < len(profile.rows)-1:
        return dt
    conditions = getattr(profile, "conditions", {})
    def same(index_other):
        return (profile.rows[index_other][1:] == profile.rows[index][1:]
                and all(values[index_other] == values[index] for values in conditions.values()))
    previous = bisect_right(profile.times, profile_time-2.+1e-8)-1
    if not all(same(i) for i in range(previous, index)):
        return dt
    limit = min(5., remaining)
    end = profile.times[index]
    for i in range(index+1, len(profile.times)):
        if not same(i):
            break
        end = profile.times[i]
        if end >= profile_time+limit:
            break
    return min(limit, end-profile_time)


def _active_step_inside_guards(row, soc, current, max_charge, dt, phase, battery,
                               capacity_ah, temperature_limits, cooling):
    low_temp, high_temp = temperature_limits
    projected_soc = soc-100.*current*dt/(3600.*capacity_ah)
    if phase.get("stop_when") == "above" and projected_soc > phase["stop_soc_pct"]-.3:
        return False
    if phase.get("stop_when") == "below" and projected_soc < phase["stop_soc_pct"]+.3:
        return False
    return (not cooling["cooling_enabled"]
            and row["cell_voltage_min_v"] > battery["voltage_guard_low_v"]+.10
            and row["cell_voltage_max_v"] < battery["voltage_guard_high_v"]-.025
            and row["battery_temp_min_c"] > low_temp+1.
            and row["battery_temp_max_c"] < high_temp-1.
            and projected_soc > battery["minimum_soc_pct"]+.3
            and ((0. <= current <= .8*battery["pack_max_discharge_a"]) if phase["mode"] == "drive"
                 else -max_charge-1e-8 <= current < 0.))


def _try_coarse_active_step(pack, dt, power, ambient, max_charge, battery, voltage_control,
                            row, phase, soc, capacity_ah, config, regen_policy):
    before = pack._snapshot()
    try:
        command = pack.step_power(dt, power, ambient, min_current_a=-max_charge,
                                  max_current_a=battery["pack_max_discharge_a"], **voltage_control)
        current = command["current_a"]
        state = pack.state
        low_temp = state["physical_cell_temperature_min_c"]
        high_temp = state["physical_cell_temperature_max_c"]
        projected_soc = min(100., max(0., soc-100.*current*dt/(3600.*capacity_ah)))
        end_row = dict(cell_voltage_min_v=min(state["group_voltages_v"]),
                       cell_voltage_max_v=max(state["group_voltages_v"]),
                       battery_temp_min_c=low_temp,battery_temp_max_c=high_temp)
        end_limit = regen_charge_limit(config, low_temp, projected_soc, end_row["cell_voltage_max_v"],
                                       mode=phase["mode"], policy=regen_policy,
                                       highest_temperature_c=high_temp)["current_limit_a"]
        binding_charge = (phase["mode"] == "charge" and abs(current+max_charge) <= 1e-8
                          and abs(end_limit-max_charge) <= 1e-6)
        if ((not command["power_limited"] or binding_charge)
                and pack.last_voltage_peak_v < battery["voltage_guard_high_v"]-.025
                and max(abs(low_temp-row["battery_temp_min_c"]),
                        abs(high_temp-row["battery_temp_max_c"])) <= .15
                and _active_step_inside_guards(end_row, projected_soc, current, end_limit, 0.,
                    phase, battery, capacity_ah, regen_policy["temperature_limits_c"], pack.cooling_for_phase(phase))):
            return command
    except SimulationLimit:
        # Give the original interval, current limit, and recovery logic first
        # refusal before changing the real driving or charging schedule.
        pass
    except BaseException:
        pack._restore(before)
        raise
    pack._restore(before)
    return None


def run_simulation(config, progress=print, history_db=None,initial_pack=None,durable=None,*,pack_factory=None,
                   live_drive=None):
    # A cycle owns its pool. Close it on success and on every rejection/error;
    # caller-supplied prepared packs retain caller ownership for short probes.
    with ExitStack() as resources:
        return _run_simulation(config,progress,history_db,initial_pack,resources,durable,pack_factory,live_drive)


def _run_simulation(config,progress,history_db,initial_pack,resources,durable=None,pack_factory=None,live_drive=None):
    timed_study_start = time.monotonic() if durable is not None and pack_factory is not None else None
    live = live_drive is not None
    c = validate_config(config, live_drive=live)
    advisory = c.get("twin_advisory", {})
    b = c["battery"]
    advisory_discharge_limit = advisory.get("discharge_current_limit_a")
    if advisory_discharge_limit is not None:
        b = {**b, "pack_max_discharge_a": min(b["pack_max_discharge_a"], advisory_discharge_limit)}
    lifetime_enabled=c.get("lifetime",{}).get("enabled",False)
    resumed=None
    if live and (durable is not None or history_db is not None or initial_pack is not None or not is_m50t(c)):
        raise ValueError("Live capture requires a fresh M50T pack without a history store")
    if pack_factory is not None and durable is None and not live:
        raise ValueError("An alternate plant requires an isolated study or a live capture")
    if durable is not None:
        if history_db is not None or initial_pack is not None or not is_dfn(c) or not lifetime_enabled:
            raise ValueError("Durable DFN studies own an isolated journal; ordinary history/prepared packs cannot be mixed")
        resumed=durable.load()
        if resumed["status"] in ("completed","stopped_at_limit") and resumed["result"] is not None:
            return {**resumed["result"],**resumed["streams"]}
    runtime=resumed["state"] if resumed and resumed["state"] else {}
    retain_diagnostics=not live and (durable is None or durable.retain_diagnostics)
    compact_rom_power=not live and not retain_diagnostics and pack_factory is not None and is_m50t(c)
    if initial_pack is not None and (not is_dfn(c) or lifetime_enabled or initial_pack.full_config!=c):
        raise ValueError("Prepared state requires the matching nonpersistent DFN configuration; saved battery history must not be replaced")
    store=opened=None
    saved={}
    if lifetime_enabled and durable is None:
        from .history import HistoryStore
        from .backend import history_db_path, history_compatibility
        history_db=history_db_path(c,history_db)
        compatibility=history_compatibility(c)
        store=HistoryStore(history_db)
        opened=store.open_session(c["lifetime"]["battery_id"],compatibility,
            initial_state={"version":1,"uninitialized":True,"elapsed_s":0.})
        saved=opened["snapshot"]
    elif durable is not None:
        saved=durable.initial_state
        opened={"origin_pack_id":durable.origin_pack_id,"revision":0,"session_id":"durable"}
    offset=float(saved.get("elapsed_s",0.))
    profiles = {0: live_drive} if live else {i: (DataDriveProfile(p["data_drive"],c["vehicle"],c["seed"]) if "data_drive" in p else RouteProfile(p["drive_plan"],c["vehicle"]) if "drive_plan" in p else
                   DriveProfile(p["profile_csv"],p.get("profile_time_mode")=="original")) for i, p in enumerate(c["phases"])
                if p["mode"] == "drive"}
    for i,p in profiles.items():
        if p.preserve_time and not c["phases"][i].get("repeat_profile",False) and c["phases"][i]["duration_s"] > p.times[-1]:
            raise ValueError("Original-time replay duration exceeds recorded input trace")
    factory=pack_factory or create_pack
    pack = initial_pack if initial_pack is not None else factory(c, progress, checkpoint=runtime.get("pack",saved.get("pack")))
    adaptive_stats = getattr(pack, "adaptive_step_stats", None)
    adaptive_active = (not live and adaptive_stats is not None and getattr(pack, "adaptive_active", False)
                       and not c["sensors"]["enabled"])
    if adaptive_stats is not None and "adaptive_step_stats" in runtime:
        adaptive_stats.update(runtime["adaptive_step_stats"])
    if initial_pack is None and callable(getattr(pack,"close",None)):
        resources.callback(pack.close)
    dfn_start_time=runtime.get("dfn_start_time",float(pack.state["time_s"]) if is_dfn(c) else None)
    cell_resolved=c["battery"].get("cell_variation_enabled",False)
    cooling_for_phase=getattr(pack,"cooling_for_phase",None)
    read_terminal_voltage=getattr(pack,"_terminal_voltage",None)
    from .signals import M50TObservationLayer
    observer_class=M50TObservationLayer if is_m50t(c) else ObservationLayer
    observer = observer_class(c, pack, checkpoint=runtime.get("observer",saved.get("observer")),
                                origin_pack_id=opened["origin_pack_id"] if opened else None)
    if runtime:
        observer.pack_capacity_ah=runtime["observer_pack_capacity_ah"]
    def observe(*args,**kwargs):
        row=observer.observe(*args,**kwargs,include_series_voltages=retain_diagnostics)
        if not retain_diagnostics:
            observer.soh_records.clear()
        return row
    rows = resumed["streams"]["observations"] if runtime else [observe(pack, offset, c["phases"][0])]
    truth = (resumed["streams"]["private_truth"] if runtime else private_truth(pack, offset)) if retain_diagnostics else []
    if lifetime_enabled and not runtime:
        pack.record_aging(offset,c["phases"][0]["mode"])
    class DiscardList(list):
        def append(self,value):pass
        def extend(self,value):pass
    def diagnostic_stream(key):
        return (resumed["streams"][key] if runtime else []) if retain_diagnostics else DiscardList()
    cell_samples=diagnostic_stream("cell_samples")
    thermal_events=diagnostic_stream("thermal_events")
    power_control_events=(resumed["streams"]["power_control_events"] if runtime else []) if compact_rom_power else diagnostic_stream("power_control_events")
    drive_regen_energy = None
    if compact_rom_power and cell_resolved:
        drive_regen_energy = dict(runtime.get("drive_regen_energy",
            dict(requested_kwh=0., accepted_kwh=0., intervals=0)))
    regen_limit_events=diagnostic_stream("regen_limit_events")
    observer.soh_records=diagnostic_stream("soh_records") if runtime else observer.soh_records
    regen_policy=regen_charge_policy(c)
    progressive_regen=is_m50t(c)
    def capture_cells():
        if cell_resolved and retain_diagnostics:
            cell_samples.append(np.asarray([
                [s["voltage_v"],s["current_a"],s["temperature_c"],s["soc_pct"]]
                for s in pack.state["cells"]],dtype=float))
    if not runtime:capture_cells()
    elapsed = float(runtime.get("elapsed",0.))
    cycle_context=c.get("cycle_context",{})
    cycle_finished=runtime.get("cycle_finished",False)
    phase_terminations=runtime.get("phase_terminations",[])
    active_phase=None
    phase_elapsed=runtime.get("phase_elapsed",0.)
    events=diagnostic_stream("drive_events")
    event_counter=HardEventCounter()
    if runtime:
        event_counter.counts=runtime["event_counts"]
        event_counter.previous=runtime["event_previous"]
    status, reason = "completed", ""
    total = sum(p["duration_s"] for p in c["phases"])
    next_progress = runtime.get("next_progress",0)
    revision=opened["revision"] if opened else 0
    last_saved=0.
    last_saved_wall=time.monotonic()
    accepted_runtime=True
    cursor_phase_index=runtime.get("phase_index",0)
    phase_start_elapsed=runtime.get("phase_start_elapsed",elapsed)
    phase_start_soc=runtime.get("phase_start_soc",observer.soc_bms)
    phase_soc_tolerance=runtime.get("phase_soc_tolerance",.05)
    phase_start_odometer=runtime.get("phase_start_odometer",rows[-1]["odometer_km"])
    phase_start_charge_ah=runtime.get("phase_start_charge_ah",rows[-1]["cumulative_charge_ah"])
    charge_progress_start=tuple(runtime.get("charge_progress_start",(0.,observer.soc_bms)))
    phase_wall_seconds = dict(runtime.get("phase_wall_seconds", {}))
    setup_wall_seconds = float(runtime.get("setup_wall_seconds", 0.))
    phase_clock = None
    if timed_study_start is not None:
        setup_wall_seconds += time.monotonic() - timed_study_start

    def sample_phase_clock(*, close=False):
        nonlocal phase_clock
        if phase_clock is None:
            return
        now = time.monotonic()
        key = str(cursor_phase_index)
        phase_wall_seconds[key] = phase_wall_seconds.get(key, 0.) + (now - phase_clock)
        phase_clock = None if close else now

    def stage_wall_time():
        return dict(setup_seconds=setup_wall_seconds,
            active_phase_seconds=sum(phase_wall_seconds.values()),
            phases=[dict(phase_index=index, phase=phase["name"], mode=phase["mode"],
                         wall_seconds=phase_wall_seconds[str(index)])
                    for index, phase in enumerate(c["phases"]) if str(index) in phase_wall_seconds])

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
            soh_estimation_status=(observer.soh_estimator.snapshot()["soh_estimation_status"]
                if observer.soh_estimator else "unvalidated_initial_prior_no_estimator"),
            driving_distance_km=last["odometer_km"]-rows[0]["odometer_km"])
        if cycle_context:
            summary.update(cycle_id=cycle_context["cycle_id"],
                cycle_stage=last.get("cycle_stage",cycle_context["cycle_stage"]),
                completed_cycles=saved.get("completed_cycles",0)+int(cycle_finished),
                last_cycle_id=max(saved.get("last_cycle_id",0),cycle_context["cycle_id"]))
        return summary
    def durable_streams():
        return dict(observations=rows,private_truth=truth,cell_samples=cell_samples,
            thermal_events=thermal_events,power_control_events=power_control_events,
            regen_limit_events=regen_limit_events,drive_events=events,
            soh_records=observer.soh_records)
    def durable_state():
        snapshot = dict(elapsed=elapsed,pack=pack.checkpoint(),observer=observer.checkpoint(),
            observer_pack_capacity_ah=observer.pack_capacity_ah,dfn_start_time=dfn_start_time,
            phase_index=cursor_phase_index,phase_active=active_phase is not None,
            active_phase=active_phase,phase_elapsed=phase_elapsed,
            phase_start_elapsed=phase_start_elapsed,phase_start_soc=phase_start_soc,
            phase_soc_tolerance=phase_soc_tolerance,phase_start_odometer=phase_start_odometer,
            phase_start_charge_ah=phase_start_charge_ah,charge_progress_start=charge_progress_start,
            phase_terminations=phase_terminations,cycle_finished=cycle_finished,
            event_counts=event_counter.counts,event_previous=event_counter.previous,
            next_progress=next_progress)
        if timed_study_start is not None:
            snapshot.update(phase_wall_seconds=phase_wall_seconds, setup_wall_seconds=setup_wall_seconds)
        if adaptive_stats is not None:
            snapshot["adaptive_step_stats"]=adaptive_stats
        if drive_regen_energy is not None:
            snapshot["drive_regen_energy"]=drive_regen_energy
        return snapshot
    def save_durable(save_status,result=None):
        sample_phase_clock()
        summary=dict(phase_index=cursor_phase_index,phase_elapsed_s=phase_elapsed,
            elapsed_s=elapsed,absolute_time_s=offset+elapsed,rows=len(rows),
            last_observation=rows[-1],cycle_id=cycle_context.get("cycle_id",0),
            cycle_completed=cycle_finished)
        if timed_study_start is not None:
            summary["stage_wall_time"] = stage_wall_time()
        durable.save(durable_state(),durable_streams(),save_status,summary,result=result)
    def save_checkpoint(save_status):
        nonlocal revision,last_saved,last_saved_wall
        if durable is not None:
            save_durable(save_status)
            revision=durable.revision
            last_saved=elapsed
            last_saved_wall=time.monotonic()
            return
        if store is None:
            return
        revision=store.commit_session(c["lifetime"]["battery_id"],revision,state_snapshot(),
            history_summary(),save_status,session_id=opened["session_id"])
        last_saved=elapsed
        last_saved_wall=time.monotonic()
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
    if lifetime_enabled and is_dfn(c) and not runtime:
        save_checkpoint("running")
    next_live_second = 1
    try:
        for phase_index, original_phase in enumerate(c["phases"]):
            if phase_index<cursor_phase_index:
                continue
            continuing=bool(runtime and phase_index==runtime["phase_index"] and runtime["phase_active"])
            cursor_phase_index=phase_index
            if timed_study_start is not None:
                phase_clock = time.monotonic()
            phase=dict(original_phase)
            if continuing:
                phase=dict(runtime["active_phase"])
            cycle_labels=({"cycle_id":cycle_context.get("cycle_id",0),
                "cycle_stage":phase.get("cycle_stage",cycle_context.get("cycle_stage","conditioning"))}
                if c.get("cycling") else {})
            active_phase=phase
            if not continuing:
                phase_start_elapsed=elapsed
                phase_start_soc=observer.soc_bms
            # A small distance cycle must still replenish its actual SOC loss.
            # Keep the maximum .05pp endpoint tolerance while tightening tiny charges.
            if not continuing:
                phase_soc_tolerance=(min(.05,max(1e-6,.1*max(0.,phase.get("stop_soc_pct",0)-phase_start_soc)))
                    if phase.get("stop_when")=="above" else .05)
                phase_start_odometer=rows[-1]["odometer_km"]
                phase_start_charge_ah=rows[-1]["cumulative_charge_ah"]
                charge_progress_start=(0.,observer.soc_bms)
            if cell_resolved and not continuing:
                pack.set_mode(phase["mode"])
            if not continuing:phase_elapsed = 0.0
            if pack_factory is not None and hasattr(pack, "configure_phase"):
                pack.configure_phase(phase, phase_elapsed)
            runtime={}
            while phase_elapsed < phase["duration_s"]-1e-9:
                if durable is not None:
                    interrupted=durable.interruption(rows[-1])
                    if interrupted:
                        raise DurablePause(*interrupted)
                if target_reached(phase):
                    break
                nominal_dt = min(phase.get("sample_period_s",c["sample_period_s"]),
                                 phase["duration_s"]-phase_elapsed)
                if live:
                    nominal_dt = min(nominal_dt, next_live_second - phase_elapsed)
                off_park = phase["mode"] == "rest" and phase["name"] == "depot_off_park"
                park_retry_dt = phase.get("_rom_park_retry_dt_s") if off_park else None
                dt = min(nominal_dt, park_retry_dt) if park_retry_dt is not None else nominal_dt
                profile=None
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
                    if (phase.get("stop_when")=="below" and observer.soc_bms-phase["stop_soc_pct"]<.2
                            and b["pack_max_discharge_a"] > 0):
                        remaining=max(0.,observer.soc_bms-phase["stop_soc_pct"])
                        dt=min(dt,max(.05,remaining/100*observer.pack_capacity_ah*3600/
                                      b["pack_max_discharge_a"]))
                    if isinstance(profile,RouteProfile):
                        dt=min(dt,profile.next_event_after(profile_time)-profile_time)
                # Controller reads virtual sensors/BMS estimate, not private plant SOC.
                low_v, high_v = rows[-1]["cell_voltage_min_v"], rows[-1]["cell_voltage_max_v"]
                demand = {"requested_battery_power_w": auxiliary_power_for_mode(c["vehicle"],phase["mode"]),
                          "distance_km": 0, "speed_kph": 0, "friction_brake_power_w": 0}
                acceleration=0.0
                if phase["mode"]=="rest" and "park_power_w" in phase:
                    demand["requested_battery_power_w"]=phase["park_power_w"]
                if phase["mode"] == "drive":
                    profile = profiles[phase_index]
                    v0, g0 = profile.at(profile_time, profile_duration)
                    conditions=profile.conditions_at(profile_time,profile_duration)
                    phase["ambient_temperature_c"]=conditions.get("ambient_temperature_c",phase["ambient_temperature_c"])
                    vehicle=dict(c["vehicle"])
                    if "auxiliary_power_w" in conditions:
                        vehicle["auxiliary_power_w"]=max(0,conditions["auxiliary_power_w"]+
                            vehicle.get("auxiliary_offset_w",0))
                    demand, acceleration = _drive_interval(profile, profile_time, profile_duration, vehicle, v0, g0, dt)
                elif phase["mode"] == "charge":
                    demand["requested_battery_power_w"] = (
                        -phase["charger_power_kw"]*1000*phase["charger_efficiency"]
                        + auxiliary_power_for_mode(c["vehicle"],"charge"))
                cooling=None
                if cell_resolved:
                    from .operating import cooling_power
                    cooling=(cooling_for_phase(phase) if cooling_for_phase else
                             cooling_power(phase,pack.state,c))
                    demand["requested_battery_power_w"]+=cooling["cooling_electric_power_w"]
                requested_w = demand["requested_battery_power_w"]
                terminal_voltage=read_terminal_voltage() if read_terminal_voltage else pack.state["pack_voltage_v"]
                current = requested_w/terminal_voltage
                limited = False
                # Read observed battery temperature/BMS SOC, never ambient or private SOC.
                # Keep the archived non-ID3 chemistry on its previous charge policy.
                charge_limit=regen_charge_limit(c,rows[-1]["battery_temp_min_c"],
                    observer.soc_bms,high_v,
                    mode=phase["mode"] if progressive_regen else "charge",policy=regen_policy,
                    **({"highest_temperature_c":rows[-1]["battery_temp_max_c"]} if is_m50t(c) else {}))
                max_charge=charge_limit["current_limit_a"]
                if phase["mode"] == "charge" and charge_limit.get("twin_advisory_charge_limit_a") == 0:
                    raise SimulationLimit("Twin advisory blocks external charging")
                if phase.get("stop_when")=="above" and current<0 and max_charge>0:
                    remaining=max(0.,phase["stop_soc_pct"]-observer.soc_bms)
                    expected_charge=min(-current,max_charge)
                    dt=min(dt,max(.05,remaining/100*observer.pack_capacity_ah*3600/expected_charge))
                if (phase.get("stop_when")=="above" and max_charge<=1e-10
                        and rows[-1]["battery_temp_min_c"]<0):
                    raise SimulationLimit("External charging blocked below 0C; cycle is incomplete")
                accepted_runtime=False
                compact_power_event=None
                if cell_resolved:
                    if requested_w>=0 and (
                        observer.soc_bms<=b["minimum_soc_pct"] or low_v<=b["voltage_guard_low_v"]):
                        raise SimulationLimit("Low SOC/voltage guard; requested drive trace stopped")
                    voltage_control=({"voltage_ceiling_v":charge_limit["predictive_voltage_ceiling_v"]}
                        if is_dfn(c) and phase["mode"]=="drive" and charge_limit.get("voltage_constraint_required") else {})
                    if live:
                        # BeamNG sets the trajectory independently. A shortfall is
                        # recorded at the safe pack output without feeding back to the game.
                        voltage_control["allow_discharge_curtailment"] = True
                    capture_drive_power=compact_rom_power and phase["mode"]=="drive"
                    rom_retry=None
                    command=None
                    if (adaptive_active and phase["mode"] in ("drive", "charge")
                            and phase_elapsed >= phase.get("_rom_coarse_retry_after_s", 0.)):
                        coarse_dt = _coarse_active_duration(
                            phase, phase_elapsed, profiles.get(phase_index), profile_time, dt)
                        trial_current = max(current, -max_charge) if phase["mode"] == "charge" else current
                        if coarse_dt > dt+1e-8 and _active_step_inside_guards(
                                rows[-1], observer.soc_bms, trial_current, max_charge, coarse_dt, phase, b,
                                observer.pack_capacity_ah, regen_policy["temperature_limits_c"], cooling):
                            stats = adaptive_stats[phase["mode"]]
                            stats["attempted"] += 1
                            command = _try_coarse_active_step(
                                pack, coarse_dt, requested_w, phase["ambient_temperature_c"], max_charge, b,
                                voltage_control, rows[-1], phase, observer.soc_bms, observer.pack_capacity_ah,
                                c, regen_policy)
                            if command is not None:
                                stats["accepted"] += 1
                                dt=coarse_dt
                                if phase["mode"] == "drive":
                                    demand, acceleration = _drive_interval(
                                        profile, profile_time, profile_duration, vehicle, v0, g0, dt)
                                    demand["requested_battery_power_w"] = requested_w
                            else:
                                stats["fallback"] += 1
                                phase["_rom_coarse_retry_after_s"] = phase_elapsed + coarse_dt
                    try:
                        if command is None:
                            command=pack.step_power(dt,requested_w,phase["ambient_temperature_c"],
                                min_current_a=-max_charge,max_current_a=b["pack_max_discharge_a"],**voltage_control)
                    except SimulationLimit as error:
                        charging = phase["mode"] == "charge" and requested_w < 0.
                        driving = phase["mode"] == "drive"
                        if pack_factory is None or not (charging or off_park or driving):
                            raise
                        if driving:
                            if capture_drive_power:
                                rom_retry=dict(initial_rejection=str(error),
                                    original_interval_s=dt, original_requested_power_w=requested_w)
                            def interval_for(candidate_dt):
                                motion, candidate_accel = _drive_interval(
                                    profile, profile_time, profile_duration, vehicle, v0, g0, candidate_dt)
                                motion["requested_battery_power_w"] += cooling["cooling_electric_power_w"]
                                return motion, candidate_accel

                            for candidate_dt, motion, candidate_accel, candidate_power, lower in _rom_drive_trials(
                                    dt, max_charge, terminal_voltage, interval_for):
                                if candidate_power >= 0. and (observer.soc_bms <= b["minimum_soc_pct"]
                                        or low_v <= b["voltage_guard_low_v"]):
                                    raise SimulationLimit("Low SOC/voltage guard; requested drive trace stopped")
                                try:
                                    accepted_dt, command = _retry_rom_power_step(
                                        pack, error, candidate_dt, candidate_power, phase["ambient_temperature_c"],
                                        lower, b["pack_max_discharge_a"], driving=True, **voltage_control)
                                except SimulationLimit as rejected:
                                    if not _is_rom_step_rejection(rejected):
                                        raise
                                    error = rejected
                                    continue
                                dt, demand, acceleration, requested_w = accepted_dt, motion, candidate_accel, candidate_power
                                if rom_retry is not None:
                                    rom_retry["accepted_charge_current_limit_a"]=max(0.,-lower)
                                break
                            else:
                                raise error
                        else:
                            dt,command=_retry_rom_power_step(pack,error,dt,requested_w,phase["ambient_temperature_c"],
                                -max_charge,b["pack_max_discharge_a"],off_park=off_park)
                        activity = "OFF_PARK" if off_park else phase["mode"].upper()
                        progress(f"ROM_{activity}_RETRY t={offset+elapsed:g}s dt={dt:g}s "
                                 f"current={command['current_a']:.6g}A limited={int(command['power_limited'])}")
                    if off_park and dt < nominal_dt:
                        # Store the next trial interval with the active phase so a
                        # process restart continues the same transient schedule.
                        phase["_rom_park_retry_dt_s"] = 2. * dt
                    elif park_retry_dt is not None:
                        phase.pop("_rom_park_retry_dt_s", None)
                    current=command["current_a"]
                    limited=command["power_limited"]
                    if (not live and is_dfn(c) and phase["mode"]=="drive" and requested_w>0 and limited
                            and command["actual_power_w"]<requested_w-max(100.,.02*requested_w)):
                        raise SimulationLimit("DFN battery power cannot realize the requested drive; unserved distance was not counted")
                    rejected_regen_w=0.
                    if limited and phase["mode"]=="drive" and requested_w<0:
                        rejected_regen_w=max(0.,command["actual_power_w"]-requested_w)
                        demand["friction_brake_power_w"]+=rejected_regen_w/max(
                            c["vehicle"]["regen_efficiency"],1e-12)
                    compact_exception=capture_drive_power and (rom_retry is not None or rejected_regen_w>0.)
                    if retain_diagnostics or compact_exception:
                        power_event=dict(cycle_labels,timestamp_s=offset+(elapsed+dt),interval_s=dt,
                            mode=phase["mode"],requested_power_w=requested_w,
                            accepted_target_power_w=command["accepted_power_w"],
                            actual_mean_power_w=command["actual_power_w"],
                            current_a=current,power_limited=int(limited),
                            charge_current_limit_a=max_charge,
                            temperature_soc_factor=charge_limit["temperature_soc_factor"],
                            policy_id=charge_limit["policy_id"],
                            iterations=command["iterations"],power_error_w=command["power_error_w"],
                            **({"twin_advisory_source": advisory["source"],
                                "discharge_current_limit_a": b["pack_max_discharge_a"]}
                                if advisory_discharge_limit is not None else {}),
                            **({k:command.get(k) for k in ("voltage_limited","voltage_ceiling_v","maximum_sampled_endpoint_cell_voltage_v")}
                               if is_dfn(c) else {}))
                        if compact_exception:
                            compact_power_event=dict(power_event,phase=phase["name"],rom_retry=rom_retry,
                                regen_shortfall_w=rejected_regen_w,
                                regen_shortfall_reasons=(
                                    _regen_shortfall_reasons(command, charge_limit, rom_retry)
                                    if rejected_regen_w>0. else []),
                                friction_brake_power_w=demand["friction_brake_power_w"],
                                bms_soc_guard_factor=charge_limit["soc_guard_factor"])
                        else:
                            power_control_events.append(power_event)
                elif current < 0:
                    # Apply the same declared limit to the legacy representative solver.
                    chosen = max(current, -max_charge)
                    limited = chosen != current
                    if limited and phase["mode"] == "drive":
                        rejected_regen_w = (chosen-current)*terminal_voltage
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
                rows.append(observe(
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
                        parked_baseline_power_w=phase.get("park_power_w",0) if phase["mode"]=="rest" else 0,
                        **({key: actual_command[key] for key in ("twin_advisory_source", "twin_advisory_cooling_setpoint_c",
                                                                "baseline_cooling_setpoint_c", "effective_cooling_setpoint_c")}
                           if "twin_advisory_cooling_setpoint_c" in actual_command else {})))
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
                if retain_diagnostics:
                    truth.extend(private_truth(pack, offset+elapsed))
                if compact_power_event is not None:
                    power_control_events.append(compact_power_event)
                if drive_regen_energy is not None and phase["mode"] == "drive" and requested_w < 0.:
                    drive_regen_energy["requested_kwh"] += -requested_w*dt/3_600_000.
                    drive_regen_energy["accepted_kwh"] += max(0., -command["actual_power_w"])*dt/3_600_000.
                    drive_regen_energy["intervals"] += 1
                accepted_runtime=True
                if live and abs(phase_elapsed - next_live_second) <= 1e-9:
                    live_drive.publish(next_live_second, rows[-1])
                    next_live_second += 1
                if lifetime_enabled and (elapsed-last_saved>=900 or
                        is_dfn(c) and time.monotonic()-last_saved_wall>=(durable.save_interval_s if durable is not None else 10)):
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
            sample_phase_clock(close=True)
            active_phase=None
            cursor_phase_index=phase_index+1
            phase_elapsed=0.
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
    except DurablePause as exc:
        status,reason=exc.args
        progress(f"{status.upper()}: {reason}")
    except SimulationLimit as exc:
        if is_dfn(c) and not accepted_runtime:
            # The DFN adapter rejects a trial atomically. A guard before its
            # next interval can therefore return the already accepted prefix.
            # Never export/count an interval whose plant advanced without a row.
            plant_elapsed=float(pack.state["time_s"])-dfn_start_time
            if not np.isfinite(plant_elapsed) or not np.isclose(plant_elapsed,elapsed,rtol=0,atol=1e-7):
                raise
            accepted_runtime=True
        record_phase("limit",False)
        status, reason = "stopped_at_limit", str(exc)
        progress(f"STOPPED: {reason}")
    except KeyboardInterrupt:
        if is_dfn(c) and not accepted_runtime:
            raise
        if durable is not None:
            status,reason="paused","Interrupted; exact accepted phase and output prefix saved"
        else:
            record_phase("interrupted",False)
            status,reason="interrupted","Interrupted; last accepted physical and BMS state saved"
    except BaseException:
        if lifetime_enabled and (not is_dfn(c) or accepted_runtime):
            pack.flush_aging()
            save_checkpoint("failed")
        raise
    sample_phase_clock(close=True)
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
    result={"config": c, "observations": rows, "private_truth": truth,
            "lifetime":lifetime,"lifetime_history":store.sessions(c["lifetime"]["battery_id"]) if store else [],
            "phase_terminations":phase_terminations,
            "cycle_completed":cycle_finished,
            "soh_estimation":observer.soh_estimator.snapshot() if observer.soh_estimator else None,
            "soh_records":observer.soh_records,
            "aging_extrapolation_flags":sorted(pack.aging.extrapolation_flags) if lifetime_enabled else [],
            "final_checkpoint":state_snapshot() if lifetime_enabled else None,
            "aging_truth":aging_truth(pack,c),
            "dfn_provenance":getattr(pack,"dfn_provenance",{}),
            "dfn_cell_mapping":getattr(pack,"dfn_cell_mapping",[]),
            "dfn_aging_diagnostics":getattr(pack,"aging_diagnostics",{}),
            "state_initialization":getattr(pack,"state_initialization_diagnostics",{
                "method":"saved_DFN_state" if saved.get("pack") else "new_relaxed_cell",
                "future_observations_used":False,"voltage_targets_used":False}),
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
                dict(time_s=t,speed_kph=v,grade_pct=g) for t,v,g in p.rows]) for i,p in profiles.items() if not live and p.path is None],
            "profile_paths": [str(p.path) for p in profiles.values() if p.path is not None]}
    if adaptive_stats is not None:
        result["adaptive_step_stats"]=adaptive_stats
    if drive_regen_energy is not None:
        result["drive_regen_energy"]=drive_regen_energy
    if durable is not None:
        if timed_study_start is not None:
            result["stage_wall_time"] = stage_wall_time()
        omitted=["per_cell_voltage_columns","private_truth","cell_samples",
                 "thermal_events","regen_limit_events","drive_events","soh_records"]
        if not compact_rom_power:
            omitted.append("power_control_events")
        result["diagnostic_retention"]={"full_cell_diagnostics":retain_diagnostics,
            "independent_physical_cell_states_unchanged":True,
            "compact_drive_power_events":compact_rom_power,"omitted_when_compact":omitted}
        result["lifetime"]["revision"]=durable.revision+1
        save_durable(status,result=result)
    return result
