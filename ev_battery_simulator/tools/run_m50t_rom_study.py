"""Run or resume an isolated M50T ROM cycle study. No ordinary history is opened."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from functools import partial
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "ev_battery_electrochemical")]
from evsim.backend import is_m50t
from evsim.config import validate_config
from evsim.data_drive import DataDriveProfile
from evsim.durable_run import DurableRunJournal, DurablePause
from evsim.operating import parking_power_w
from evsim.public_output import TEMPERATURE_CHANNEL, finalize_public_output
from evsim.simulator import run_simulation
from run_cycles import _complete, _conditioning_config, _cycle_config
from tools.run_dfn_study import (StudyLock, accepted_cycles, atomic_json, digest, file_sha,
    load_json, now, publish_combined, source_manifest, validate_archive,
    _archive_files, _checkpoint_from_archive, _combine_rows, _cycle_metrics, _off_rest_config)


SCHEMA="durable_M50T_long_ROM_study_v1"
BACKENDS = ("jax_cpu", "jax_gpu", "casadi")
PERSONAL_TAXI = "m50t_personal_taxi_daily_v1"
PERSONAL_TAXI_DISTANCE_KM = 160.0
PERSONAL_TAXI_OPERATION_S = 8 * 3600
PERSONAL_TAXI_CHARGE_CAP_S = 2 * 3600
PERSONAL_TAXI_DAY_S = 24 * 3600


def personal_taxi_config(base, cycles, *, battery_id=None):
    """Apply the existing personal-taxi workload to the M50T vehicle."""
    config = deepcopy(base)
    if not is_m50t(config):
        raise ValueError("Personal taxi ROM requires a base M50T configuration")
    config.pop("cycle_context", None)
    config.update(scenario_id=PERSONAL_TAXI, sample_period_s=1)
    config["battery"].update(initial_soc_pct=80, charge_target_soc_pct=80,
        minimum_soc_pct=20, initial_temperature_c=20)
    config["sensors"]["enabled"] = False
    config["lifetime"] = dict(enabled=True, repeat_days=1,
        battery_id=battery_id or config.get("lifetime", {}).get("battery_id", "M50T-PERSONAL-TAXI-001"))
    config["cycling"] = dict(cycle_count=cycles, discharge_stop_mode="distance",
        upper_soc_pct=80, lower_soc_pct=20, post_charge_rest_s=0,
        max_stage_duration_s=PERSONAL_TAXI_DAY_S)
    block_count = 4
    specification = dict(mode="urban", distance_km=PERSONAL_TAXI_DISTANCE_KM / block_count,
        max_speed_kph=50, hard_acceleration_count=0, hard_braking_count=0)
    route = DataDriveProfile(specification, config["vehicle"], config["seed"])
    wait_s = PERSONAL_TAXI_OPERATION_S / block_count - route.duration_s
    if wait_s < -1e-6 or 1e-6 < wait_s < 1:
        raise ValueError("The prescribed drive and powered waits do not fit the eight-hour day")
    phases = []
    for block in range(1, block_count + 1):
        phases.append(dict(name=f"personal_drive_{block:02d}", mode="drive", duration_s=route.duration_s,
            ambient_temperature_c=20, data_drive=specification.copy(), sample_period_s=1,
            cycle_stage="discharge"))
        if wait_s >= 1:
            phases.append(dict(name=f"personal_powered_wait_{block:02d}", mode="rest", duration_s=wait_s,
                ambient_temperature_c=20, park_power_w=400, sample_period_s=30,
                cycle_stage="rest_after_discharge"))
    phases.append(dict(name="personal_dc_charge", mode="charge", duration_s=PERSONAL_TAXI_CHARGE_CAP_S,
        ambient_temperature_c=20, charger_type="DC", charger_power_kw=50,
        charger_efficiency=.96, sample_period_s=30, stop_soc_pct=80, stop_when="above",
        cycle_stage="charge"))
    config["phases"] = phases
    return validate_config(config)


def _personal_schedule(config):
    if config["scenario_id"] != PERSONAL_TAXI:
        return None
    operation, charge = config["phases"][:-1], config["phases"][-1]
    drive = [phase for phase in operation if phase["mode"] == "drive"]
    if (len(drive) != 4 or any("data_drive" not in phase or phase.get("repeat_profile") for phase in drive)
            or any(phase["mode"] not in ("drive", "rest") for phase in operation)
            or not math.isclose(sum(phase["data_drive"]["distance_km"] for phase in drive),
                PERSONAL_TAXI_DISTANCE_KM, rel_tol=0, abs_tol=1e-9)
            or not math.isclose(sum(phase["duration_s"] for phase in operation),
                PERSONAL_TAXI_OPERATION_S, rel_tol=0, abs_tol=1e-6)
            or charge["mode"] != "charge" or charge["duration_s"] != PERSONAL_TAXI_CHARGE_CAP_S
            or charge.get("stop_soc_pct") != 80 or charge.get("stop_when") != "above"
            or config["battery"]["minimum_soc_pct"] != 20):
        raise ValueError("Saved personal taxi protocol differs from the distance, time or SOC requirements")
    return dict(profile=PERSONAL_TAXI, expected_distance_km=PERSONAL_TAXI_DISTANCE_KM,
        distance_tolerance_km=.001, operating_duration_s=PERSONAL_TAXI_OPERATION_S,
        charge_duration_cap_s=PERSONAL_TAXI_CHARGE_CAP_S, cycle_duration_s=PERSONAL_TAXI_DAY_S,
        off_park_power_w=parking_power_w(config), park_sample_period_s=300)


def _personal_day_tail(operation, config, schedule):
    charge_name = config["phases"][-1]["name"]
    charge = [phase for phase in operation.get("phase_terminations", []) if phase.get("phase") == charge_name]
    if len(charge) != 1 or charge[0].get("target_reached") is not True:
        raise ValueError("The taxi charge did not reach its recorded SOC target")
    actual_charge = float(charge[0]["duration_s"])
    actual_total = float(operation["duration_s"])
    active_seconds = actual_total - actual_charge
    rows = operation["observations"]
    distance = float(rows[-1]["odometer_km"]) - float(rows[0]["odometer_km"])
    if not math.isclose(distance, schedule["expected_distance_km"], rel_tol=0,
                        abs_tol=schedule["distance_tolerance_km"]):
        raise ValueError(f"Accepted taxi distance was {distance:.6f} km; expected 160 km")
    if not (0 < actual_charge <= schedule["charge_duration_cap_s"] + 1e-6
            and math.isclose(active_seconds, schedule["operating_duration_s"], rel_tol=0, abs_tol=1e-6)):
        raise ValueError("The taxi operation or charge fell outside the fixed day schedule")
    off_park_s = schedule["cycle_duration_s"] - actual_total
    return dict(operation_s=active_seconds, charge_s=actual_charge, off_park_s=off_park_s)


def _finish_personal_day(operation, off_park, index, timing, schedule):
    start = operation["observations"][0]
    boundary = operation["observations"][-1]
    rest_start, finish = off_park["observations"][0], off_park["observations"][-1]
    if (not math.isclose(float(off_park["duration_s"]), timing["off_park_s"], rel_tol=0, abs_tol=1e-6)
            or not math.isclose(float(rest_start["timestamp_s"]), float(boundary["timestamp_s"]), rel_tol=0, abs_tol=1e-9)
            or not math.isclose(float(finish["timestamp_s"]) - float(start["timestamp_s"]),
                schedule["cycle_duration_s"], rel_tol=0, abs_tol=1e-6)
            or float(rest_start["odometer_km"]) != float(boundary["odometer_km"])
            or float(finish["odometer_km"]) != float(boundary["odometer_km"])):
        raise ValueError("Accepted off-park rows do not close the same 24-hour taxi day")
    checkpoint = dict(off_park["final_checkpoint"])
    if checkpoint["completed_cycles"] != index - 1:
        raise ValueError("Checkpoint cycle count advanced before the full taxi day finished")
    checkpoint["completed_cycles"] = index
    lifetime = dict(off_park["lifetime"], completed_cycles=index)
    if "history_summary" in lifetime:
        lifetime["history_summary"] = dict(lifetime["history_summary"], completed_cycles=index)
    return dict(off_park, final_checkpoint=checkpoint, lifetime=lifetime, cycle_completed=True)


def frozen_sources(config,backend):
    manifest=source_manifest(config)
    manifest["files"][Path(__file__).relative_to(ROOT.parent).as_posix()]=file_sha(Path(__file__))
    for name in ("run_cycles.py","tools/run_dfn_study.py"):
        manifest["files"][(ROOT/name).relative_to(ROOT.parent).as_posix()]=file_sha(ROOT/name)
    engine = ROOT.parent / "ev_battery_electrochemical"
    for name in ("m50t_parallel/source/cohort.json", "m50t_parallel/source/cohort_provenance.json",
                 "m50t_cycling/cycling_loss_table.json", "m50t_calendar/calendar_loss_table.json"):
        path = engine / "datasets" / name
        manifest["files"][path.relative_to(ROOT.parent).as_posix()] = file_sha(path)
    if backend in ("jax_cpu", "jax_gpu"):
        for name in ("jax","jaxlib"):manifest["versions"][name]=importlib.metadata.version(name)
    if backend == "jax_gpu":
        for name in ("jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt"):
            try:
                manifest["versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
    return manifest


def _cycle_wall_time(results):
    setup_seconds = 0.
    phases = []
    by_activity = {}
    for result in results:
        timing = result.get("stage_wall_time")
        if timing is None:
            return None
        setup_seconds += timing["setup_seconds"]
        for phase in timing["phases"]:
            name = phase["phase"]
            activity = phase["mode"]
            if name == "depot_off_park":
                activity = "off_park"
            elif name.startswith("personal_powered_wait_"):
                activity = "powered_wait"
            phases.append(dict(phase, activity=activity))
            by_activity[activity] = by_activity.get(activity, 0.) + phase["wall_seconds"]
    active_seconds = sum(by_activity.values())
    return dict(setup_seconds=setup_seconds, active_phase_seconds=active_seconds,
        measured_seconds=setup_seconds + active_seconds, by_activity_seconds=by_activity, phases=phases)


def archive(output,index,result,manifest,*,off_park=None,timing=None):
    stage=output/"private/working"/f"rom_{index:06d}_{uuid.uuid4().hex}"
    target=output/"segments"/f"cycle_{index:06d}"
    team=stage/"team_data";team.mkdir(parents=True);(stage/"private").mkdir()
    results = [result] if off_park is None else [result, off_park]
    last = results[-1]
    fields=("timestamp_s","cycle_id","pack_voltage_v","pack_current_a",TEMPERATURE_CHANNEL)
    with (team/"obd_timeseries.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in _combine_rows(results):writer.writerow({key:row[key] for key in fields})
    metrics=_cycle_metrics(results)
    soh_status = last["lifetime"].get("history_summary", {}).get("soh_estimation_status")
    if soh_status == "unvalidated_initial_prior_no_estimator":
        metrics.update(bms_soh_status=soh_status, bms_soh_estimate_valid=False)
    if timing is not None:
        metrics["personal_taxi_timing"] = timing
    wall_time = _cycle_wall_time(results)
    if wall_time is not None:
        metrics["wall_time"] = wall_time
    if "drive_regen_energy" in result:
        metrics["drive_regen_energy"] = result["drive_regen_energy"]
    if result.get("diagnostic_retention", {}).get("compact_drive_power_events"):
        events = result["power_control_events"]
        event_file = "private/drive_power_exceptions.json"
        atomic_json(stage/event_file, events)
        reason_groups = {}
        for event in events:
            if event["regen_shortfall_w"] <= 0.:
                continue
            reason = "+".join(event.get("regen_shortfall_reasons") or ["unattributed"])
            bucket = reason_groups.setdefault(reason, dict(intervals=0, shortfall_kwh=0.))
            bucket["intervals"] += 1
            bucket["shortfall_kwh"] += event["regen_shortfall_w"] * event["interval_s"] / 3_600_000.
        metrics["drive_power_exceptions"] = dict(
            archive_relative_path=event_file,
            retained_intervals=len(events),
            rom_retry_intervals=sum(event["rom_retry"] is not None for event in events),
            regen_curtailed_intervals=sum(event["regen_shortfall_w"] > 0. for event in events),
            regen_shortfall_kwh=sum(event["regen_shortfall_w"] * event["interval_s"]
                                    for event in events) / 3_600_000.,
            by_regen_shortfall_reason=reason_groups)
    meta=dict(status="completed",study_id=manifest["study_id"],origin_pack_id=manifest["origin_pack_id"],
        observation_rows=metrics["observation_rows"],columns=len(fields),
        lifetime=dict(last["lifetime"],battery_id=manifest["battery_id"]),cycle_metrics=metrics,
        cycle_protocol=dict(experiment_cycle_index=index,cycle_id=index,completed_cycles=1,
            preparation_counted_as_cycle=False,cycle_is_not_efc=True),
        physics_resolution="state-preserving M50T ROM representatives, not independently integrated DFN cells",
        dfn_provenance=last["dfn_provenance"],real_vehicle_lifetime_validated=False,
        actual_preprocessor_execution_verified=False)
    atomic_json(stage/"manifest.json",meta);atomic_json(team/"metadata.json",meta)
    finalize_public_output(stage,vehicle_id=manifest["battery_id"])
    with gzip.open(stage/"private/final_checkpoint.json.gz","wt",encoding="utf-8",compresslevel=4) as f:
        json.dump(last["final_checkpoint"],f,allow_nan=False,separators=(",",":"))
    for path in stage.rglob("*"):
        if path.is_file():
            with path.open("rb+") as f:os.fsync(f.fileno())
    atomic_json(stage/"segment.json",dict(finalized=True,status="completed",cycle_id=index,
        experiment_cycle_index=index,completed_utc=now(),metrics=metrics,origin_pack_id=manifest["origin_pack_id"],
        files=_archive_files(stage)))
    target.parent.mkdir(exist_ok=True);stage.rename(target)
    return validate_archive(target,index)


def study(output,config_path=None,cycles=None,backend=None,*,resume=False,pause_after_seconds=None,
          personal_taxi=False):
    output=Path(output).resolve()
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"Unsupported ROM backend: {backend}")
    manifest_path = output / "manifest.json"
    if backend == "jax_gpu" and not manifest_path.is_file():
        from echem.m50t_rom_array_backend import require_jax_gpu
        require_jax_gpu()
    with StudyLock(output/"private/study_worker.lock"):
        if manifest_path.is_file():
            m=load_json(manifest_path)
            if m.get("schema")!=SCHEMA:raise ValueError("This folder belongs to a different study")
            config=validate_config(load_json(output/"config.json"))
            if (config_path is not None or cycles is not None or backend is not None or personal_taxi
                    or digest(config)!=m["config_sha256"] or frozen_sources(config,m["backend"])!=m["source_manifest"]):
                raise ValueError("Resume uses only the unchanged saved settings and sources")
            if _personal_schedule(config) != m.get("schedule"):
                raise ValueError("Resume uses the unchanged saved taxi schedule")
        else:
            if resume or (config_path is None and not personal_taxi) or type(cycles) is not int or not 1<=cycles<=1000:
                raise ValueError("New study requires --config or --personal-taxi, and a total --cycles between 1 and 1000")
            if any(p.name!="private" for p in output.iterdir()) or any(
                    p.name!="study_worker.lock" for p in (output/"private").iterdir()):
                raise ValueError("Use a fresh output folder for the ROM study")
            config = load_json(config_path or ROOT / "configs/m50t_cycles.json")
            if personal_taxi:
                config = personal_taxi_config(config, cycles,
                    battery_id="M50T-PERSONAL-TAXI-001" if config_path is None else None)
            else:
                config = validate_config(config)
            if (not is_m50t(config) or not config.get("lifetime",{}).get("enabled")
                    or not config.get("cycling")
                    or not {"drive","charge"}.issubset(p["mode"] for p in config["phases"])):
                raise ValueError("Study needs the M50T cycling configuration with driving, charging and measured aging")
            backend=backend or "jax_cpu"
            config["cycling"]["cycle_count"]=cycles
            m=dict(schema=SCHEMA,study_id=output.name,target_cycles=cycles,battery_id=config["lifetime"]["battery_id"],
                origin_pack_id="m50t_rom_"+uuid.uuid4().hex,config_sha256=digest(config),backend=backend,
                source_manifest=frozen_sources(config,backend),ordinary_user_history_opened=False)
            schedule = _personal_schedule(config)
            if schedule is not None:
                m["schedule"] = schedule
            atomic_json(output/"config.json",config);atomic_json(manifest_path,m)
        schedule = m.get("schedule")
        from evsim.m50t_long_rom import M50TLongROMVehiclePack
        factory=partial(M50TLongROMVehiclePack,backend=m["backend"])
        records=accepted_cycles(output)
        if len(records)>m["target_cycles"] or any(r["origin_pack_id"]!=m["origin_pack_id"] for r in records):
            raise ValueError("Saved archive count or study lineage differs")
        if backend is None and m["backend"] == "jax_gpu" and len(records) < m["target_cycles"]:
            from echem.m50t_rom_array_backend import require_jax_gpu
            require_jax_gpu()
        control=output/"control";control.mkdir(exist_ok=True)
        pause=control/"pause.request"
        prior=load_json(output/"worker_status.json") if (output/"worker_status.json").is_file() else {}
        if len(records)<m["target_cycles"] and (pause.exists() or prior.get("status")=="paused") and not resume:
            raise ValueError("Use --resume to continue this paused study")
        if resume and pause.exists():pause.unlink()
        began=time.monotonic()
        active_progress = None
        def status(state,index,reason="",stage=None):
            atomic_json(output/"worker_status.json",dict(status=state,active_cycle=index,reason=reason,
                active_stage=stage,stage_progress=active_progress,completed_cycles=len(records),
                target_cycles=m["target_cycles"],updated_utc=now()))
        def stop_check(row):
            if pause_after_seconds is not None and time.monotonic()-began>=pause_after_seconds:
                return dict(status="paused",reason="Requested run window ended")
            if shutil.disk_usage(output).free<4*1024**3:
                return dict(status="paused",reason="Less than 4 GiB free for saved states")
            return None
        def segment(cfg,index,initial,stage=None):
            nonlocal active_progress
            active_progress = None
            status("running",index,stage=stage)
            def on_checkpoint(info):
                nonlocal active_progress
                if "stage_wall_time" in info:
                    active_progress = dict(phase_index=info["phase_index"],
                        phase_elapsed_s=info["phase_elapsed_s"], simulated_stage_seconds=info["elapsed_s"],
                        stage_wall_time=info["stage_wall_time"])
                    status("running",index,stage=stage)
            suffix = "" if stage is None else "_" + stage
            journal=DurableRunJournal(output/"private/runtime"/f"cycle_{index:06d}{suffix}.sqlite3",validate_config(cfg),
                source_manifest=m["source_manifest"],initial_state=initial,origin_pack_id=m["origin_pack_id"],
                pause_path=pause,save_interval_s=10,retain_diagnostics=False,stop_check=stop_check,
                on_checkpoint=on_checkpoint)
            if journal.info()["status"]=="failed":raise ValueError("Saved cycle failed; inspect it before restarting")
            return run_simulation(cfg,durable=journal,pack_factory=factory)
        def stop_result(state,reason,stage=None):
            status(state,index,reason,stage=stage)
            return publish_combined(output,records,m,state,reason)
        handlers={}
        def stop(signum,frame):pause.write_text(f"signal_{signum}\n",encoding="utf-8")
        for signum in (signal.SIGINT,signal.SIGTERM):handlers[signum]=signal.signal(signum,stop)
        index=len(records)+1
        try:
            initial=_checkpoint_from_archive(output,len(records)) if records else None
            if not records:
                prep=_conditioning_config(config,config["battery"]["initial_soc_pct"])
                if prep:
                    result=segment(prep,0,None)
                    if not _complete(result,prep):
                        status(result["status"],0,result["stop_reason"])
                        return publish_combined(output,records,m,result["status"],result["stop_reason"])
                    initial=result["final_checkpoint"]
            while len(records)<m["target_cycles"]:
                index=len(records)+1
                if frozen_sources(config,m["backend"])!=m["source_manifest"]:raise ValueError("Frozen sources changed")
                guard = stop_check({})
                if pause.exists() or guard:
                    raise DurablePause(guard["reason"] if guard else "Saved before the next cycle")
                cfg=_cycle_config(config,index)
                if schedule is not None:
                    cfg["cycle_context"]["complete_cycle_on_success"] = False
                result=segment(cfg,index,initial,"operation" if schedule is not None else None)
                rows=result["observations"]
                actual_discharge=any(b.get("mode")=="drive" and b["cumulative_discharge_ah"]>a["cumulative_discharge_ah"]
                    for a,b in zip(rows,rows[1:]))
                external_charge=any(b.get("mode")=="charge" and b["cumulative_charge_ah"]>a["cumulative_charge_ah"]
                    for a,b in zip(rows,rows[1:]))
                if (not _complete(result,cfg) or not (actual_discharge and external_charge)
                        or (schedule is None and not result.get("cycle_completed",False))):
                    state=result["status"] if result["status"]!="completed" else "incomplete"
                    reason=result.get("stop_reason") or "Required cycle endpoint was not reached"
                    return stop_result(state,reason,"operation" if schedule is not None else None)
                off_park = timing = None
                if schedule is not None:
                    try:
                        timing = _personal_day_tail(result,cfg,schedule)
                    except ValueError as error:
                        return stop_result("incomplete",str(error),"operation")
                    guard = stop_check({})
                    if pause.exists() or guard:
                        reason = guard["reason"] if guard else "Saved after charging before off-park"
                        return stop_result("paused",reason,"offpark")
                    off_cfg = _off_rest_config(config,timing["off_park_s"],index,schedule)
                    off_park = segment(off_cfg,index,result["final_checkpoint"],"offpark")
                    if not _complete(off_park,off_cfg):
                        state = off_park["status"] if off_park["status"] != "completed" else "incomplete"
                        return stop_result(state,off_park.get("stop_reason") or "Off-park did not finish","offpark")
                    try:
                        off_park = _finish_personal_day(result,off_park,index,timing,schedule)
                    except ValueError as error:
                        return stop_result("incomplete",str(error),"offpark")
                records.append(archive(output,index,result,m,off_park=off_park,timing=timing))
                initial=(off_park or result)["final_checkpoint"]
                active_progress = None
                status("running",index+1)
            status("completed",None)
            return publish_combined(output,records,m,"completed")
        except DurablePause as error:
            status("paused",index,str(error));return publish_combined(output,records,m,"paused",str(error))
        except BaseException as error:
            status("failed",index,str(error));raise
        finally:
            for key,handler in handlers.items():signal.signal(key,handler)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True);p.add_argument("--config")
    p.add_argument("--cycles",type=int);p.add_argument("--backend",choices=BACKENDS)
    p.add_argument("--personal-taxi",action="store_true",help="Run the 160 km daily M50T personal taxi schedule")
    p.add_argument("--resume",action="store_true");p.add_argument("--status",action="store_true")
    p.add_argument("--pause-after-seconds",type=float)
    a=p.parse_args()
    if a.status:
        path=Path(a.output)/"worker_status.json"
        print(json.dumps(load_json(path) if path.is_file() else {"status":"not_started"},ensure_ascii=False))
    else:
        result=study(a.output,a.config,a.cycles,a.backend,resume=a.resume,pause_after_seconds=a.pause_after_seconds,
            personal_taxi=a.personal_taxi)
        print(json.dumps(dict(status=result["status"],cycle_protocol=result["cycle_protocol"]),ensure_ascii=False))
        return 0 if result["status"] in ("completed","paused") else 1


if __name__=="__main__":raise SystemExit(main())
