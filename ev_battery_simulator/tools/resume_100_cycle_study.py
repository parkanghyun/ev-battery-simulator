"""Recover one saved validation pack, then compute 100 additional full cycles.

The old interrupted experiment remains untouched. Its SQLite checkpoint is
copied transactionally, charged/relaxed to the protocol start, and continued.
Physical cycle IDs are retained (typically2..101), while study indices1..100
count only complete new deep cycles. Default drive cadence is the original1s.
An explicit experimental cruise option must cite its numerical benchmark.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import pybamm

from evsim.history import HistoryStore
from evsim.operating import parking_power_w
from evsim.simulator import run_simulation as original_simulation
from run_cycles import _complete, _conditioning_config, _cycle_config
from tools.experimental_cruise_simulator import run_simulation as cruise_simulation
from tools.validate_100_cycles import (BATTERY_ID, FREE_RESERVE, archive_segment,
                                       calibration_hashes, csv_write, experiment_config,
                                       json_write)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def snapshot_sha(snapshot):
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def decompress_sha(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def repack_gzip(path):
    """Losslessly recompress only this new study's archive, then verify CRC/SHA."""
    before = path.stat().st_size
    temporary = path.with_name(path.name + ".repack.tmp")
    h = hashlib.sha256()
    with gzip.open(path, "rb") as source, temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw, mtime=0) as dest:
            for block in iter(lambda: source.read(1024*1024), b""):
                h.update(block)
                dest.write(block)
    expected = h.hexdigest()
    if decompress_sha(temporary) != expected:
        raise RuntimeError(f"Lossless gzip validation failed: {path}")
    temporary.replace(path)
    return dict(compressed_bytes_before=before, compressed_bytes_after=path.stat().st_size,
                decompressed_sha256=expected, gzip_crc_checked=True, compresslevel=6)


def interval_statistics(result):
    by_mode = {}
    for row in result["observations"][1:]:
        stats = by_mode.setdefault(row["mode"], dict(rows=0, min_s=float("inf"), max_s=0.,
                                                     sum_s=0., above_1s_rows=0))
        dt = float(row["interval_s"])
        stats["rows"] += 1
        stats["min_s"] = min(stats["min_s"], dt)
        stats["max_s"] = max(stats["max_s"], dt)
        stats["sum_s"] += dt
        stats["above_1s_rows"] += int(dt > 1+1e-8)
    return by_mode


def state_config(output, args):
    config, payload = experiment_config()
    source_files = sorted((ROOT / "evsim").glob("*.py")) + [
        ROOT / "run_cycles.py", ROOT / "tools/validate_100_cycles.py", Path(__file__)]
    benchmark = None
    if args.steady_step > 1:
        source_files.append(ROOT / "tools/experimental_cruise_simulator.py")
        benchmark_path = Path(args.benchmark).resolve()
        report = json.loads(benchmark_path.read_text(encoding="utf-8"))
        if report.get("accepted_transition_window_s") != args.transition_window:
            raise RuntimeError("Requested experimental transition window has not passed its declared benchmark")
        accepted = next((x for x in report["attempts"] if x["transition_window_s"] == args.transition_window
                         and x.get("accepted")), None)
        if accepted is None:
            raise RuntimeError("No accepted numerical candidate in benchmark")
        expected_sources = report["declared_policy"]["source_sha256"]
        experimental_expected = expected_sources.get("tools\\experimental_cruise_simulator.py")
        if sha(ROOT / "tools/experimental_cruise_simulator.py") != experimental_expected:
            raise RuntimeError("Experimental simulator differs from benchmarked source")
        benchmark = dict(path=str(benchmark_path), sha256=sha(benchmark_path),
                         transition_window_s=args.transition_window,
                         short_test_accepted=True, long_term_accuracy_validated=False)
    protocol = dict(schema_version=1, config=config, original_web_payload=payload,
        drive_policy=dict(steady_step_max_s=args.steady_step,
            transition_window_s=args.transition_window if args.steady_step>1 else None,
            ramps_max_s=1, output_sampling="variable intervals, governed by interval_s; not a 1Hz series",
            experiment_only=True, benchmark=benchmark),
        compression=dict(level=6, verification="gzip CRC and decompressed SHA256 on every archive"),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_files},
        calibration_sha256=calibration_hashes())
    signature = snapshot_sha(protocol)
    config_path = output / "experiment_config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old["signature"] != signature:
            raise RuntimeError("Resume refused: study code/config/calibration/numerical policy changed")
    else:
        json_write(config_path, dict(signature=signature,
            created_at=datetime.now(timezone.utc).isoformat(), request=payload, **protocol))
    return config, protocol, signature


def recover(output, source, config):
    meta_path = output / "recovery.json"
    db = output / "private/validation_history.sqlite3"
    if meta_path.exists():
        return db, json.loads(meta_path.read_text(encoding="utf-8"))
    if db.exists():
        raise RuntimeError("Uncatalogued recovery DB exists; inspect before continuing")
    source_db = source / "private/validation_history.sqlite3"
    if not source_db.is_file():
        raise RuntimeError("Original private validation database not found")
    source_store = HistoryStore(source_db)
    before = source_store.get_battery(BATTERY_ID)
    old_snapshot = before["snapshot"]
    with sqlite3.connect(str(source_db)) as old, sqlite3.connect(str(db)) as new:
        old.backup(new)
    copied = HistoryStore(db).get_battery(BATTERY_ID)
    if snapshot_sha(copied["snapshot"]) != snapshot_sha(old_snapshot):
        raise RuntimeError("SQLite backup changed the physical/BMS checkpoint")
    if source_store.get_battery(BATTERY_ID)["revision"] != before["revision"]:
        raise RuntimeError("Original validation is still being mutated; no concurrent studies allowed")
    initial = old_snapshot["observer"]["counters"]
    recovery = dict(source_output=str(source), source_db=str(source_db),
        source_checkpoint_sha256=snapshot_sha(old_snapshot),
        origin_pack_id=before["origin_pack_id"], battery_id=BATTERY_ID,
        copied_revision=before["revision"], source_elapsed_s=old_snapshot["elapsed_s"],
        source_completed_cycles=old_snapshot.get("completed_cycles",0),
        source_last_cycle_id=old_snapshot.get("last_cycle_id",0),
        first_full_cycle_id=max(old_snapshot.get("last_cycle_id",0),old_snapshot.get("completed_cycles",0))+1,
        source_counters=initial,
        source_total_efc=initial["discharge_ah"]/(config["battery"]["parallel_cells"]*78),
        source_bms_soc_pct=old_snapshot["observer"]["soc_bms"],
        interrupted_partial_cycle_excluded_from_study_count=True,
        source_raw_partial_trace_available=False,
        same_saved_pack_continued=True, source_output_modified=False,
        note="The previous partial cycle's physical state/counters remain inherited; no reset or fabricated raw trace. Preparation cycle0 and all inherited usage are excluded from the new100-cycle count.")
    json_write(output / "private/recovered_initial_checkpoint.json", old_snapshot)
    json_write(meta_path, recovery)
    return db, recovery


def segments(output):
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((output / "segments").glob("cycle_*/segment.json"))]


def progress_write(output, rows, recovery, protocol, signature, target, status, reason=""):
    study = [x for x in rows if x.get("experiment_cycle_index",0)>0 and x["status"]=="completed"]
    baseline = next((x["baseline_efc"] for x in rows if x.get("baseline_efc") is not None), None)
    latest = rows[-1] if rows else None
    first = next((x for x in rows if x.get("experiment_cycle_index",0)==1), None)
    manifest = dict(schema_version=1, experiment="recovered_one_pack_100_full_deep_cycles",
        status=status, reason=reason, updated_at=datetime.now(timezone.utc).isoformat(),
        target_cycles=target, completed_cycles=len(study), battery_id=BATTERY_ID,
        origin_pack_id=recovery["origin_pack_id"], config_sha256=signature,
        python_version=sys.version, pybamm_version=pybamm.__version__, sensor_noise_enabled=False,
        drive_policy=protocol["drive_policy"], compression=protocol["compression"], recovery=recovery,
        baseline_efc=baseline,
        total_efc=latest["total_efc"] if latest else recovery["source_total_efc"],
        study_efc=(latest["total_efc"]-baseline) if latest and baseline is not None else None,
        study_efc_scope="From recovered checkpoint; includes preparation usage. Preparation and inherited partial cycle are not counted as completed study cycles.",
        total_simulation_days=latest["end_timestamp_s"]/86400 if latest else recovery["source_elapsed_s"]/86400,
        study_duration_days=(latest["end_timestamp_s"]-first["start_timestamp_s"])/86400 if latest and first else None,
        first_study_cycle_id=recovery["first_full_cycle_id"],
        last_attempted_physical_cycle_id=latest["cycle_id"] if latest else recovery["source_last_cycle_id"],
        observation_rows=sum(x["public_quality"]["observation_rows"] for x in rows),
        full_cell_vit_rows=sum(x["public_quality"]["cell_vit_rows"] for x in rows),
        archive_bytes=sum(x["archive_bytes"] for x in rows),
        free_disk_bytes=shutil.disk_usage(output).free,
        artifacts=dict(cycle_summary="team_data/cycle_summary.csv", segments="segments/cycle_NNNNNN/team_data/*.csv.gz",
            selected_cell="segments/cycle_NNNNNN/team_data/selected_cell_001.csv", history_db="private/validation_history.sqlite3"),
        scope=dict(synthetic=True, real_vehicle_lifetime_validated=False, rul_label_available=False,
                   one_origin_group_only=True, full216physical_cells=True, no_aging_or_observer_parameters_tuned=True),
        archive_note="Per-segment gzipCSV has a header. interval_s describes held-current observation intervals. Do not label adaptive output1Hz or blindly concatenate repeatedheaders.")
    json_write(output / "progress.json", manifest)
    json_write(output / "manifest.json", manifest)
    flat = [{k:v for k,v in x.items() if not isinstance(v,(dict,list))} for x in rows]
    if flat:
        csv_write(output / "team_data/cycle_summary.csv", flat)
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",default="outputs/validation_100_cycles_20261102")
    parser.add_argument("--output",default="outputs/validation_100_cycles_20261102_resumed")
    parser.add_argument("--target-cycles",type=int,default=100)
    parser.add_argument("--steady-step",type=int,choices=(1,10),default=1)
    parser.add_argument("--transition-window",type=int,choices=(1,10,30),default=1)
    parser.add_argument("--benchmark",default="outputs/speed_benchmark_20261102_transition/benchmark.json")
    parser.add_argument("--assessor",help="Optional local assessment script, called only after alltargetcycles completed")
    args=parser.parse_args(argv)
    if not 1<=args.target_cycles<=100:
        parser.error("target cycles must be1..100")
    source=Path(args.source).resolve()
    output=Path(args.output).resolve()
    if not source.is_relative_to(ROOT/"outputs") or not output.is_relative_to(ROOT/"outputs") or source==output:
        parser.error("Source and distinct newoutput must be inside project outputs")
    output.mkdir(parents=True,exist_ok=True)
    (output/"segments").mkdir(exist_ok=True)
    (output/"private/working").mkdir(parents=True,exist_ok=True)
    config,policy,signature=state_config(output,args)
    db,recovery=recover(output,source,config)
    saved_segments=segments(output)
    if list((output/"private/working").iterdir()):
        raise RuntimeError("Unfinalized segment archive preserved; inspect beforeautomatic replay")
    if any(not x.get("study_archive_finalized") for x in saved_segments):
        raise RuntimeError("Unfinalized segment metadata found")
    if any(x["status"] not in ("completed","conditioning_completed") for x in saved_segments):
        raise RuntimeError("An incomplete physical segment requires inspection")
    current=HistoryStore(db).get_battery(BATTERY_ID)
    if current["origin_pack_id"]!=recovery["origin_pack_id"]:
        raise RuntimeError("Recovered battery originchanged")
    if saved_segments and abs(current["snapshot"]["elapsed_s"]-saved_segments[-1]["end_timestamp_s"])>1e-6:
        raise RuntimeError("Private checkpoint advanced withoutcomplete public archive; noautomaticreplay")
    accepted=len([x for x in saved_segments if x.get("experiment_cycle_index",0)>0])
    if accepted>args.target_cycles:
        raise RuntimeError("Target lowerthanexistingacceptedstudycycles")
    preparation_done=any(x.get("experiment_cycle_index")==0 for x in saved_segments)
    indices=([0] if not preparation_done else [])+list(range(accepted+1,args.target_cycles+1))
    baseline=next((x["baseline_efc"] for x in saved_segments if x.get("baseline_efc") is not None),None)
    if baseline is None:
        baseline=recovery["source_total_efc"]
    progress_write(output,saved_segments,recovery,policy,signature,args.target_cycles,"running")
    try:
        for index in indices:
            free=shutil.disk_usage(output).free
            if free<FREE_RESERVE:
                raise RuntimeError("Disk reserve below4GiB; stopped beforethe nextsegment")
            if index==0:
                soc=current["snapshot"]["observer"]["soc_bms"]
                c=_conditioning_config(config,soc)
                if c is None:
                    c=deepcopy(config)
                    c["phases"]=[]
                    c["cycle_context"]=dict(cycle_id=0,cycle_stage="conditioning",complete_cycle_on_success=False)
                c["phases"].append(dict(name="recovery_relaxation",mode="rest",duration_s=10800,
                    ambient_temperature_c=25,park_power_w=parking_power_w(config),
                    sample_period_s=300,cycle_stage="conditioning"))
                physical_id=0
            else:
                physical_id=recovery["first_full_cycle_id"]+index-1
                c=_cycle_config(config,physical_id)
            begin=time.perf_counter()
            print(f"BEGIN STUDY {index}/{args.target_cycles} PHYSICAL_ID {physical_id} freeGiB={free/1024**3:.3f}",flush=True)
            runner=original_simulation if args.steady_step==1 else cruise_simulation
            kwargs={} if args.steady_step==1 else dict(steady_drive_step_s=args.steady_step,
                                                     steady_transition_window_s=args.transition_window)
            result=runner(c,progress=lambda m:print(f"STUDY {index} | {m}",flush=True),history_db=db,**kwargs)
            compute_wall=time.perf_counter()-begin
            good=_complete(result,c)
            if index>0:
                good=bool(good and result["cycle_completed"] and
                          result["observations"][-1]["odometer_km"]>result["observations"][0]["odometer_km"])
                if baseline is None:
                    baseline=result["observations"][0]["cumulative_discharge_ah"]/result["nominal_pack_capacity_ah"]
            work=output/"private/working"/f"cycle_{physical_id:06d}"
            record=archive_segment(result,work,physical_id,complete=good,wall_s=compute_wall)
            # The standard helper only emits plainpackCSV for physicalIDs0/1/100.
            # Also retain studycycle100's fullpackCSV evenwhenphysicalID101.
            if index in (1,100) and not (work/"team_data/obd_timeseries.csv").exists():
                csv_write(work/"team_data/obd_timeseries.csv",result["observations"])
            interval_stats=interval_statistics(result)
            compression={str(p.relative_to(work)):repack_gzip(p) for p in sorted(work.rglob("*.csv.gz"))}
            contract_path=work/"team_data/model_contract.json"
            contract=json.loads(contract_path.read_text(encoding="utf-8"))
            contract.update(drive_observation_policy=policy["drive_policy"],
                            experiment_cycle_index=index,
                            original_partial_cycle_excluded_from_study=True)
            json_write(contract_path,contract)
            record.update(experiment_cycle_index=index,requested_cycle_index=index,
                baseline_efc=baseline,study_efc=record["total_efc"]-baseline if baseline is not None else None,
                drive_policy=policy["drive_policy"],actual_interval_statistics=interval_stats,
                lossless_compression=compression,archive_wall_s=time.perf_counter()-begin-compute_wall,
                study_archive_finalized=True)
            record["public_quality"]["actual_interval_statistics"]=interval_stats
            record["archive_bytes"]=sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
            json_write(work/"segment.json",record)
            destination=output/"segments"/work.name
            if destination.exists():
                raise RuntimeError("Refusing tooverwriteanacceptedsegment")
            if (not work.resolve().is_relative_to(output/"private/working")
                    or not destination.resolve().is_relative_to(output/"segments")):
                raise RuntimeError("Unexpected archive finalization path")
            work.rename(destination)
            saved_segments.append(record)
            current=HistoryStore(db).get_battery(BATTERY_ID)
            manifest=progress_write(output,saved_segments,recovery,policy,signature,args.target_cycles,
                                    "running" if good else "stopped_at_limit",record["stop_reason"])
            print(f"END STUDY {index} status={record['status']} compute_s={compute_wall:.3f} "
                  f"total_s={time.perf_counter()-begin:.3f} rows={record['public_quality']['observation_rows']} "
                  f"archiveMiB={record['archive_bytes']/1024**2:.3f} totalEFC={record['total_efc']:.6f} "
                  f"studyEFC={manifest['study_efc']} freeGiB={manifest['free_disk_bytes']/1024**3:.3f}",flush=True)
            del result
            gc.collect()
            if not good:
                return 3
        progress_write(output,saved_segments,recovery,policy,signature,args.target_cycles,"completed")
        print("RESULT",output,"completedstudycycles",args.target_cycles,flush=True)
        if args.assessor and args.target_cycles==100:
            import subprocess
            assessor=Path(args.assessor).resolve()
            if not assessor.is_relative_to(ROOT/"tools") or not assessor.is_file():
                raise RuntimeError("Assessor must be anexistinglocaltools script")
            subprocess.run([sys.executable,str(assessor),"--output",str(output)],check=True,cwd=ROOT)
        return 0
    except BaseException as exc:
        progress_write(output,saved_segments,recovery,policy,signature,args.target_cycles,
                       "interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",str(exc))
        raise


if __name__=="__main__":
    raise SystemExit(main())
