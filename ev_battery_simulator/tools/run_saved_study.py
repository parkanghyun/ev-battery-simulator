"""Continue the saved100-cycle study, including a durably saved partial cycle.

Run from09_RESUME_100_CYCLES.cmd after a reboot. No new battery, SOC reset,
physical-model change, or Windows startup task is created by this command.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
DEFAULT_OUTPUT = ROOT / "outputs/validation_100_cycles_20261102_resumed"


class StudyBusy(RuntimeError):
    pass


class StudyLock:
    """A kernel-held writer lock; an old lock file is never proof of activity."""
    def __init__(self, output):
        self.path = Path(output) / "private/study_worker.lock"
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            self.handle = None
            raise StudyBusy("이미 이 실험이 실행 중입니다. 중복 계산을 시작하지 않습니다.") from exc
        return self

    def __exit__(self, *_):
        if self.handle is not None:
            try:
                self.handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w",encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def archive_files(folder):
    return {str(path.relative_to(folder)).replace("\\", "/"):
            dict(bytes=path.stat().st_size, sha256=file_sha(path))
            for path in sorted(Path(folder).rglob("*"))
            if path.is_file() and path.name != "segment.json"}


def validate_archive(folder, expected_id=None, expected_index=None):
    """Validate final acceptance, independently of progress.json or a PID file."""
    folder = Path(folder)
    record = read_json(folder / "segment.json")
    if record.get("study_archive_finalized") is not True:
        raise ValueError(f"최종 저장이 확정되지 않은 아카이브: {folder}")
    if expected_id is not None and record.get("cycle_id") != expected_id:
        raise ValueError("아카이브의 물리 사이클 번호가 다릅니다.")
    if expected_index is not None and record.get("experiment_cycle_index") != expected_index:
        raise ValueError("아카이브의 실험 회차가 다릅니다.")
    if record.get("status") not in ("completed", "conditioning_completed"):
        raise ValueError("미완료 사이클은 완료 기록으로 사용할 수 없습니다.")
    for name in ("team_data/obd_timeseries.csv.gz", "team_data/cell_vit.csv.gz", "private/checkpoint.json"):
        if not (folder/name).is_file():
            raise ValueError(f"아카이브 필수 파일 누락: {name}")
    if "archive_files" in record:
        actual = archive_files(folder)
        if actual != record["archive_files"]:
            raise ValueError(f"아카이브 크기 또는 SHA256 불일치: {folder}")
        fingerprint = digest(dict(identity=record["archive_identity"], files=actual))
        if fingerprint != record.get("archive_fingerprint"):
            raise ValueError("아카이브 식별 정보가 일치하지 않습니다.")
    return record


def sync_archive(folder):
    """Flush every accepted file before releasing its recovery payloads.

    This is a regular-file barrier. It is not a promise against damaged hardware
    or every filesystem's power-loss behaviour for directory rename metadata.
    """
    folder=Path(folder).resolve()
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(folder):
            raise ValueError("연결된 아카이브 파일은 저장 확정에 사용할 수 없습니다.")
        if path.is_file():
            # Windows _commit/os.fsync needs a writable regular-file handle.
            with path.open("r+b") as handle:
                handle.flush()
                os.fsync(handle.fileno())


def finalize_verified(journal,run_id,folder,fingerprint):
    record=validate_archive(folder)
    if record.get("archive_fingerprint") != fingerprint:
        raise ValueError("저널 저장 확정 전 아카이브 식별 정보가 다릅니다.")
    sync_archive(folder)
    journal.finalize(run_id,fingerprint,purge_chunks=False)


def compact_older_journals(journal,output,records):
    completed=[r for r in records if r.get("durable_run_id")]
    if len(completed)<2:
        return
    newest=max(completed,key=lambda r:r["experiment_cycle_index"])
    anchor=journal.load(newest["durable_run_id"])
    if (anchor["status"]!="archived" or anchor["checkpoint_status"]!="completed"
            or anchor["seq"]<=0 or not anchor["payloads_retained"]):
        raise ValueError("최신 완료 사이클의 복구 원본이 보존되지 않았습니다.")
    # A later cycle has committed and its archive has passed a file barrier.
    # Keep that newest completed run, compact only older verified duplicates.
    for record in completed:
        if record["experiment_cycle_index"]>=newest["experiment_cycle_index"]:
            continue
        state=journal.load(record["durable_run_id"])
        if state["payloads_retained"]:
            folder=Path(output)/"segments"/f"cycle_{record['cycle_id']:06d}"
            verified=validate_archive(folder)
            if verified["archive_fingerprint"]!=record["archive_fingerprint"]:
                raise ValueError("이전 완료 사이클의 파일 식별 정보가 다릅니다.")
            sync_archive(folder)
            journal.purge_archived(record["durable_run_id"],record["archive_fingerprint"])


def accepted_segments(output, first_id):
    folder = Path(output)/"segments"
    records = []
    for path in sorted(folder.glob("cycle_*")):
        if not path.is_dir() or not (path/"segment.json").is_file():
            raise ValueError(f"설명되지 않은 미완료 아카이브를 보존했습니다: {path}")
        record = validate_archive(path)
        physical_id = record["cycle_id"]
        index = record["experiment_cycle_index"]
        if physical_id and physical_id != first_id+index-1:
            raise ValueError("물리 사이클 번호와 실험 순번이 다릅니다.")
        records.append(record)
    positives = [r["experiment_cycle_index"] for r in records if r["experiment_cycle_index"] > 0]
    if positives != list(range(1, len(positives)+1)):
        raise ValueError("완료한 실험 회차에 누락 또는 중복이 있습니다.")
    return records


def quarantine_owned_work(output, work, run_id):
    """Preserve an unfinished export owned by this worker; never delete it."""
    output, work = Path(output).resolve(), Path(work).resolve()
    if not work.is_relative_to(output/"private/working"):
        raise ValueError("예상하지 않은 임시 아카이브 경로입니다.")
    owner_path = output/"private/durable_staging.json"
    owner = read_json(owner_path) if owner_path.exists() else {}
    if owner.get("run_id") != run_id or owner.get("path") != str(work):
        raise ValueError("소유권을 확인할 수 없는 작업 폴더는 변경하지 않습니다.")
    evidence = output/"private/recovery_orphans"
    evidence.mkdir(parents=True, exist_ok=True)
    target = evidence/(work.name+"_"+uuid.uuid4().hex)
    if not target.resolve().is_relative_to(output/"private/recovery_orphans"):
        raise ValueError("예상하지 않은 복구 보존 경로입니다.")
    work.rename(target)
    return target


def execution_policy(output, experiment):
    """Keep the old protocol untouched and append a separately signed upgrade."""
    from tools.resume_100_cycle_study import calibration_hashes
    for name, expected in experiment["source_sha256"].items():
        if name.replace("\\", "/").startswith("evsim/") or name.replace("\\", "/") in (
                "tools/experimental_cruise_simulator.py", "run_cycles.py", "tools/validate_100_cycles.py"):
            path = ROOT/Path(name.replace("\\", "/"))
            if file_sha(path) != expected:
                raise ValueError(f"저장한 실험의 물리 계산 소스가 변경됐습니다: {name}")
    if calibration_hashes() != experiment["calibration_sha256"]:
        raise ValueError("저장한 실험의 보정 계수가 변경됐습니다.")
    identity = dict(version="durable_execution_v1", original_protocol_signature=experiment["signature"],
        original_experiment_sha256=file_sha(output/"experiment_config.json"),
        source_sha256={name:file_sha(ROOT/name) for name in (
            "evsim/durable_journal.py", "tools/durable_cycle_simulator.py", "tools/run_saved_study.py")},
        numerical_policy=experiment["drive_policy"],
        physical_equations_changed=False, observer_parameters_changed=False)
    signature = digest(identity)
    path = output/"durable_upgrade.json"
    if path.exists() and read_json(path).get("signature") != signature:
        raise ValueError("복구 실행기의 코드가 저장한 버전과 다릅니다. 기록을 보존하고 확인해야 합니다.")
    if not path.exists():
        write_json(path, dict(signature=signature, created_at=datetime.now(timezone.utc).isoformat(), **identity))
    return signature


def load_run(journal, run_id):
    from evsim.durable_journal import JournalError
    try:
        return journal.load(run_id)
    except JournalError as exc:
        if "Unknown durable run" in str(exc):
            return None
        raise


class Tee:
    def __init__(self, screen, log):
        self.screen, self.log = screen, log
    def write(self, value):
        try:
            self.screen.write(value)
        except (OSError, UnicodeError):
            pass
        self.log.write(value)
        self.flush()
        return len(value)
    def flush(self):
        try:
            self.screen.flush()
        except OSError:
            pass
        self.log.flush()


def run_worker(output, checkpoint_wall_s):
    from evsim.history import HistoryStore
    from evsim.durable_journal import DurableJournal
    from run_cycles import _complete, _cycle_config
    from tools.durable_cycle_simulator import DurablePause, run_simulation
    from tools.validate_100_cycles import FREE_RESERVE, archive_segment, csv_write
    from tools.resume_100_cycle_study import interval_statistics, progress_write, repack_gzip

    experiment = read_json(output/"experiment_config.json")
    old_manifest = read_json(output/"manifest.json")
    recovery = read_json(output/"recovery.json")
    config = experiment["config"]
    target = int(old_manifest["target_cycles"])
    if not 1 <= target <= 100:
        raise ValueError("저장한 목표 사이클 수를 확인해야 합니다.")
    signature = execution_policy(output, experiment)
    records = accepted_segments(output, recovery["first_full_cycle_id"])
    if len([r for r in records if r["experiment_cycle_index"]>0]) > target:
        raise ValueError("완료 횟수가 저장한 목표보다 큽니다.")
    db_path = output/"private/validation_history.sqlite3"
    journal = DurableJournal(output/"private/runtime.sqlite3")
    pause_path = output/"control/pause.request"
    if pause_path.exists():
        handled = output/"control/handled"
        handled.mkdir(parents=True, exist_ok=True)
        pause_path.rename(handled/("pause_"+uuid.uuid4().hex+".request"))
    baseline = records[0]["baseline_efc"]
    active_index, active_run = 0, None

    def worker_status(status, **details):
        write_json(output/"worker_status.json", dict(status=status, pid=os.getpid(),
            updated_at=datetime.now(timezone.utc).isoformat(), experiment_cycle_index=active_index,
            run_id=active_run, checkpoint_wall_s=checkpoint_wall_s, **details))

    def progress(status, reason=""):
        # Legacy and durable archives have different optional scalar metadata.
        # Fill the CSV view only; preserve every accepted segment JSON verbatim.
        scalar_fields=list(dict.fromkeys(key for record in records for key,val in record.items()
                                        if not isinstance(val,(dict,list))))
        export_view=[dict(dict.fromkeys(scalar_fields),**record) for record in records]
        value = progress_write(output, export_view, recovery, experiment, experiment["signature"], target, status, reason)
        value.update(durable_execution_signature=signature, durable_checkpoint_wall_s=checkpoint_wall_s,
                     durable_journal="private/runtime.sqlite3", worker_status_file="worker_status.json")
        write_json(output/"manifest.json", value)
        write_json(output/"progress.json", value)
        return value

    def checkpoint(info):
        if info.get("position") == "after_history_mirror":
            worker_status("running", checkpoint_status=info.get("status"),
                **{key:val for key,val in info.items() if key not in ("run_id","status")})

    # A crash after final archive acceptance but before journal finalization must
    # finalize the existing evidence, never count/recompute that cycle again.
    for record in records:
        run_id = record.get("durable_run_id")
        if run_id:
            state = load_run(journal, run_id)
            if state is None:
                raise ValueError("완료 아카이브에 대응하는 복구 저널이 없습니다.")
            if state["status"] != "archived":
                finalize_verified(journal,run_id,output/"segments"/f"cycle_{record['cycle_id']:06d}",record["archive_fingerprint"])
            elif state["archive_fingerprint"] != record["archive_fingerprint"]:
                raise ValueError("저널과 완료 아카이브의 식별 정보가 다릅니다.")
    compact_older_journals(journal,output,records)

    progress("running")
    completed = sum(r["experiment_cycle_index"]>0 for r in records)
    try:
        for index in range(completed+1, target+1):
            active_index = index
            physical_id = recovery["first_full_cycle_id"]+index-1
            active_run = f"physical_{physical_id:06d}"
            state = load_run(journal, active_run)
            current_battery=HistoryStore(db_path).get_battery(recovery["battery_id"])
            if current_battery["origin_pack_id"] != recovery["origin_pack_id"]:
                raise ValueError("저장한 원본 배터리 식별 정보가 다릅니다.")
            if state is None:
                saved = current_battery["snapshot"]
                if abs(saved["elapsed_s"]-records[-1]["end_timestamp_s"]) > 1e-6:
                    raise ValueError("저널 없이 물리 상태가 앞서 있습니다. 미완료 기록을 보존하고 확인해야 합니다.")
                last_checkpoint=read_json(output/"segments"/f"cycle_{records[-1]['cycle_id']:06d}"/"private/checkpoint.json")
                saved_physics={k:v for k,v in saved.items() if k != "_durable_journal"}
                if digest(saved_physics) != digest(last_checkpoint):
                    raise ValueError("저장 상태가 마지막 완료 아카이브의 상태와 다릅니다. 초기화하지 않고 보존했습니다.")
                mirror_tag=saved.get("_durable_journal")
                if mirror_tag and (mirror_tag.get("run_id") != records[-1].get("durable_run_id")
                        or mirror_tag.get("seq") != records[-1].get("durable_journal_seq")):
                    raise ValueError("이력 장부의 저널 식별 정보가 마지막 아카이브와 다릅니다.")
            elif state["status"] == "archived":
                raise ValueError("저널에는 완료됐지만 최종 CSV 아카이브가 없습니다.")
            if shutil.disk_usage(output).free < FREE_RESERVE:
                raise RuntimeError("남은 저장 공간이4GiB보다 작아 다음 계산을 시작하지 않았습니다.")
            worker_status("running")
            print(f"BEGIN STUDY {index}/{target} PHYSICAL_ID {physical_id} DURABLE", flush=True)
            c = _cycle_config(config, physical_id)
            result = run_simulation(c, progress=lambda m:print(f"STUDY {index} | {m}", flush=True),
                history_db=db_path, steady_drive_step_s=experiment["drive_policy"]["steady_step_max_s"],
                steady_transition_window_s=experiment["drive_policy"].get("transition_window_s") or 1,
                journal_path=output/"private/runtime.sqlite3", journal_run_id=active_run,
                checkpoint_wall_s=checkpoint_wall_s, checkpoint_interval_s=900,
                pause_requested=lambda:pause_path.exists(), checkpoint_hook=checkpoint)
            good = bool(_complete(result,c) and result["cycle_completed"]
                and result["observations"][-1]["odometer_km"] > result["observations"][0]["odometer_km"])
            if not good:
                raise RuntimeError("계산이 충방전 완료 조건에 도달하지 못했습니다. 저널을 보존했습니다.")
            state = journal.load(active_run)
            worker_status("archiving", journal_seq=state["seq"])
            work = output/"private/working"/f"cycle_{physical_id:06d}"
            destination = output/"segments"/work.name
            if destination.exists():
                raise ValueError("기존 완료 아카이브를 덮어쓰지 않습니다.")
            if work.exists():
                try:
                    candidate = validate_archive(work, physical_id, index)
                    if (candidate.get("durable_run_id") != active_run
                            or candidate.get("durable_execution_signature") != signature
                            or candidate.get("durable_journal_seq") != state["seq"]
                            or candidate.get("archive_identity",{}).get("journal_chain_sha256") != state["chain_sha256"]):
                        raise ValueError("작업 아카이브의 복구 실행 정보가 다릅니다.")
                except (ValueError, OSError, KeyError):
                    quarantine_owned_work(output, work, active_run)
                    candidate = None
            else:
                candidate = None
            if candidate is None:
                write_json(output/"private/durable_staging.json", dict(run_id=active_run,path=str(work.resolve())))
                execution_metrics=result["execution_metrics"]
                record = archive_segment(result, work, physical_id, complete=True,
                                         wall_s=execution_metrics["wall_compute_s"])
                if index in (1,100) and not (work/"team_data/obd_timeseries.csv").exists():
                    csv_write(work/"team_data/obd_timeseries.csv", result["observations"])
                compression = {str(p.relative_to(work)):repack_gzip(p) for p in sorted(work.rglob("*.csv.gz"))}
                intervals = interval_statistics(result)
                record.update(experiment_cycle_index=index, requested_cycle_index=index, baseline_efc=baseline,
                    study_efc=record["total_efc"]-baseline, drive_policy=experiment["drive_policy"],
                    actual_interval_statistics=intervals, lossless_compression=compression,
                    durable_run_id=active_run, durable_execution_signature=signature,
                    durable_journal_seq=state["seq"], study_archive_finalized=True,
                    execution_metrics=execution_metrics)
                record["public_quality"]["actual_interval_statistics"] = intervals
                contract_path=work/"team_data/model_contract.json"
                contract=read_json(contract_path)
                contract.update(drive_observation_policy=experiment["drive_policy"], experiment_cycle_index=index,
                                durable_checkpoint_recovery=True, original_partial_cycle_excluded_from_study=True)
                write_json(contract_path,contract)
                record["archive_identity"] = dict(cycle_id=physical_id, experiment_cycle_index=index,
                    origin_pack_id=recovery["origin_pack_id"], battery_id=recovery["battery_id"],
                    execution_signature=signature, journal_run_id=active_run,
                    journal_seq=state["seq"], journal_chain_sha256=state["chain_sha256"])
                record["archive_files"] = archive_files(work)
                record["archive_fingerprint"] = digest(dict(identity=record["archive_identity"],files=record["archive_files"]))
                record["archive_bytes"] = sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
                write_json(work/"segment.json",record)
                candidate = validate_archive(work,physical_id,index)
            if not work.resolve().is_relative_to((output/"private/working").resolve()) or not destination.resolve().is_relative_to((output/"segments").resolve()):
                raise ValueError("예상하지 않은 아카이브 이동 경로입니다.")
            work.rename(destination)
            records.append(candidate)
            progress("running")
            finalize_verified(journal,active_run,destination,candidate["archive_fingerprint"])
            compact_older_journals(journal,output,records)
            print(f"END STUDY {index} status=completed DURABLE CSV archived",flush=True)
            del result
            gc.collect()
            if pause_path.exists():
                progress("paused", "사용자 요청으로 완료한 사이클을 저장하고 일시정지했습니다.")
                worker_status("paused")
                return 0
        progress("completed")
        worker_status("assessing")
        subprocess.run([sys.executable,str(ROOT/"tools/assess_100_cycles.py"),"--output",str(output)],check=True,cwd=ROOT)
        worker_status("completed")
        print(f"RESULT {output} | verified archived cycles={target}",flush=True)
        return 0
    except DurablePause:
        progress("paused", "마지막 저장 지점과 현재 사이클의 관측 기록을 보존했습니다.")
        worker_status("paused")
        print("PAUSED ·09_RESUME_100_CYCLES.cmd로 같은 지점에서 이어서 실행합니다.",flush=True)
        return 0
    except BaseException as exc:
        status="paused" if isinstance(exc,KeyboardInterrupt) else "failed"
        progress(status,str(exc))
        worker_status(status,reason=str(exc))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-wall-s",type=float,default=10.)
    args=parser.parse_args(argv)
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/"outputs") or not (output/"experiment_config.json").is_file():
        parser.error("기존 프로젝트 outputs 실험 폴더를 지정하세요. 새 배터리는 만들지 않습니다.")
    if not 1<=args.checkpoint_wall_s<=60:
        parser.error("저장 간격은1~60초입니다.")
    try:
        with StudyLock(output):
            log_path=output.parent/(output.name+"_console.log")
            with log_path.open("a",encoding="utf-8",buffering=1) as log:
                original_out,original_err=sys.stdout,sys.stderr
                sys.stdout=Tee(original_out,log)
                sys.stderr=Tee(original_err,log)
                try:
                    return run_worker(output,args.checkpoint_wall_s)
                finally:
                    sys.stdout,sys.stderr=original_out,original_err
    except StudyBusy as exc:
        print(str(exc))
        return 0


if __name__=="__main__":
    raise SystemExit(main())
