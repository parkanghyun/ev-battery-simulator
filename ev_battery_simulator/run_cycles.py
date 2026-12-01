"""SOC- or distance-defined EV charge/discharge cycles with persistent history.

Cycle zero is preparation to the requested upper BMS SOC and is never counted
as a completed experiment cycle. Each positive cycle contains its own actual
drive/rest/charge/rest observations; cycles are not EFCs or repeated days.
"""
import argparse
from copy import deepcopy
import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import sys
import uuid
import webbrowser

from evsim.config import ConfigError, ROOT, read_config, validate_config
from evsim.history import HistoryError, HistoryStore
from evsim.backend import history_db_path
from run_lifetime import _merge_csv

_PROGRESS = re.compile(r"PROGRESS\s+(\d+(?:\.\d+)?)%")


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")


def _merge_cycle_csv(source, target, record):
    """Keep each new cycle's zero-duration initial state at a shared boundary.

    Deduplication uses the previous source's (time, cycle ID), frozen while the
    entire new source is processed. Thus every physical cell at a new cycle's
    initial instant survives; earlier cells in that same source do not cause
    later cells to be mistaken for duplicate boundary rows.
    """
    with source.open(encoding="utf-8-sig",newline="") as source_handle:
        reader=csv.DictReader(source_handle)
        fields=reader.fieldnames
        if not fields or "timestamp_s" not in fields:
            return False
        if "cycle_id" not in fields:
            return _merge_csv(source,target,record)
        if record and fields!=record["fields"]:
            raise ValueError(f"CSV columns changed between cycles: {source.name}")
        cutoff=record.get("last_timestamp")
        cutoff_cycles=set(record.get("last_cycle_ids",[]))
        latest=cutoff
        latest_cycles=set(cutoff_cycles)
        target.parent.mkdir(parents=True,exist_ok=True)
        existed=target.exists()
        count=0
        with target.open("a" if existed else "w",
                         encoding="utf-8" if existed else "utf-8-sig",newline="") as output:
            writer=csv.DictWriter(output,fieldnames=fields)
            if not existed:
                writer.writeheader()
            for row in reader:
                timestamp=float(row["timestamp_s"])
                cycle_id=row["cycle_id"]
                if cutoff is not None:
                    if timestamp<cutoff-1e-9:
                        continue
                    if abs(timestamp-cutoff)<=1e-9 and cycle_id in cutoff_cycles:
                        continue
                row["timestamp_s"]=format(timestamp,".12g")
                writer.writerow(row)
                count+=1
                if latest is None or timestamp>latest+1e-9:
                    latest=timestamp
                    latest_cycles={cycle_id}
                elif abs(timestamp-latest)<=1e-9:
                    latest_cycles.add(cycle_id)
        record.update(fields=fields,rows=record.get("rows",0)+count,
                      last_timestamp=latest,last_cycle_ids=sorted(latest_cycles))
    return True


def _stored_battery(store, battery_id):
    # Inventory distinguishes a genuinely new ID from a malformed stored record.
    ids={item["battery_id"] for item in store.list_batteries()}
    return store.get_battery(battery_id) if battery_id in ids else None


def _snapshot(result):
    return result.get("final_checkpoint") or {}


def _target_failures(result, config):
    """A time limit cannot silently stand in for reaching an SOC target."""
    terms={term.get("phase"):term for term in result.get("phase_terminations",[])}
    failed=[]
    for phase in config["phases"]:
        if "stop_soc_pct" not in phase:
            continue
        term=terms.get(phase["name"])
        if term is None or not term.get("target_reached",False):
            failed.append(phase["name"])
    return failed


def _complete(result, config):
    return (result["status"]=="completed" and result["duration_s"]>0
            and not _target_failures(result,config))


def _conditioning_config(config, soc):
    upper=config["cycling"]["upper_soc_pct"]
    if abs(soc-upper)<=0.1:
        return None
    c=deepcopy(config)
    mode="charge" if soc<upper else "drive"
    candidates=[p for p in c["phases"] if p["mode"]==mode]
    if not candidates:
        raise ConfigError("Cycle preparation requires a drive and a charge phase")
    phase=deepcopy(candidates[0])
    phase.update(name="conditioning_"+mode, cycle_stage="conditioning",
                 duration_s=c["cycling"]["max_stage_duration_s"],
                 stop_soc_pct=upper,stop_when="above" if mode=="charge" else "below")
    if mode=="drive":
        phase["repeat_profile"]=True
    c["phases"]=[phase]
    c["cycle_context"]={"cycle_id":0,"cycle_stage":"conditioning",
                        "complete_cycle_on_success":False}
    c["battery"]["charge_target_soc_pct"]=upper
    return c


def _cycle_config(config, cycle_id):
    c=deepcopy(config)
    c["cycle_context"]={"cycle_id":cycle_id,"cycle_stage":"discharge",
                        "complete_cycle_on_success":True}
    for phase in c["phases"]:
        phase.setdefault("cycle_stage",
            "discharge" if phase["mode"]=="drive" else
            "charge" if phase["mode"]=="charge" else "rest_after_discharge")
    return c


def _summary(result, *, cycle_id, ordinal, config, complete):
    rows=result["observations"]
    first,last=rows[0],rows[-1]
    modes={}
    previous=first["timestamp_s"]
    for row in rows[1:]:
        dt=max(0.,row["timestamp_s"]-previous)
        modes[row["mode"]]=modes.get(row["mode"],0.)+dt
        previous=row["timestamp_s"]
    failed=_target_failures(result,config)
    reason=result.get("stop_reason","")
    if failed and not reason:
        reason="SOC target not reached before time/safety limit: "+", ".join(failed)
    if not complete and not reason:
        reason="Cycle did not finish"
    if cycle_id==0:
        status="conditioning_completed" if complete else "conditioning_incomplete"
    else:
        status="completed" if complete else "incomplete"
    return dict(cycle_id=cycle_id,requested_cycle_index=ordinal,status=status,
        simulation_status=result["status"],stop_reason=reason,
        start_timestamp_s=first["timestamp_s"],end_timestamp_s=last["timestamp_s"],
        duration_s=result["duration_s"],drive_duration_s=modes.get("drive",0.),
        charge_duration_s=modes.get("charge",0.),rest_duration_s=modes.get("rest",0.),
        initial_soc_bms_pct=first["soc_bms_pct"],final_soc_bms_pct=last["soc_bms_pct"],
        minimum_soc_bms_pct=min(row["soc_bms_pct"] for row in rows),
        maximum_soc_bms_pct=max(row["soc_bms_pct"] for row in rows),
        distance_km=last["odometer_km"]-first["odometer_km"],
        discharge_ah=last["cumulative_discharge_ah"]-first["cumulative_discharge_ah"],
        charge_ah=last["cumulative_charge_ah"]-first["cumulative_charge_ah"],
        total_efc=result.get("lifetime",{}).get("total_efc"),
        soh_bms_pct=last["soh_bms_pct"],
        soh_estimation_status=(result.get("soh_estimation") or {}).get("soh_estimation_status","unavailable"),
        upper_soc_pct=config["cycling"]["upper_soc_pct"],
        lower_soc_pct=(config["cycling"]["lower_soc_pct"]
                       if config["cycling"]["discharge_stop_mode"]=="soc" else None),
        discharge_stop_mode=config["cycling"]["discharge_stop_mode"])


def _report_notice(path, protocol, final_status):
    completed=protocol["completed_cycles"]
    requested=protocol["requested_cycles"]
    notice=(
        '<aside style="margin:20px;padding:16px;border:1px solid #7699a5;'
        'background:#edf7fa;color:#153d4b;border-radius:10px">'
        '<strong>사이클 운전 결과</strong><br>'
        f'완료 {completed}/{requested}사이클 · 누적 {protocol["total_efc"]:.4f} EFC · '
        f'상태 {escape(final_status)}<br>'
        '사이클 수와 EFC는 별도 단위입니다. 초기 상한 SOC 맞춤은 cycle_id=0으로 분리합니다. '
        '공개 CSV는 이번 실행의 모든 관측이며, 아래 그래프와 private 상세는 마지막 구간 기준입니다. '
        '각 사이클 원본은 sessions/, 완료 여부는 cycle_summary.csv에서 확인하세요.'
        '</aside>')
    page=path.read_text(encoding="utf-8")
    page,count=re.subn(r"(<body\b[^>]*>)",lambda m:m.group(1)+notice,
                       page,count=1,flags=re.IGNORECASE)
    if not count:
        page=notice+page
    path.write_text(page,encoding="utf-8")


def run_cycles(config, output, progress=print, history_db=None, *, _public_output=True):
    """Execute requested additional cycles without resetting an existing battery."""
    c=validate_config(config)
    history_db=history_db_path(c,history_db)
    cycling=c.get("cycling")
    if not cycling or not c.get("lifetime",{}).get("enabled"):
        raise ConfigError("Cycle execution requires cycling and persistent lifetime mode")
    requested=cycling["cycle_count"]
    if not any(p["mode"]=="drive" for p in c["phases"]) or not any(
            p["mode"]=="charge" for p in c["phases"]):
        raise ConfigError("A cycle requires a discharge drive and an external charge")
    output=Path(output).resolve()
    if output.exists():
        raise ConfigError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/(".cycles_work_"+uuid.uuid4().hex)
    stage.mkdir(exist_ok=False)
    sessions=stage/"sessions";sessions.mkdir()
    combined=stage/"merged";combined.mkdir()
    from evsim.simulator import run_simulation
    from evsim.export import export_run
    store=HistoryStore(history_db)
    battery_id=c["lifetime"]["battery_id"]
    stored=_stored_battery(store,battery_id)
    saved=(stored or {}).get("snapshot",{})
    start_total_completed=int(saved.get("completed_cycles",0))
    next_id=max(int(saved.get("last_cycle_id",0)),start_total_completed)+1
    initial_soc=float((saved.get("observer") or {}).get("soc_bms",
                      c["battery"]["initial_soc_pct"]+c["bms"]["soc_initial_bias_pct"]))
    summaries=[];merged={};first_soc=None;last=None
    completed=0;total_duration=0.;conditioning_summary=None
    final_status="completed";final_reason=""
    preparation_duration=0.

    def keep(result, folder_name, execution_config, cycle_id, ordinal, good):
        nonlocal first_soc,last,total_duration
        last=result
        if first_soc is None:
            first_soc=result["observations"][0]["soc_bms_pct"]
        target=sessions/folder_name
        export_run(result,target)
        for source in sorted((target/"team_data").glob("*.csv")):
            with source.open(encoding="utf-8-sig",newline="") as handle:
                fields=next(csv.reader(handle),[])
            if "timestamp_s" in fields:
                _merge_cycle_csv(source,combined/source.name,merged.setdefault(source.name,{}))
        entry=_summary(result,cycle_id=cycle_id,ordinal=ordinal,
                       config=execution_config,complete=good)
        summaries.append(entry)
        total_duration+=result["duration_s"]
        _write_json(stage/"progress.json",dict(
            requested_cycles=requested,completed_cycles=completed,
            observed_segments=summaries,
            recovery_note="Last accepted private battery checkpoints are in the history database."))
        return entry

    def reporter(index, preparation=False):
        def report(message):
            text=str(message)
            match=_PROGRESS.search(text)
            if match:
                fraction=min(0.99,max(0.,float(match.group(1))/100))
                percentage=0 if preparation else min(99,int(100*(index+fraction)/requested))
                text=_PROGRESS.sub(f"PROGRESS {percentage}%",text,count=1)
            progress(text)
        return report

    try:
        preparation=_conditioning_config(c,initial_soc)
        if preparation is not None:
            progress("PREPARATION | 첫 사이클 전 상한 SOC 맞춤; cycle_id=0")
            prepared=run_simulation(preparation,progress=reporter(0,True),history_db=history_db)
            good=_complete(prepared,preparation)
            conditioning_summary=keep(prepared,"conditioning",preparation,0,0,good)
            preparation_duration=prepared["duration_s"]
            if not good:
                final_status=("interrupted" if prepared["status"]=="interrupted" else "stopped_at_limit")
                final_reason=conditioning_summary["stop_reason"]
        if final_status=="completed":
            for index in range(requested):
                cycle_id=next_id+index
                progress(f"CYCLE {index+1}/{requested} | 누적 사이클 ID {cycle_id}")
                cycle_config=_cycle_config(c,cycle_id)
                result=run_simulation(cycle_config,progress=reporter(index),history_db=history_db)
                good=_complete(result,cycle_config)
                # A zero-length/inert result must never count as a completed cycle.
                if good:
                    drive_rows=[r for r in result["observations"][1:] if r["mode"]=="drive"]
                    good=bool(drive_rows and drive_rows[-1]["odometer_km"]>
                              result["observations"][0]["odometer_km"]+1e-10)
                if good:
                    completed+=1
                entry=keep(result,f"cycle_{cycle_id:06d}",cycle_config,cycle_id,index+1,good)
                progress(f"PROGRESS {min(99,int(100*completed/requested))}% | "
                         f"CYCLE {index+1}/{requested} | SOC={result['observations'][-1]['soc_bms_pct']:.6f}%")
                if not good:
                    final_status=("interrupted" if result["status"]=="interrupted" else "stopped_at_limit")
                    final_reason=entry["stop_reason"]
                    break
        if last is None:
            raise RuntimeError("Cycle execution produced no observations")
        export_run(last,output)
        for name in merged:
            source=(combined/name).resolve()
            if not source.is_relative_to(stage.resolve()) or not source.is_file():
                raise RuntimeError("Unexpected merged file path")
            source.replace(output/"team_data"/name)
        destination=output/"sessions"
        if (not sessions.resolve().is_relative_to(stage.resolve()) or destination.exists()
                or destination.resolve().parent!=output):
            raise RuntimeError("Unexpected cycle session destination")
        sessions.rename(destination)
        (stage/"progress.json").replace(output/"cycle_progress.json")
        combined.rmdir();stage.rmdir()
        summary_path=output/"team_data/cycle_summary.csv"
        with summary_path.open("w",encoding="utf-8-sig",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(summaries[0]))
            writer.writeheader();writer.writerows(summaries)
        manifest_path=output/"manifest.json"
        manifest=json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        lifetime=manifest.get("lifetime",{})
        total_efc=float(lifetime.get("total_efc") or 0.)
        actual_saved=_snapshot(last)
        protocol=dict(
            requested_cycles=requested,completed_cycles=completed,
            total_completed_cycles=int(actual_saved.get("completed_cycles",
                                                        start_total_completed+completed)),
            first_cycle_id=next_id,
            last_attempted_cycle_id=max((r["cycle_id"] for r in summaries),default=0),
            upper_soc_pct=cycling["upper_soc_pct"],lower_soc_pct=cycling["lower_soc_pct"],
            discharge_stop_mode=cycling["discharge_stop_mode"],
            definition="drive_discharge_then_rest_then_charge_to_upper_SOC_then_optional_rest",
            preparation_cycle_id=0,preparation_counted_as_cycle=False,
            preparation=conditioning_summary,preparation_duration_s=preparation_duration,
            max_stage_duration_s=cycling["max_stage_duration_s"],
            total_efc=total_efc,efc_unit="observed_discharge_Ah / fixed_new_pack_Ah",
            elapsed_time_s=total_duration,elapsed_days=total_duration/86400,
            execution_method=("each_cycle_fully_computed_DFN_with_measured_scenario_aging"
                              if c["battery"]["model"]=="DFN" else "each_cycle_fully_computed_2RC_no_extrapolation"),
            current_request_completed=completed==requested,
        )
        manifest.update(
            status=final_status,stop_reason=final_reason,duration_s=total_duration,
            requested_duration_s=sum(p["duration_s"] for p in c["phases"])*requested+preparation_duration,
            requested_duration_is_safety_budget=True,
            observation_rows=merged.get("obd_timeseries.csv",{}).get("rows",0),
            columns=len(merged.get("obd_timeseries.csv",{}).get("fields",[])),
            cycle_protocol=protocol,
            time_series_scope="all actually computed conditioning and cycle segments in this invocation",
            event_timestamp_origin="saved_battery_start",
            detailed_report_scope=dict(cycle_id=summaries[-1]["cycle_id"],
                note="HTML plots and private detail describe the latest segment; all originals are in sessions/."),
            aggregated_csv_rows={name:record["rows"] for name,record in merged.items()},
        )
        if "cell_vit.csv" in merged:
            manifest["cell_vit_rows"]=merged["cell_vit.csv"]["rows"]
        if "regen_limits.csv" in merged:
            manifest["regen_limit_records"]=merged["regen_limits.csv"]["rows"]
        manifest["battery_soc"]["initial_bms_pct"]=first_soc
        if "power_control" in manifest:
            manifest["power_control"]["scope"]="latest_detailed_segment"
        manifest["lifetime"]=dict(lifetime,
            completed_cycles=protocol["total_completed_cycles"],
            execution_method=protocol["execution_method"])
        from evsim.analysis import write_observation_analysis
        manifest["analysis"]=write_observation_analysis(output/"team_data")
        _write_json(manifest_path,manifest)
        _write_json(output/"team_data/metadata.json",manifest)
        _report_notice(output/"report.html",protocol,final_status)
        if _public_output:
            from evsim.public_output import finalize_public_output
            manifest=finalize_public_output(output)
        progress(f"PROGRESS {int(100*completed/requested)}% | CSV 저장 완료 | "
                 f"CYCLE {completed}/{requested} | SOC={last['observations'][-1]['soc_bms_pct']:.6f}%")
        return manifest
    except BaseException:
        recovery=stage if stage.exists() else output
        progress(f"RECOVERY {recovery} | 계산한 사이클 CSV와 배터리 체크포인트를 보존했습니다.")
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description="Persistent EV charge/discharge cycles -> labelled CSV")
    parser.add_argument("--config",default=str(ROOT/"configs/m50t_cycles.json"))
    parser.add_argument("--output",help="New output directory; never overwritten")
    parser.add_argument("--open",action="store_true",help="Open the latest detailed segment report")
    args=parser.parse_args(argv)
    try:
        config=read_config(args.config)
        output=Path(args.output).resolve() if args.output else (
            ROOT/"outputs"/("cycles_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
        result=run_cycles(config,output,progress=lambda message:print(message,flush=True))
        print(f"RESULT {output}",flush=True)
        print(f"STATUS {result['status']}",flush=True)
        if args.open:
            webbrowser.open((output/"report.html").as_uri())
        return 0
    except (ConfigError,ValueError,OSError,ImportError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr,flush=True)
        return 2


if __name__=="__main__":
    raise SystemExit(main())

