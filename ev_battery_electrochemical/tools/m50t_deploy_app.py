"""Allowlisted, hash-verified vehicle+battery M50T application deployment.

Default: local manifest only. --stage: isolated verified payload only. --apply:
back up existing files and atomically replace allowlisted sources, rolling back
on error. --restart-ui is separate and explicit; no model job is ever started.
History, profiles, retired study pins and existing E78 calibration are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SOURCE_ROOTS={"battery":ROOT,"vehicle":ROOT.parent/"ev_battery_simulator"}
WORKSPACE="/home/ubuntu/battery-simulator"
VEHICLE_EXACT={"evsim/battery.py","evsim/config.py","evsim/web_config.py","evsim/signals.py","evsim/vehicle_calibration.py",
    "evsim/backend.py","evsim/export.py","evsim/report.py","evsim/impact.py","evsim/operating.py","evsim/simulator.py",
    "evsim/m50t_pack.py","evsim/m50t_reference.py","evsim/dfn_controller.py","evsim/state_initialization.py",
    "control_panel.py","simulate.py","run_cycles.py","run_lifetime.py","run_fleet.py",
    "tools/m50t_benchmark_power_tolerance.py","tools/run_m50t_rom_study.py","evsim/m50t_long_rom.py",
    "03_RUN_TESTS.cmd","04_REAL_ID1.cmd","05_COMPARE_DRIVING.cmd","compare_driving.py","README.md","00_START_HERE.txt",
    "configs/default.json","configs/hot_highway.json","configs/m50t_dfn.json","configs/m50t_fast.json","configs/m50t_cycles.json",
    "configs/m50t_lifetime.json","configs/m50t_id1_replay.json","configs/m50t_comparison.json","ui/index.html","ui/fleet.js"}
BATTERY_EXACT={"echem/engine.py","echem/weighted_parallel.py","echem/shared_engine.py","echem/checkpoint.py","echem/parameters.py",
    "calibration/m50t_initial_state.json","tools/compare_m50t_grouping.py",
    "tools/fit_m50t_bol.py","tools/build_m50t_evidence_catalog.py",
    "tests/test_weighted_parallel.py","tests/test_composite_engine.py"}
DATA_SUFFIXES={".json",".csv",".txt",".md",".mat",".npz",".mpr",".mpt",
               ".py",".jl",".m",".mat_segment"}
DELETE_EXACT={"vehicle/evsim/dfn_pack.py","battery/configs/e78_reference.json",
    *("battery/echem/"+name+".py" for name in
      ("e78_parameters","data_e78","aging_calibration","pack","bms","parallel_worker")),
    *("vehicle/configs/"+name+".json" for name in
      ("cell_realism_demo","custom_comparison","cycles_demo","cycles_dfn","id1_replay",
       "id3_calibrated","id3_dfn","id3_realistic","lifetime_demo","lifetime_dfn",
       "taxi_personal_100_20261105","urban_events_3_4"))}


def allowed_delete(name):
    p=PurePosixPath(name)
    if p.is_absolute() or str(p)!=name or ".." in p.parts or "__pycache__" in p.parts:return False
    if name in DELETE_EXACT:return True
    if p.parent in {PurePosixPath("battery/calibration"),PurePosixPath("battery/datasets")}:
        return p.name.startswith("e78") and p.suffix==".json"
    return name.startswith("battery/datasets/raw_e78_aging/")


def allowed(name):
    p=PurePosixPath(name)
    if p.is_absolute() or str(p)!=name or len(p.parts)<2 or ".." in p.parts or "__pycache__" in p.parts:
        return False
    namespace=p.parts[0];relative=PurePosixPath(*p.parts[1:]);text=relative.as_posix()
    if namespace=="vehicle":
        return (text in VEHICLE_EXACT or
            (relative.parent==PurePosixPath("calibration") and relative.name.startswith("m50t_") and relative.suffix==".json") or
            (relative.parent==PurePosixPath("tests") and relative.name.startswith("test_m50t") and relative.suffix==".py") or
            (relative.parent==PurePosixPath("docs") and relative.name.upper().startswith("M50T") and relative.suffix.lower() in {".md",".txt",".json",".html"}))
    if namespace!="battery":return False
    if text in BATTERY_EXACT:return True
    if relative.parent==PurePosixPath("echem") and relative.name.startswith("m50t") and relative.suffix==".py":return True
    if relative.parent==PurePosixPath("tools") and relative.name.startswith("m50t") and relative.suffix==".py":return True
    if relative.parent==PurePosixPath("tests") and relative.name.startswith("test_m50t") and relative.suffix==".py":return True
    if relative.parent==PurePosixPath("docs") and relative.name.upper().startswith("M50T") and relative.suffix.lower() in {".md",".txt",".json",".html"}:return True
    if len(relative.parts)>=2 and relative.parts[0]=="datasets" and relative.parts[1].startswith("m50t_"):
        return relative.suffix.lower() in DATA_SUFFIXES or relative.name.upper() in {"LICENSE","LICENCE","COPYING","NOTICE"}
    return False


def sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):value.update(chunk)
    return value.hexdigest()


def local_path(name):
    parts=PurePosixPath(name).parts
    root=SOURCE_ROOTS[parts[0]]
    path=root.joinpath(*parts[1:])
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Local source escapes its project or is a link: "+name)
    return path


def sources():
    candidates={"vehicle":{SOURCE_ROOTS["vehicle"]/p for p in VEHICLE_EXACT},
                "battery":{ROOT/p for p in BATTERY_EXACT}}
    for namespace,root in SOURCE_ROOTS.items():
        for folder,pattern in [("echem","m50t*.py"),("tools","m50t*.py"),
                               ("tests","test_m50t*.py"),("docs","M50T*"),
                               ("calibration","m50t_*.json")]:
            candidates[namespace].update((root/folder).glob(pattern))
        if namespace=="battery":
            for entry in (root/"datasets").glob("m50t_*"):
                candidates[namespace].update(entry.rglob("*") if entry.is_dir() else [entry])
    result=[]
    for namespace in ("vehicle","battery"):
        for path in sorted(candidates[namespace]):
            if not path.is_file():continue
            name=namespace+"/"+path.relative_to(SOURCE_ROOTS[namespace]).as_posix()
            if not allowed(name):continue
            path=local_path(name)
            result.append(dict(path=name,bytes=path.stat().st_size,sha256=sha(path)))
    if not result or sum(f["bytes"] for f in result)>=128*1024*1024:
        raise ValueError("Research release must be nonempty and below128MiB")
    return result


REMOTE=r'''
import hashlib,json,os,pathlib,shutil,stat,subprocess,tarfile,tempfile,time,urllib.request
workspace=pathlib.Path(CONFIG["workspace"])
resolved_workspace=workspace.resolve(strict=True)
projects={"vehicle":workspace/".internal/ev_battery_simulator",
          "battery":workspace/".internal/ev_battery_electrochemical"}
for namespace,expected in projects.items():
 if not expected.resolve(strict=True).is_relative_to(resolved_workspace):raise RuntimeError("Project escapes workspace")
 if (workspace/"code"/namespace).resolve(strict=True)!=expected.resolve(strict=True):
  raise RuntimeError("Existing project alias differs from expected sibling: "+namespace)
release=CONFIG["release"]
stage=workspace/".internal/deployments"/release
backup=workspace/".internal/backups"/release
for location in (stage,backup):
 if not location.resolve().is_relative_to(resolved_workspace):raise RuntimeError("Release location escapes workspace")
agents=workspace/"AGENTS.md"
action=CONFIG.pop("_action");restart_ui=CONFIG.pop("_restart_ui",False)
def digest(p):
 value=hashlib.sha256()
 with p.open("rb") as handle:
  for chunk in iter(lambda:handle.read(1024*1024),b""):value.update(chunk)
 return value.hexdigest()
def checked(root,name):
 p=root/name
 if not p.resolve().is_relative_to(root.resolve()):raise RuntimeError("Path escapes project: "+name)
 return p
def target(name):
 parts=pathlib.PurePosixPath(name).parts
 if len(parts)<2 or parts[0] not in projects:raise RuntimeError("Invalid source namespace")
 p=checked(projects[parts[0]],pathlib.PurePosixPath(*parts[1:]))
 if p.is_symlink():raise RuntimeError("Refusing to replace a linked source file: "+name)
 if p.resolve().relative_to(projects[parts[0]].resolve()).as_posix()!=pathlib.PurePosixPath(*parts[1:]).as_posix():
  raise RuntimeError("Refusing an indirectly linked source path: "+name)
 return p
def paths():return {f["path"]:target(f["path"]) for f in CONFIG["files"]+CONFIG.get("deletes",[])}
def current():return {name:digest(p) if p.is_file() else None for name,p in paths().items()}
def sizes():return {name:p.stat().st_size if p.is_file() else None for name,p in paths().items()}
def check_deletes(snapshot):
 for entry in CONFIG.get("deletes",[]):
  p=target(entry["path"])
  if p.exists() and not p.is_file():raise RuntimeError("Explicit deletion is not a regular file")
  if snapshot[entry["path"]]!=entry["sha256"]:raise RuntimeError("Deletion source SHA changed after explicit planning: "+entry["path"])
def write(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def service(*args):return subprocess.run(["systemctl",*args],capture_output=True,text=True)
def workers():
 parents={};active=[]
 known={"compare_m50t_grouping.py","fit_m50t_bol.py","run_saved_study.py","run_dfn_study.py",
  "resume_100_cycle_study.py","durable_cycle_simulator.py","dfn_durable_cycle_simulator.py",
  "complete_100_cycle_study.py","run_dfn.py","benchmark_host_cycle.py","benchmark_cycle_speed.py",
  "benchmark_cruise_transitions.py","m50t_compare_serial_zones.py"}
 for directory in pathlib.Path("/proc").glob("[0-9]*"):
  try:
   parts=[p.decode(errors="replace") for p in (directory/"cmdline").read_bytes().split(b"\0") if p]
   names=[pathlib.Path(p).name for p in parts]
   parents[int(directory.name)]=int((directory/"stat").read_text().rsplit(")",1)[1].split()[1])
   cwd=(directory/"cwd").resolve()
   inside=any(cwd.is_relative_to(root.resolve()) for root in projects.values())
   is_python=bool(names and (names[0].startswith("python") or names[0].startswith("pypy")))
   relevant=(known.intersection(names) or any(n.startswith("m50t") and n.endswith(".py") for n in names)
             or any("ev_battery_simulator/" in p or "ev_battery_electrochemical/" in p for p in parts)
             or (inside and is_python))
   if relevant and "control_panel.py" not in names:
    active.append(dict(pid=int(directory.name),programs=[n for n in names if n.endswith(".py")]))
  except (OSError,ValueError,ProcessLookupError):pass
 owner=int(service("show","battery-simulator.service","--property=MainPID","--value").stdout.strip() or "0")
 descendants={owner} if owner else set()
 while True:
  expanded=descendants|{pid for pid,ppid in parents.items() if ppid in descendants}
  if expanded==descendants:break
  descendants=expanded
 if descendants-{owner}:raise RuntimeError("UI still owns children: "+json.dumps(sorted(descendants-{owner})))
 if active:raise RuntimeError("Project work is running: "+json.dumps(active))
 if service("is-active","taxi-dfn-study.service").stdout.strip() in {"active","activating"}:
  raise RuntimeError("Taxi study service is active")
def payload():
 with tarfile.open(stage/"payload.tar.gz","r:gz") as archive:
  members=archive.getmembers()
  expected={"manifest.json"}|{"files/"+f["path"] for f in CONFIG["files"]}
  if len(members)!=len(expected) or {m.name for m in members}!=expected:raise RuntimeError("Unexpected/duplicate archive members")
  if json.load(archive.extractfile("manifest.json"))!=CONFIG:raise RuntimeError("Packed manifest mismatch")
  result={}
  for f in CONFIG["files"]:
   member=archive.getmember("files/"+f["path"])
   if not member.isfile() or member.size!=f["bytes"]:raise RuntimeError("Payload size/type mismatch")
   data=archive.extractfile(member).read()
   if hashlib.sha256(data).hexdigest()!=f["sha256"]:raise RuntimeError("Payload SHA mismatch")
   result[f["path"]]=data
  return result
def ui_command(action):
 subprocess.run(["sudo","-n","systemctl",action,"battery-simulator.service"],capture_output=True,text=True,check=True)
def ui_health():
 for _ in range(20):
  try:
   with urllib.request.urlopen("http://127.0.0.1:8766/",timeout=1) as response:
    if response.status==200:return
  except OSError:pass
  time.sleep(.5)
 raise RuntimeError("UI did not return HTTP200 after explicit restart")
if action=="inspect":
 print(json.dumps(dict(before=current(),bytes=sizes(),agents_sha256=digest(agents))))
elif action=="prepare":
 workers()
 if CONFIG.get("deletion_pin_agents_sha256") and digest(agents)!=CONFIG["deletion_pin_agents_sha256"]:
  raise RuntimeError("Server AGENTS changed after deletion planning; review before staging")
 snapshot=current();check_deletes(snapshot)
 if stage.exists():raise RuntimeError("Release already staged; select a new release name")
 stage.mkdir(parents=True)
 receipt=dict(release=release,agents_sha256=digest(agents),before=snapshot,before_bytes=sizes(),
              projects={name:str(root.resolve()) for name,root in projects.items()})
 write(stage/"stage_receipt.json",receipt)
 print(json.dumps(dict(status="staging_prepared",release=release,files=len(CONFIG["files"]))))
elif action=="verify":
 payload()
 print(json.dumps(dict(status="staged_verified_not_applied",release=release,files=len(CONFIG["files"]))))
elif action=="apply":
 data=payload();receipt=json.loads((stage/"stage_receipt.json").read_text(encoding="utf-8"))
 if digest(agents)!=receipt["agents_sha256"]:raise RuntimeError("Server AGENTS changed; review before applying")
 if current()!=receipt["before"]:raise RuntimeError("Server files changed after stage; refusing overwrite")
 check_deletes(receipt["before"])
 workers()
 if backup.exists():raise RuntimeError("Refusing to overwrite an existing backup")
 backup.mkdir(parents=True);originals=paths()
 for name,path in originals.items():
  if receipt["before"][name] is not None:
   destination=checked(backup,name);destination.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(path,destination)
   if digest(destination)!=receipt["before"][name]:raise RuntimeError("Original backup SHA mismatch")
 write(backup/"backup_manifest.json",receipt)
 was_active=service("is-active","battery-simulator.service").stdout.strip()=="active"
 applied=[];ui_stopped=False
 try:
  if restart_ui:
   ui_command("stop");ui_stopped=True
  for item in CONFIG["files"]:
   name=item["path"];path=originals[name]
   target(name);path.parent.mkdir(parents=True,exist_ok=True)
   mode=stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
   fd,tempname=tempfile.mkstemp(prefix=".m50t-app-",dir=path.parent)
   try:
    with os.fdopen(fd,"wb") as handle:handle.write(data[name]);handle.flush();os.fsync(handle.fileno())
    os.chmod(tempname,mode);os.replace(tempname,path)
   finally:
    if os.path.exists(tempname):os.unlink(tempname)
   applied.append(name)
  deleted_existing=[];already_absent=[]
  for entry in CONFIG.get("deletes",[]):
   name=entry["path"];path=target(name)
   if receipt["before"][name] is None:already_absent.append(name);continue
   if digest(path)!=entry["sha256"]:raise RuntimeError("Deletion file changed immediately before removal: "+name)
   path.unlink();applied.append(name);deleted_existing.append(name)
  final=current()
  expected={f["path"]:f["sha256"] for f in CONFIG["files"]}
  expected.update({f["path"]:None for f in CONFIG.get("deletes",[])})
  if final!=expected:raise RuntimeError("Installed source/deletion SHA mismatch")
  if restart_ui:ui_command("start");ui_health()
 except BaseException as error:
  rollback_errors=[]
  for name in reversed(applied):
   try:
    path=target(name)
    if receipt["before"][name] is None:path.unlink(missing_ok=True)
    else:shutil.copy2(checked(backup,name),path)
   except BaseException as failure:rollback_errors.append(name+": "+str(failure))
  try:
   if current()!=receipt["before"]:rollback_errors.append("Restored hashes differ from original receipt")
  except BaseException as failure:rollback_errors.append("Restore verification: "+str(failure))
  if ui_stopped:
   try:ui_command("restart" if was_active else "stop")
   except BaseException as failure:rollback_errors.append("UI restore: "+str(failure))
  if rollback_errors:raise RuntimeError("Deployment failed; rollback needs attention: "+json.dumps(rollback_errors)) from error
  raise
 result=dict(status="applied_verified",release=release,files=len(final),backup=str(backup),
             source_sha256=final,ui_restarted=restart_ui,agents_sha256=receipt["agents_sha256"],
             deleted_existing_paths=deleted_existing,already_absent_delete_paths=already_absent)
 write(stage/"deployment_receipt.json",result)
 print(json.dumps(result))
else:raise RuntimeError("Unknown deployment action")
'''


def remote(host,manifest,action,restart_ui=False):
    config=dict(manifest,_action=action,_restart_ui=restart_ui)
    script="CONFIG="+repr(config)+"\n"+REMOTE
    result=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8",host,"python3 -"],
                          input=script,text=True,encoding="utf-8",capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    parsed=json.loads(result.stdout.strip())
    if action!="inspect":print(result.stdout.strip())
    return parsed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="battery-dfn")
    parser.add_argument("--release",default="m50t_app_20261106")
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--restart-ui",action="store_true",help="Apply only: stop idle UI, install, start and check HTTP200")
    parser.add_argument("--delete",action="append",default=[],help="Planning only: exact obsolete E78 path; no deletion by default")
    parser.add_argument("--delete-plan",type=Path,help="Planning only: reviewed cleanup JSON; remote SHA pins are read separately")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--stage",action="store_true");mode.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@:-]*",args.host):raise ValueError("Invalid SSH host")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",args.release):raise ValueError("Invalid release name")
    if args.restart_ui and not args.apply:raise ValueError("--restart-ui is only allowed with --apply")
    if (args.delete or args.delete_plan) and (args.stage or args.apply):raise ValueError("Declare deletion only when creating the manifest")
    if not args.stage and not args.apply:
        manifest=dict(schema_version=2,workspace=WORKSPACE,release=args.release,files=sources(),deletes=[])
        local_deletes={name:{} for name in args.delete}
        if args.delete_plan:
            document=json.loads(args.delete_plan.read_text(encoding="utf-8"))
            for entry in document["files"]:local_deletes[entry["path"]]=entry
            manifest["local_delete_plan_sha256"]=sha(args.delete_plan)
        for name in sorted(local_deletes):
            if not allowed_delete(name):raise ValueError("Deletion outside explicit E78 scope: "+name)
            if name in {f["path"] for f in manifest["files"]}:raise ValueError("A file cannot be installed and deleted")
            manifest["deletes"].append(dict(path=name,sha256=None,
                local_original_sha256=local_deletes[name].get("sha256")))
        delete_summary={}
        if manifest["deletes"]:
            snapshot=remote(args.host,manifest,"inspect")
            for entry in manifest["deletes"]:
                entry["sha256"]=snapshot["before"][entry["path"]]
                entry["remote_bytes"]=snapshot["bytes"][entry["path"]]
            manifest["deletion_pin_agents_sha256"]=snapshot["agents_sha256"]
            delete_summary=dict(delete_files_present=sum(e["sha256"] is not None for e in manifest["deletes"]),
                                delete_files_already_absent=sum(e["sha256"] is None for e in manifest["deletes"]),
                                remote_delete_backup_bytes=sum(e["remote_bytes"] or 0 for e in manifest["deletes"]))
        args.manifest.parent.mkdir(parents=True,exist_ok=True)
        args.manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(dict(status="local_plan_only_no_server_changes",files=len(manifest["files"]),
                             bytes=sum(f["bytes"] for f in manifest["files"]),manifest=str(args.manifest),**delete_summary)))
        return
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("workspace")!=WORKSPACE or manifest.get("release")!=args.release:raise ValueError("Manifest workspace/release mismatch")
    files=manifest.get("files",[])
    if not files or len({f["path"] for f in files})!=len(files):raise ValueError("Empty/duplicate file list")
    deletes=manifest.get("deletes",[])
    if len({e["path"] for e in deletes})!=len(deletes):raise ValueError("Duplicate deletion path")
    for entry in deletes:
        if not allowed_delete(entry["path"]):raise ValueError("Disallowed E78 deletion: "+entry["path"])
        if entry["path"] in {f["path"] for f in files}:raise ValueError("Install/deletion overlap")
        if entry["sha256"] is not None and not re.fullmatch(r"[0-9a-f]{64}",entry["sha256"]):raise ValueError("Invalid remote deletion SHA")
    if sum(f["bytes"] for f in files)>=128*1024*1024:raise ValueError("Release exceeds128MiB")
    for item in files:
        if not allowed(item["path"]):raise ValueError("Disallowed source: "+item["path"])
        path=local_path(item["path"])
        if not path.is_file() or path.stat().st_size!=item["bytes"] or sha(path)!=item["sha256"]:
            raise ValueError("Source changed since manifest: "+item["path"])
    if args.stage:
        remote(args.host,manifest,"prepare")
        with tempfile.TemporaryDirectory(prefix="m50t-app-") as temporary:
            archive=Path(temporary)/"payload.tar.gz"
            with tarfile.open(archive,"w:gz") as handle:
                handle.add(args.manifest,arcname="manifest.json",recursive=False)
                for item in files:handle.add(local_path(item["path"]),arcname="files/"+item["path"],recursive=False)
            subprocess.run(["scp","-o","BatchMode=yes","-o","ConnectTimeout=8",str(archive),
                f"{args.host}:{WORKSPACE}/.internal/deployments/{args.release}/payload.tar.gz"],check=True)
        remote(args.host,manifest,"verify")
    else:remote(args.host,manifest,"apply",args.restart_ui)


if __name__=="__main__":main()
