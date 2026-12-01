"""Audit one nonphysical fleet-registration change without weakening run guards.

Only MAX_VEHICLES5->100 and its validation error text are permitted. The physical
configuration, calibration, durable runtime and every other recorded source must
match. Old/new metadata are kept byte-for-byte before either active JSON changes.
An interrupted two-file migration can be completed idempotently; unknown bytes
are refused. No simulation, checkpoint, archive, profile or history is modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
DEFAULT_OUTPUT = ROOT / "outputs/validation_100_cycles_20261102_resumed"
DEFAULT_BEFORE = ROOT / "output/fleet_limit_update_20261102/fleet_before.py"
MIGRATION_ID = "fleet_registration_100_v1"
DURABLE_SOURCES = (
    "evsim/durable_journal.py", "tools/durable_cycle_simulator.py", "tools/run_saved_study.py",
)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode())


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_json(payload):
    return json.loads(payload.decode("utf-8-sig"))


def atomic_bytes(path, payload):
    temporary = path.with_name(path.name + ".fleet_rebase.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def preserve_once(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Migration evidence differs; preserving it: {path}")
        return
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def migration_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "migration.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def workspace_source(name):
    path = (ROOT / name.replace("\\", "/")).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise RuntimeError(f"Invalid recorded source: {name}")
    return path


def allowed_fleet_change(before_bytes, current_bytes):
    before = before_bytes.decode("utf-8-sig").replace("\r\n", "\n")
    current = current_bytes.decode("utf-8-sig").replace("\r\n", "\n")
    constant = "MAX_VEHICLES = 5"
    message = 'raise ConfigError("플릿에는 1~5대의 차량을 등록할 수 있습니다.")'
    if before.count(constant) != 1 or before.count(message) != 1:
        raise RuntimeError("The preserved source is not the known five-vehicle version")
    expected = before.replace(constant, "MAX_VEHICLES = 100", 1).replace(
        message, 'raise ConfigError(f"플릿에는 1~{MAX_VEHICLES}대의 차량을 등록할 수 있습니다.")', 1)
    if current != expected:
        raise RuntimeError("Fleet changes extend beyond the approved limit/error text; refusing rebase")
    return "".join(difflib.unified_diff(before.splitlines(True), current.splitlines(True),
                                        fromfile="fleet_before.py", tofile="evsim/fleet.py"))


def checked_sources(experiment, fleet_before_sha, fleet_after_sha):
    fleet_keys = [key for key in experiment["source_sha256"] if key.replace("\\", "/") == "evsim/fleet.py"]
    if len(fleet_keys) != 1:
        raise RuntimeError("The saved experiment must contain exactly one fleet source hash")
    fleet_key = fleet_keys[0]
    if experiment["source_sha256"][fleet_key] != fleet_before_sha:
        raise RuntimeError("Saved fleet hash does not match the preserved original")
    verified = {}
    for name, expected in experiment["source_sha256"].items():
        actual = sha(workspace_source(name).read_bytes())
        if actual != (fleet_after_sha if name == fleet_key else expected):
            raise RuntimeError(f"Another recorded source changed: {name}")
        verified[name] = actual
    actual_calibration = {p.name: sha(p.read_bytes()) for p in sorted((ROOT / "calibration").glob("*.json"))}
    if actual_calibration != experiment["calibration_sha256"]:
        raise RuntimeError("Calibration changed; this registration-only migration is not applicable")
    return fleet_key, verified, actual_calibration


def upgrade_identity(experiment, experiment_bytes):
    return dict(version="durable_execution_v1", original_protocol_signature=experiment["signature"],
        original_experiment_sha256=sha(experiment_bytes),
        source_sha256={name: sha(workspace_source(name).read_bytes()) for name in DURABLE_SOURCES},
        numerical_policy=experiment["drive_policy"],
        physical_equations_changed=False, observer_parameters_changed=False)


def prepare(output, before_path, evidence):
    old_exp_path, old_upgrade_path = evidence / "experiment_before.json", evidence / "durable_upgrade_before.json"
    # Once evidence exists it is the immutable source, even after the first
    # active JSON has been replaced and the process exits before the second.
    old_exp_bytes = old_exp_path.read_bytes() if old_exp_path.exists() else (output / "experiment_config.json").read_bytes()
    old_upgrade_bytes = old_upgrade_path.read_bytes() if old_upgrade_path.exists() else (output / "durable_upgrade.json").read_bytes()
    before_bytes = before_path.read_bytes()
    after_bytes = (ROOT / "evsim/fleet.py").read_bytes()
    diff = allowed_fleet_change(before_bytes, after_bytes)
    old_exp, old_upgrade = read_json(old_exp_bytes), read_json(old_upgrade_bytes)
    fleet_key, verified, calibration = checked_sources(old_exp, sha(before_bytes), sha(after_bytes))
    old_identity = upgrade_identity(old_exp, old_exp_bytes)
    if any(old_upgrade.get(key) != value for key, value in old_identity.items()) or old_upgrade.get("signature") != digest(old_identity):
        raise RuntimeError("Existing durable execution metadata differs from the original guarded identity")

    new_exp = deepcopy(old_exp)
    new_exp["source_sha256"][fleet_key] = sha(after_bytes)
    update = dict(migration_id=MIGRATION_ID, kind="nonphysical_fleet_registration_limit",
        source=fleet_key, previous_sha256=sha(before_bytes), current_sha256=sha(after_bytes),
        previous_limit=5, current_limit=100,
        permitted_changes=["MAX_VEHICLES constant", "matching validation error text"],
        historical_protocol_signature=old_exp["signature"], original_signature_retained_as_historical=True,
        physical_configuration_unchanged=True, calibration_unchanged=True,
        runtime_and_observer_sources_unchanged=True,
        effective_execution_identity="New process starts; the current process retains its recorded identity",
        evidence_directory=str(evidence.relative_to(output)).replace("\\", "/"))
    updates = new_exp.setdefault("nonphysical_source_updates", [])
    if not isinstance(updates, list) or any(item.get("migration_id") == MIGRATION_ID for item in updates):
        raise RuntimeError("Unexpected pre-existing migration ledger entry")
    updates.append(update)
    new_exp_bytes = encoded(new_exp)
    identity = upgrade_identity(new_exp, new_exp_bytes)
    new_upgrade = deepcopy(old_upgrade)
    new_upgrade.update(identity)
    new_upgrade["signature"] = digest(identity)
    new_upgrade_bytes = encoded(new_upgrade)

    payloads = {"experiment_before.json": old_exp_bytes, "durable_upgrade_before.json": old_upgrade_bytes,
                "experiment_after.json": new_exp_bytes, "durable_upgrade_after.json": new_upgrade_bytes,
                "fleet_before.py": before_bytes, "fleet_after.py": after_bytes,
                "fleet_allowed.diff": diff.encode("utf-8")}
    for name, payload in payloads.items():
        preserve_once(evidence / name, payload)
    return dict(schema_version=1, migration_id=MIGRATION_ID, state="prepared",
        created_at=datetime.now(timezone.utc).isoformat(), output_directory=str(output),
        evidence_sha256={name: sha(value) for name, value in payloads.items()},
        active_files={"experiment_config.json": {"before":"experiment_before.json", "after":"experiment_after.json"},
                      "durable_upgrade.json": {"before":"durable_upgrade_before.json", "after":"durable_upgrade_after.json"}},
        fleet_source=update, verified_current_source_sha256=verified,
        verified_calibration_sha256=calibration,
        previous_execution_signature=old_upgrade["signature"], current_execution_signature=new_upgrade["signature"],
        journal_signature_inputs_changed=False, checkpoints_or_archives_modified=False)


def apply_migration(output, before_path):
    output, before_path = Path(output).resolve(), Path(before_path).resolve()
    if not output.is_relative_to(ROOT / "outputs") or not output.is_dir():
        raise RuntimeError("Select an existing experiment under project outputs")
    if not before_path.is_relative_to(ROOT) or not before_path.is_file():
        raise RuntimeError("The preserved fleet source must be inside this project")
    evidence = output / "private/provenance_migrations" / MIGRATION_ID
    with migration_lock(evidence):
        plan_path = evidence / "migration.json"
        if plan_path.exists():
            plan = read_json(plan_path.read_bytes())
            if plan.get("migration_id") != MIGRATION_ID or plan.get("output_directory") != str(output):
                raise RuntimeError("Migration plan belongs to a different experiment")
            for name, expected in plan["evidence_sha256"].items():
                if sha((evidence / name).read_bytes()) != expected:
                    raise RuntimeError(f"Migration evidence was modified: {name}")
            old_exp = read_json((evidence / "experiment_before.json").read_bytes())
            before_bytes, after_bytes = (evidence / "fleet_before.py").read_bytes(), (ROOT / "evsim/fleet.py").read_bytes()
            if sha(after_bytes) != plan["fleet_source"]["current_sha256"]:
                raise RuntimeError("Fleet source bytes changed after staging; preserving active metadata")
            allowed_fleet_change(before_bytes, after_bytes)
            checked_sources(old_exp, sha(before_bytes), sha(after_bytes))
            identity = upgrade_identity(old_exp, (evidence / "experiment_before.json").read_bytes())
            old_upgrade = read_json((evidence / "durable_upgrade_before.json").read_bytes())
            if digest(identity) != old_upgrade["signature"]:
                raise RuntimeError("Durable runtime changed after this migration was staged")
        else:
            plan = prepare(output, before_path, evidence)
            atomic_bytes(plan_path, encoded(plan))

        for active_name, variants in plan["active_files"].items():
            active = output / active_name
            previous, following = (evidence / variants["before"]).read_bytes(), (evidence / variants["after"]).read_bytes()
            current = active.read_bytes()
            if current == following:
                continue
            if current != previous:
                raise RuntimeError(f"Unrecognized active metadata bytes; refusing overwrite: {active_name}")
            atomic_bytes(active, following)

        # This guarded function checks the actual code/calibration and new pair.
        # It neither starts a simulation nor accesses an observation/history DB.
        from tools.run_saved_study import execution_policy
        new_exp = read_json((output / "experiment_config.json").read_bytes())
        actual_signature = execution_policy(output, new_exp)
        if actual_signature != plan["current_execution_signature"]:
            raise RuntimeError("Rebased metadata did not pass the existing execution guard")
        plan.update(state="committed", committed_at=datetime.now(timezone.utc).isoformat(),
                    execution_policy_verified=True)
        atomic_bytes(plan_path, encoded(plan))
        return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fleet-before", type=Path, default=DEFAULT_BEFORE)
    args = parser.parse_args(argv)
    plan = apply_migration(args.output, args.fleet_before)
    print(json.dumps({key:plan[key] for key in (
        "migration_id", "state", "current_execution_signature", "execution_policy_verified",
        "journal_signature_inputs_changed", "checkpoints_or_archives_modified")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
