"""Fork a stopped taxi study after a reviewed, numerically compatible change."""
from __future__ import annotations

import argparse
from contextlib import closing
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory


APP = "ev_battery_simulator"
ECHEM = "ev_battery_electrochemical"
WORKSPACE = Path(__file__).resolve().parents[2]
ROM_FILE = f"{ECHEM}/echem/m50t_rom.py"
ALLOWED_FILES = {ROM_FILE, f"{ECHEM}/echem/m50t_rom_pack.py",
                 f"{APP}/evsim/simulator.py", f"{APP}/evsim/operating.py"}


def _activate(root):
    sys.path[:0] = [str(root / APP), str(root / ECHEM)]


def _proof_arrays(batch):
    import numpy as np

    names = ("_basis", "_a", "_anchor_x", "_anchor_z", "_scale", "_u0", "_anchor_inventory",
             "_anchor_time", "_anchor_soc", "_anchor_temperature", "_anchor_retention", "_anchor_extra_r",
             "_domain_current_min_a", "_domain_current_max_a", "_domain_soc_radius_fraction",
             "_domain_temperature_radius_c", "_domain_max_step_s", "_domain_max_horizon_s",
             "_voltage_min_v", "_voltage_max_v", "base_interfaces", "base_contact_ohm",
             "nominal_capacity_ah", "initial_soc", "thermal_boundary_conductance_w_k")
    out = {}
    for name in names:
        array = np.ascontiguousarray(getattr(batch, name), dtype="<f8")
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite numerical operator field {name}")
        out[name] = [list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]
    return dict(operator_arrays=out, source_graph=batch.identity["source_graph_sha256"],
                input_names=list(batch._input_names), order=batch.order, rows=batch.count)


def _state_proof(plant):
    from echem.checkpoint import content_hash
    from evsim.durable_run import _json

    inner = plant.inner
    batch = inner.batch
    proof = _proof_arrays(batch)
    proof.update(reconstructed_state_sha256=content_hash(batch.reconstruct_full_states().tolist()),
                 endpoint_observations_sha256=hashlib.sha256(_json(batch.state)).hexdigest(),
                 mapping_sha256=inner.mapping_sha256)
    return proof


def _change_identity(old, new, old_sha, new_sha, paths):
    expected = copy.deepcopy(old)
    for path in paths:
        parent = expected
        for key in path[:-1]:
            parent = parent[key]
        key = path[-1]
        if parent[key] != old_sha:
            raise ValueError(f"Unexpected old identity at {path}")
        parent[key] = new_sha
    if expected != new:
        raise ValueError("Plant identity differs beyond the reviewed source SHA change")


def _migrate_pack(plant, saved, old_proof, old_sha, new_sha):
    from echem.checkpoint import content_hash, seal_checkpoint, validate_checkpoint
    from echem.m50t_rom import LocalDFNROM
    from echem.m50t_rom_reanchor_batch import _construct

    inner = plant.inner
    rom = validate_checkpoint(saved["dfn"])
    local = validate_checkpoint(rom["local"])
    anchor = rom["anchor"]
    _change_identity(saved["identity"], plant.identity, old_sha, new_sha,
                     [("origin", "source_sha256", "echem/m50t_rom.py")])
    # The source-pack origin is a content hash of its topology and metadata,
    # including the changed ROM file. Compare the preimage's unchanged fields
    # via the source/graph/operator proofs before allowing a new origin hash.
    old_inner_identity = dict(rom["identity"], origin=inner.identity["origin"],
                              initial_operator=inner.identity["initial_operator"])
    if old_inner_identity != inner.identity:
        raise ValueError("Long ROM identity differs beyond source and initial operator fingerprints")
    if _proof_arrays(inner._initial_local.batch) != old_proof["initial"]:
        raise ValueError("The new source changed the initial operator or DFN graph")

    if anchor is None:
        batch = inner._initial_local.batch
    else:
        validate_checkpoint(anchor)
        batch = _construct(anchor, inner.sources, LocalDFNROM, inner._batch_factory)
        anchor = seal_checkpoint(dict(anchor, batch_fingerprint_sha256=batch._fingerprint))
    rebuilt = _proof_arrays(batch)
    if rebuilt != {k: old_proof["active"][k] for k in rebuilt}:
        raise ValueError("The new source changed the accepted active operator or DFN graph")
    # Both initial-state and evolved-state forms are accepted by LongROMPack.
    fingerprint = (inner._initial_local._fingerprint if old_proof["initial_pack_identity"]
                   else content_hash(dict(origin_mapping=inner.mapping_sha256, operator=batch._fingerprint)))
    new_local = seal_checkpoint(dict(local, fingerprint_sha256=fingerprint))
    new_rom = seal_checkpoint(dict(rom, identity=inner.identity, anchor=anchor, local=new_local))
    return dict(saved, identity=plant.identity, dfn=new_rom)


def _proof_worker(root, request_path, response_path):
    _activate(root)
    from evsim.m50t_long_rom import M50TLongROMVehiclePack
    from evsim.durable_run import _json
    from tools.run_m50t_rom_study import frozen_sources

    request = json.loads(request_path.read_text(encoding="utf-8"))
    config, backend = request["config"], request["backend"]
    if frozen_sources(config, backend) != request["source_manifest"]:
        raise ValueError(f"Proof environment does not match its frozen manifest: {root}")
    plant = M50TLongROMVehiclePack(config, progress=lambda _: None, backend=backend)
    replies = {}
    try:
        initial = _proof_arrays(plant.inner._initial_local.batch)
        metadata = dict(plant.inner._initial_local._metadata)
        for name in ("ROM_local_graph_code_sha256", "ROM_identity"):
            metadata.pop(name)
        source_metadata_sha256 = hashlib.sha256(_json(metadata)).hexdigest()
        for key, saved in request["packs"].items():
            if saved.get("engine") != "M50TLongROMVehiclePack":
                raise ValueError("Unexpected vehicle checkpoint engine")
            original = request.get("original_proofs", {}).get(key)
            if original is not None and source_metadata_sha256 != original["source_metadata_sha256"]:
                raise ValueError("The source-pack physical metadata changed")
            updated = saved if original is None else _migrate_pack(
                plant, saved, original, request["old_rom_sha"], request["new_rom_sha"])
            if updated["identity"] != plant.identity:
                raise ValueError("Saved wrapper identity differs from the verified vehicle plant")
            plant.inner.restore_checkpoint(updated["dfn"])
            restored = plant.inner.checkpoint()
            if _json(restored) != _json(updated["dfn"]):
                raise ValueError("Checkpoint changed on cold restore")
            active = _state_proof(plant)
            if original is not None and (active != original["active"] or initial != original["initial"]):
                raise ValueError("Cold restore changed the numerical operator, DFN graph or accepted state")
            initial_pack_identity = (updated["dfn"]["anchor"] is None and
                updated["dfn"]["local"]["fingerprint_sha256"] == plant.inner._initial_local._fingerprint)
            replies[key] = dict(initial=initial, active=active,
                                source_metadata_sha256=source_metadata_sha256,
                                initial_pack_identity=initial_pack_identity,
                                **({"pack": updated} if original is not None else {}))
    finally:
        plant.close()
    response_path.write_text(json.dumps(replies, allow_nan=False), encoding="utf-8")


def _run_proof(root, temporary, request):
    incoming, outgoing = temporary / "proof_request.json", temporary / "proof_result.json"
    incoming.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--proof", str(root),
                    str(incoming), str(outgoing)], cwd=root, check=True,
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return json.loads(outgoing.read_text(encoding="utf-8"))


def _read_journal(path, manifest):
    from evsim.durable_run import STREAM_KEYS, _decode

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"Source journal integrity check failed: {path.name}")
        identity = db.execute("SELECT * FROM identity WHERE singleton=1").fetchone()
        runtime = db.execute("SELECT * FROM runtime WHERE singleton=1").fetchone()
        header = json.loads(identity["identity"])
        if (header["schema"] != 1 or header["source_manifest"] != manifest["source_manifest"] or
                identity["origin_pack_id"] != manifest["origin_pack_id"]):
            raise ValueError(f"Source journal lineage differs from its study: {path.name}")
        streams = {key: [] for key in STREAM_KEYS}
        for chunk in db.execute("SELECT * FROM chunks ORDER BY stream,start_index"):
            target = streams[chunk["stream"]]
            values = _decode(chunk["payload"], chunk["payload_sha"])
            if chunk["start_index"] != len(target) or len(values) != chunk["row_count"]:
                raise ValueError("Source journal stream contains a discontinuity")
            target.extend(values)
        decode = lambda name: _decode(runtime[name], runtime[name + "_sha"]) if runtime[name] is not None else None
        return dict(config=header["config"], retain_diagnostics=header["retain_diagnostics"],
                    initial=_decode(identity["initial_state"], identity["initial_sha"]),
                    streams=streams, state=decode("state"), result=decode("result"),
                    status=runtime["status"], summary=json.loads(runtime["summary"]),
                    revision=runtime["revision"], state_sha=runtime["state_sha"], result_sha=runtime["result_sha"])


def _validate_cursor(journal):
    state = journal["state"]
    if state is None:
        if journal["status"] != "new" or any(journal["streams"].values()):
            raise ValueError("Missing numerical state for nonempty journal")
        return
    rows = journal["streams"]["observations"]
    summary = journal["summary"]
    physical = state["pack"]["dfn"]["local"]["state"]
    def close(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
    if (not rows or rows[-1] != summary["last_observation"] or len(rows) != summary["rows"] or
            any(b["timestamp_s"] <= a["timestamp_s"] for a, b in zip(rows, rows[1:])) or
            not close(rows[-1]["timestamp_s"], journal["initial"].get("elapsed_s", 0.) + state["elapsed"]) or
            not close(state["dfn_start_time"] + state["elapsed"], physical["fields"][0]) or
            any(not close(t, physical["fields"][0]) for t in physical["batch"]["times"]) or
            state["phase_index"] != summary["phase_index"] or state["phase_elapsed"] != summary["phase_elapsed_s"]):
        raise ValueError("Saved physical clock, observer prefix and phase cursor disagree")
    if journal["result"] is not None:
        terminal = journal["result"]["final_checkpoint"]
        if terminal["pack"] != state["pack"] or terminal["observer"] != state["observer"]:
            raise ValueError("Terminal result disagrees with last accepted pack or observer")


def _reopen(journal, expected_reason):
    state, result = journal["state"], journal["result"]
    if journal["status"] == "stopped_at_limit":
        if (state is None or result is None or result["stop_reason"] != expected_reason or
                not state["phase_active"] or state["cycle_finished"] or not state["phase_terminations"]):
            raise ValueError("Only the explicitly identified active safety stop can be forked")
        term = state["phase_terminations"][-1]
        active = state["active_phase"]
        if (term["reason"] != "limit" or term["target_reached"] or term["phase"] != active["name"] or
                not math.isclose(term["duration_s"], state["phase_elapsed"], rel_tol=0, abs_tol=1e-7)):
            raise ValueError("Safety stop diagnostic does not identify the current accepted phase")
        state = dict(state, phase_terminations=state["phase_terminations"][:-1])
        return dict(journal, status="paused", state=state, result=None)
    if journal["status"] in ("running", "failed"):
        if state is None or result is not None:
            raise ValueError("Failed worker has no unambiguous accepted prefix")
        return dict(journal, status="paused")
    if journal["status"] not in ("new", "completed", "paused"):
        raise ValueError("Unrecognized source journal status")
    return journal


def migrate(source, output, old_code, new_code, *, expected_stop):
    _activate(new_code)
    from echem.checkpoint import content_hash
    from evsim.config import validate_config
    from evsim.durable_run import DurableRunJournal, _json
    from tools.run_dfn_study import (StudyLock, _archive_files, _checkpoint_from_archive,
        accepted_cycles, atomic_json, digest, file_sha, load_json, now, publish_combined)
    from tools.run_m50t_rom_study import SCHEMA, frozen_sources

    if output.exists() or not output.parent.is_dir() or output.is_relative_to(source):
        raise ValueError("Use a fresh sibling output directory")
    lock = source / "private/study_worker.lock"
    if not lock.is_file() or lock.stat().st_size == 0:
        raise ValueError("Source study worker lock is missing")
    with StudyLock(lock), TemporaryDirectory(prefix=".rom_fork_", dir=output.parent) as temp:
        temporary = Path(temp)
        manifest = load_json(source / "manifest.json")
        config = validate_config(load_json(source / "config.json"))
        worker = load_json(source / "worker_status.json")
        if (manifest["schema"] != SCHEMA or manifest["config_sha256"] != digest(config) or
                worker["status"] not in ("paused", "stopped_at_limit", "failed")):
            raise ValueError("Source is not an inactive, intact M50T ROM study")
        if worker["status"] != "paused" and worker["reason"] != expected_stop:
            raise ValueError("Worker stop reason differs from the reviewed reason")
        old_manifest = manifest["source_manifest"]
        new_manifest = frozen_sources(config, manifest["backend"])
        old_files, new_files = old_manifest["files"], new_manifest["files"]
        changed = {name for name in old_files.keys() | new_files.keys() if old_files.get(name) != new_files.get(name)}
        if (not changed or not changed <= ALLOWED_FILES or old_files.keys() != new_files.keys() or
                old_manifest["versions"] != new_manifest["versions"]):
            raise ValueError(f"Unexpected frozen source change: {sorted(changed)}")

        records = accepted_cycles(source)
        index = len(records) + 1
        if (index > manifest["target_cycles"] or worker["active_cycle"] != index or
                worker["completed_cycles"] != len(records) or
                any(record["origin_pack_id"] != manifest["origin_pack_id"] for record in records)):
            raise ValueError("Worker, completed archives and next expected cycle disagree")
        runtime = source / "private/runtime"
        paths = sorted(runtime.glob(f"cycle_{index:06d}*.sqlite3"))
        if not records and (runtime / "cycle_000000.sqlite3").is_file():
            paths.insert(0, runtime / "cycle_000000.sqlite3")
        if not paths:
            raise ValueError("No durable journal for the pending cycle")
        originals = {path.name: _read_journal(path, manifest) for path in paths}
        for journal in originals.values():
            _validate_cursor(journal)
        if worker["status"] == "stopped_at_limit" and sum(
                journal["status"] == "stopped_at_limit" for journal in originals.values()) != 1:
            raise ValueError("Could not identify exactly one stopped journal")
        journals = {name: _reopen(journal, expected_stop) for name, journal in originals.items()}
        boundary = _checkpoint_from_archive(source, len(records)) if records else None
        prefix = f"cycle_{index:06d}"
        operation_name = prefix + ("_operation.sqlite3" if manifest.get("schedule") is not None else ".sqlite3")
        operation = journals.get(operation_name)
        if operation is None:
            raise ValueError("Pending operation journal is missing")
        if boundary is not None and operation["initial"] != boundary:
            raise ValueError("Prior completed archive is not the pending cycle's initial state")
        off_park = journals.get(prefix + "_offpark.sqlite3")
        if off_park is not None and (manifest.get("schedule") is None or operation["status"] != "completed"
                or operation["result"] is None or off_park["initial"] != operation["result"]["final_checkpoint"]):
            raise ValueError("Off-park initial state differs from the completed operation checkpoint")

        packs = {}
        def register(container):
            if container and "pack" in container:
                pack = container["pack"]
                packs[content_hash(pack)] = pack
        register(boundary)
        for journal in journals.values():
            register(journal["initial"])
            register(journal["state"])
            if journal["result"] is not None:
                register(journal["result"]["final_checkpoint"])
        if not packs:
            raise ValueError("No accepted electrochemical checkpoint to verify")
        proof_request = dict(config=config, backend=manifest["backend"], packs=packs)
        old = _run_proof(old_code, temporary, dict(proof_request, source_manifest=old_manifest))
        current = _run_proof(new_code, temporary, dict(proof_request, source_manifest=new_manifest,
            original_proofs=old, old_rom_sha=old_files[ROM_FILE], new_rom_sha=new_files[ROM_FILE]))
        if set(old) != set(packs) or set(current) != set(packs):
            raise ValueError("The proof workers returned incomplete checkpoint coverage")

        def update(container):
            if container is None or "pack" not in container:
                return container
            return dict(container, pack=current[content_hash(container["pack"])]["pack"])

        staged = temporary / "study"
        staged.mkdir()
        if records:
            shutil.copytree(source / "segments", staged / "segments")
            folder = staged / "segments" / f"cycle_{len(records):06d}"
            updated_archive = records[-1]
            updated_boundary = update(boundary)
            if updated_boundary != boundary:
                name = "private/final_checkpoint.json.gz"
                with gzip.open(folder / name, "wt", encoding="utf-8", compresslevel=4) as f:
                    json.dump(updated_boundary, f, allow_nan=False, separators=(",", ":"))
                updated_archive = dict(records[-1], files=_archive_files(folder))
                unchanged = lambda record: {k: v for k, v in record["files"].items() if k != name}
                if unchanged(updated_archive) != unchanged(records[-1]):
                    raise ValueError("An unrelated completed archive artifact changed while copying")
                atomic_json(folder / "segment.json", updated_archive)
            for path in (staged / "segments").rglob("*"):
                if path.is_file():
                    with path.open("rb+") as handle:
                        os.fsync(handle.fileno())
        else:
            updated_archive = None
        copied = accepted_cycles(staged)
        expected = records[:-1] + [updated_archive] if records else []
        if copied != expected:
            raise ValueError("Completed archive lineage changed while copying")

        for name, journal in journals.items():
            initial, state, result = update(journal["initial"]), update(journal["state"]), journal["result"]
            if result is not None:
                result = dict(result, final_checkpoint=update(result["final_checkpoint"]))
            destination = DurableRunJournal(staged / "private/runtime" / name, journal["config"],
                source_manifest=new_manifest, initial_state=initial, origin_pack_id=manifest["origin_pack_id"],
                retain_diagnostics=journal["retain_diagnostics"])
            if state is not None:
                destination.save(state, journal["streams"], journal["status"], journal["summary"], result=result)
            reread = destination.load()
            if _json(reread) != _json(dict(state=state, streams=journal["streams"], result=result, status=journal["status"])):
                raise ValueError("Destination journal failed its exact accepted-prefix readback")

        receipt = dict(schema="m50t_rom_exact_state_fork_v1", source=str(source), source_study_id=manifest["study_id"],
            source_manifest_sha256=file_sha(source / "manifest.json"), original_worker_status=worker,
            changed_sources={name: dict(old=old_files[name], new=new_files[name]) for name in sorted(changed)},
            source_journals={name: dict(status=journal["status"], revision=journal["revision"],
                state_sha256=journal["state_sha"], result_sha256=journal["result_sha"],
                accepted_streams_sha256=hashlib.sha256(_json(journal["streams"])).hexdigest(),
                summary=journal["summary"]) for name, journal in originals.items()},
            checkpoint_proofs={key: dict(new_pack_sha256=content_hash(current[key]["pack"]),
                old_new_exact_numerical_proof=old[key]) for key in packs},
            completed_archives=len(copied),
            latest_archive_checkpoint=(dict(old=records[-1]["files"]["private/final_checkpoint.json.gz"],
                new=updated_archive["files"]["private/final_checkpoint.json.gz"]) if records else None),
            created_utc=now())
        new_study = dict(manifest, study_id=output.name, source_manifest=new_manifest,
            migration_receipt="private/migration_receipt.json")
        atomic_json(staged / "config.json", config)
        atomic_json(staged / "manifest.json", new_study)
        atomic_json(staged / "private/migration_receipt.json", receipt)
        atomic_json(staged / "worker_status.json", dict(worker, status="paused", reason="Verified source-version fork",
            updated_utc=now()))
        publish_combined(staged, copied, new_study, "paused", "Verified source-version fork")
        if output.exists():
            raise ValueError("The requested output appeared while verifying the fork")
        staged.rename(output)
    return dict(output=str(output), completed_cycles=len(records), active_cycle=index,
                validated_pack_checkpoints=len(packs), changed_sources=sorted(changed))


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--proof":
        _proof_worker(*(Path(value).resolve(strict=True if index < 2 else False)
                        for index, value in enumerate(sys.argv[2:])))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old-code", type=Path, required=True)
    parser.add_argument("--new-code", type=Path, default=WORKSPACE)
    parser.add_argument("--expected-stop", required=True)
    args = parser.parse_args()
    result = migrate(args.source.resolve(strict=True), args.output.resolve(), args.old_code.resolve(strict=True),
                     args.new_code.resolve(strict=True), expected_stop=args.expected_stop)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
