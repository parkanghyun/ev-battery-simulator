"""Short LongROMPack reanchor and new-process checkpoint smoke.

One guarded 12S32P module uses 24 representative rows. Six simulated seconds
exercise time, capacity, resistance, and thermal boundary reanchors. A separate
process rebuilds the saved anchor and replays one interval. A quarter-second
corrected DFN cell checks collector boundary flux and lithium balance.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from m50t_benchmark_parallel import stop_tree, write_json
from m50t_rom_pack_probe import FAST_MESH


HORIZON_S = 2.0
STEP_S = 1.0
AMBIENT_C = 25.0
CAPACITY_RETENTION = 0.997
EXTRA_RESISTANCE_OHM = 0.0004
FINAL_RETENTION = 0.9969
FINAL_GROWTH_OHM = 0.00045
FINAL_BOUNDARY_OFFSET_C = 4.0


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def source_pack():
    from echem.m50t_pack import M50TPack

    return M50TPack(dict(series=12, parallel=32, modules=1, series_zones=3,
        series_grouping="guarded_module3", parallel_representatives=8,
        parallel_workers=1, native_batch=True, compile_solver=False,
        mesh=FAST_MESH, seed=2026, initial_soc_pct=60.0,
        initial_temperature_c=AMBIENT_C, initial_temperature_spread_c=0.0,
        initial_soc_spread_pct=0.0), progress=lambda _: None)


def collector_smoke(source):
    import numpy as np

    from echem.m50t_conservative_electrolyte import (
        ELECTROLYTE_FLUX, ORIGINAL_FLUX, conservative_template_from,
    )
    from echem.m50t_rom import _symbolic_template

    original = source.engines[0].template
    corrected = conservative_template_from(original)
    scale = source.initial_representatives[0]["capacity_scale"]
    cell = corrected.create_cell(capacity_scale=scale)
    functions, _ = _symbolic_template(cell)
    model = cell.simulation.built_model
    differential_count = model.len_rhs

    def point():
        solution = cell._accepted_solution
        state = np.asarray(solution.all_ys[-1], float)[:, -1:]
        inputs = np.array([cell._inputs[name] for name in corrected.input_names])
        return state, inputs

    state, inputs = point()
    initial_inventory = float(functions["_inventory"](state, inputs)[0])
    cell.step(0.25, 0.8, AMBIENT_C,
              extra_resistance_ohm=float(source.base_extra_resistance_ohm[0]))
    state, inputs = point()
    current_inventory = float(functions["_inventory"](state, inputs)[0])
    gradient = np.asarray(functions["inventory_jac"](state, inputs), float)[0, :differential_count]
    derivative = np.asarray(functions["_f"](state, inputs), float).reshape(-1)
    inventory_rate = float(gradient @ derivative)

    def flux(built_model, name):
        symbol = built_model.get_processed_variable_or_event(name)
        value = symbol.evaluate(float(cell.state["time_s"]), y=state, inputs=cell._inputs)
        return np.asarray(value, float).reshape(-1)

    raw = flux(model, ORIGINAL_FLUX)
    masked = flux(model, ELECTROLYTE_FLUX)
    original_flux = flux(original.prototype.simulation.built_model, ELECTROLYTE_FLUX)
    require(len(raw) > 2 and raw.shape == masked.shape == original_flux.shape,
            "Electrolyte flux faces do not match")
    np.testing.assert_allclose(raw, original_flux, rtol=1e-11, atol=1e-13)
    np.testing.assert_array_equal(masked[1:-1], raw[1:-1])
    np.testing.assert_array_equal(masked[[0, -1]], np.zeros(2))
    require(abs(inventory_rate) <= 1e-12, "Corrected DFN lithium derivative exceeds 1e-12 mol/s")
    require(abs(current_inventory - initial_inventory) <= 1e-10,
            "Corrected DFN short-interval lithium drift exceeds 1e-10 mol")
    return dict(duration_s=0.25, cell_current_a=0.8,
        original_collector_flux_mol_m2_s=original_flux[[0, -1]].tolist(),
        corrected_collector_flux_mol_m2_s=masked[[0, -1]].tolist(),
        interior_flux_max_difference_mol_m2_s=float(np.max(np.abs(masked[1:-1] - raw[1:-1]))),
        original_flux_function_max_difference_mol_m2_s=float(np.max(np.abs(original_flux - raw))),
        corrected_lithium_derivative_mol_s=inventory_rate,
        corrected_integrated_lithium_change_mol=current_inventory - initial_inventory)


def held_step(rom, current, retention=1.0, growth=0.0, *, dt=STEP_S, boundary_offset=0.0):
    import numpy as np

    boundary = np.linspace(24.8, 25.2, rom.batch.count) + boundary_offset
    return rom.step_current(dt, current, AMBIENT_C,
        boundary_temperatures_c=boundary, capacity_retention=retention,
        extra_resistance_ohm=growth)


def replay_observations(rom):
    state = rom.state
    batch = rom.batch.state
    return dict(time_s=state["time_s"], pack_voltage_v=state["pack_voltage_v"],
        pack_current_a=state["pack_current_a"], soc_reference_pct=state["soc_reference_pct"],
        charge_ah=state["cumulative_charge_ah"], discharge_ah=state["cumulative_discharge_ah"],
        per_row_temperature_c=batch["temperature_c"].tolist(),
        per_row_currents_a=batch["cell_current_a"].tolist(),
        per_row_lithium_mol=batch["lithium_inventory_mol"].tolist(),
        per_row_electrolyte_lithium_mol=batch["electrolyte_lithium_inventory_mol"].tolist(),
        per_row_charge_ah=batch["counters"]["charge_ah"].tolist(),
        per_row_discharge_ah=batch["counters"]["discharge_ah"].tolist(),
        per_row_accepted_steps=batch["counters"]["accepted_steps"].tolist(),
        reconstructed_full_rows=rom.batch.reconstruct_full_states().tolist(),
        reanchor_count=rom.reanchor_count)


def prepare(output, backend, source, source_digest):
    import numpy as np

    from echem.checkpoint import content_hash
    from echem.engine import AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, StepRejectedError
    from echem.m50t_long_rom import LongROMPack

    collector = collector_smoke(source)
    rom = LongROMPack.from_pack(source, backend=backend, horizon_s=HORIZON_S)
    require(rom.batch.count == 24, "Smoke requires all 24 distinct representative states")
    plan = (("initial_discharge", 12.0, 1.0, 0.0, 1.0, 0.0),
            ("initial_charge", -8.0, 1.0, 0.0, 1.0, 0.0),
            ("time_reanchor", 8.0, 1.0, 0.0, 1.0, 0.0),
            ("retention_reanchor", 10.0, CAPACITY_RETENTION, 0.0, 1.0, 0.0),
            ("resistance_reanchor", -4.0, CAPACITY_RETENTION, EXTRA_RESISTANCE_OHM, 1.0, 0.0),
            ("small_material_update", 4.0, FINAL_RETENTION, FINAL_GROWTH_OHM, 0.5, 0.0),
            ("boundary_temperature_reanchor", 4.0, FINAL_RETENTION, FINAL_GROWTH_OHM,
             0.5, FINAL_BOUNDARY_OFFSET_C))
    weights = np.array([m["parallel_multiplicity"] for m in source.mapping]).reshape(3, 8)
    history = []
    initial_count = rom.reanchor_count
    for name, current, retention, growth, dt, boundary_offset in plan:
        before_time = rom.state["time_s"]
        before_count = rom.reanchor_count
        differential_count = rom.batch._nd
        before_x = rom.batch.reconstruct_full_states()[:, :differential_count].copy()
        state = held_step(rom, current, retention, growth, dt=dt, boundary_offset=boundary_offset)
        require(abs(state["time_s"] - before_time - dt) <= 1e-10, "ROM step clock differs")
        changed = rom.reanchor_count > before_count
        if name in ("retention_reanchor", "resistance_reanchor", "boundary_temperature_reanchor"):
            require(changed, f"Missing expected {name}")
        if name == "small_material_update":
            require(not changed, "A material change inside the local envelope should reuse the anchor")
        if name == "time_reanchor":
            require(rom.reanchor_count > initial_count, "Local time horizon never reanchored")
        transfer_error = None
        electrolyte_reconstruction_error = None
        electrolyte_input_definition_change = None
        if changed:
            transfer_error = float(np.max(np.abs(rom.batch._anchor_x - before_x)))
            require(transfer_error <= 1e-9, "Reanchor changed the starting concentration or temperature state")
            receipt = rom.last_reanchor
            electrolyte_column = receipt["inventory_columns"].index("electrolyte")
            residual = np.asarray(receipt["reconstruction_inventory_residual_mol"])[:, electrolyte_column]
            definition_change = np.asarray(receipt["input_definition_inventory_change_mol"])[:, electrolyte_column]
            electrolyte_reconstruction_error = float(np.max(np.abs(residual)))
            electrolyte_input_definition_change = float(np.max(np.abs(definition_change)))
        batch = rom.batch.state
        per_zone_current = np.sum(weights * batch["cell_current_a"].reshape(3, 8), axis=1)
        kcl = float(np.max(np.abs(per_zone_current - current)))
        voltage_spread = float(np.max(np.ptp(batch["voltage_v"].reshape(3, 8), axis=1)))
        require(kcl <= source.zones[0].current_tolerance_a, "Representative circuit KCL differs")
        require(voltage_spread <= source.zones[0].voltage_tolerance_v, "Parallel voltage spread exceeds source tolerance")
        inputs = rom.batch._u
        indices = rom.batch._indices
        np.testing.assert_allclose(inputs[:, indices[AREA_INPUT]] / rom.batch.base_interfaces,
                                   retention, rtol=0, atol=1e-12)
        np.testing.assert_allclose(inputs[:, indices[CONTACT_INPUT]] - rom.batch.base_contact_ohm,
            source.base_extra_resistance_ohm + growth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(inputs[:, indices[AMBIENT_INPUT]] - 273.15,
            np.linspace(24.8, 25.2, rom.batch.count) + boundary_offset, rtol=0, atol=1e-12)
        history.append(dict(stage=name, time_s=state["time_s"], current_a=current,
            pack_voltage_v=state["pack_voltage_v"], soc_reference_pct=state["soc_reference_pct"],
            reanchor_count=rom.reanchor_count, reanchored_this_step=changed,
            max_starting_differential_state_transfer_error=transfer_error,
            max_electrolyte_reconstruction_error_mol=electrolyte_reconstruction_error,
            max_electrolyte_change_under_new_input_definition_mol=electrolyte_input_definition_change,
            kcl_residual_a=kcl, common_voltage_spread_v=voltage_spread,
            max_row_lithium_residual_mol=float(np.max(np.abs(batch["lithium_inventory_residual_mol"]))),
            capacity_retention=retention, added_contact_resistance_ohm=growth,
            boundary_offset_c=boundary_offset))

    saved = rom.checkpoint()
    snapshot = rom.runtime_snapshot()
    held_step(rom, 4.0, 0.993, FINAL_GROWTH_OHM, boundary_offset=FINAL_BOUNDARY_OFFSET_C)
    require(rom.reanchor_count > history[-1]["reanchor_count"], "Trial did not exercise a new anchor")
    rom.restore_runtime(snapshot)
    require(content_hash(rom.checkpoint()) == content_hash(saved), "Abandoned material trial changed saved ROM state")
    try:
        held_step(rom, 385.0, FINAL_RETENTION, FINAL_GROWTH_OHM,
                  boundary_offset=FINAL_BOUNDARY_OFFSET_C)
    except (StepRejectedError, ValueError):
        pass
    else:
        raise AssertionError("Out-of-range pack current was accepted")
    require(content_hash(rom.checkpoint()) == content_hash(saved), "Rejected request changed accepted ROM state")
    write_json(output / "resume_checkpoint.json", saved)
    held_step(rom, -6.0, FINAL_RETENTION, FINAL_GROWTH_OHM,
              boundary_offset=FINAL_BOUNDARY_OFFSET_C)
    write_json(output / "expected_replay.json", replay_observations(rom))
    require(content_hash(source.checkpoint()) == source_digest, "ROM smoke modified the original full DFN source")
    return dict(status="completed", source_checkpoint_sha256=source_digest,
        represented_physical_cells=384, independent_ROM_rows=24, collector=collector,
        held_current_steps=history, material_trial_rollback_exact=True,
        rejected_request_rollback_exact=True, source_checkpoint_unchanged=True)


def resume(output, backend, source, source_digest):
    import numpy as np

    from echem.checkpoint import content_hash
    from echem.m50t_long_rom import LongROMPack

    first = json.loads((output / "prepare_result.json").read_text(encoding="utf-8"))
    require(first["source_checkpoint_sha256"] == source_digest, "Fresh source identity differs across processes")
    checkpoint = json.loads((output / "resume_checkpoint.json").read_text(encoding="utf-8"))
    rom = LongROMPack.from_pack(source, backend=backend, horizon_s=HORIZON_S, checkpoint=checkpoint)
    held_step(rom, -6.0, FINAL_RETENTION, FINAL_GROWTH_OHM,
              boundary_offset=FINAL_BOUNDARY_OFFSET_C)
    actual = replay_observations(rom)
    expected = json.loads((output / "expected_replay.json").read_text(encoding="utf-8"))
    require(actual.keys() == expected.keys(), "Restart changed observation keys")
    maximum_errors = {}
    for key in expected:
        a, b = np.asarray(actual[key], float), np.asarray(expected[key], float)
        limit = 1e-9 if key == "reconstructed_full_rows" else 1e-11
        np.testing.assert_allclose(a, b, rtol=0, atol=limit, err_msg=key)
        maximum_errors[key] = float(np.max(np.abs(a - b)))
    require(content_hash(source.checkpoint()) == source_digest, "ROM restart changed original DFN source")
    return dict(status="completed", new_process_checkpoint_replay_passed=True,
        maximum_errors=maximum_errors, source_checkpoint_unchanged=True)


def child(output, backend, stage):
    from echem.checkpoint import content_hash

    started = time.perf_counter()
    source = None
    try:
        source = source_pack()
        task = prepare if stage == "prepare" else resume
        result = task(output, backend, source, content_hash(source.checkpoint()))
    except Exception as error:
        result = dict(status="failed", error_type=type(error).__name__, message=str(error),
                      traceback=traceback.format_exc())
    finally:
        if source is not None:
            source.close()
    result.update(backend=backend, wall_seconds=time.perf_counter() - started)
    write_json(output / f"{stage}_result.json", result)
    return 0 if result["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("casadi", "jax_cpu", "jax_gpu"), default="casadi")
    parser.add_argument("--max-wall-seconds", type=float, default=90.0)
    parser.add_argument("--child-stage", choices=("prepare", "resume"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.child_stage:
        return child(output, args.backend, args.child_stage)
    if not 15 <= args.max_wall_seconds <= 120:
        parser.error("Shared two-process wall limit must be between 15 and 120 seconds")
    if args.backend == "jax_gpu":
        from echem.m50t_rom_array_backend import require_jax_gpu
        try:
            require_jax_gpu()
        except (ImportError, RuntimeError) as error:
            parser.error(str(error))
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    options = (dict(start_new_session=True) if os.name == "posix" else
               dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP))
    deadline = time.monotonic() + args.max_wall_seconds
    statuses = {}
    for stage in ("prepare", "resume"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            statuses[stage] = "deadline"
            break
        with (output / f"{stage}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, str(SCRIPT), "--output", str(output),
                "--backend", args.backend, "--child-stage", stage], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, **options)
            try:
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                stop_tree(process, force=True)
                process.wait(timeout=5)
                statuses[stage] = "deadline"
                break
            except BaseException:
                stop_tree(process, force=True)
                process.wait(timeout=5)
                raise
        statuses[stage] = "completed" if code == 0 else "failed"
        if code:
            break
    passed = statuses == {"prepare": "completed", "resume": "completed"}
    summary = dict(status="completed" if passed else "failed", backend=args.backend, stages=statuses,
        source="guarded 12S32P module, 24 independently evolved ROM rows", complete_cycles=0)
    write_json(output / "assessment.json", summary)
    print(json.dumps(summary))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
