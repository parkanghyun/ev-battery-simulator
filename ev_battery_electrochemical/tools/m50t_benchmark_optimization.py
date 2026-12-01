"""Bounded864DFN comparison of VM and native IDAKLU execution on8workers.

All three variants start fresh with the same40/-20/0A three-second protocol.
Each child has at most180seconds and preserves accepted full checkpoints.
This tool never opens application histories or starts a battery cycle study.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

from m50t_benchmark_parallel import (
    ROOT, checkpoint_physics, configuration, numeric_comparison, run_variant,
    runtime_metadata, source_manifest, write_json,
)

SCRIPT = Path(__file__).resolve()
PROTOCOL = "M50T_VM_AOT_8workers_864DFN_3x1s_v1"
VARIANTS = (("vm_8", False), ("aot_8_first", True), ("aot_8_cached", True))
HEAT_KEYS = ("mean_heat_to_boundary_w_by_engine", "mean_heat_to_boundary_w_total")


def harness_sha256():
    return hashlib.sha256(SCRIPT.read_bytes()).hexdigest()


def normalized_checkpoint(checkpoint, expected_compile):
    """Keep every physical field; remove only checked backend-derived identity.

    This is an offline numerical comparison, never checkpoint migration or a
    bypass of runtime compatibility checks. Validate original corruption seals
    before normalizing a copy. The old helper already excludes execution timing
    and initial_config, which is compared explicitly by compare_runs below.
    """
    sys.path.insert(0, str(ROOT))
    from echem.checkpoint import content_hash, validate_checkpoint

    validate_checkpoint(checkpoint)
    result = checkpoint_physics(checkpoint)
    for original, cell in zip(checkpoint["cells"], result["cells"]):
        validate_checkpoint(original)
        fingerprint = original["fingerprint"]
        if original.get("fingerprint_sha256") != content_hash(fingerprint):
            raise ValueError("Original cell fingerprint hash does not match")
        normalized = copy.deepcopy(fingerprint)
        options = normalized["solver_settings"].get("options", {})
        actual = options.pop("compile", False)
        if type(actual) is not bool or actual is not expected_compile:
            raise ValueError("Cell compiler setting differs from the requested variant")
        if not isinstance(normalized.pop("shared_graph_sha256"), str):
            raise ValueError("Shared graph derived hash is missing")
        cell["fingerprint"] = normalized
        cell.pop("fingerprint_sha256")
    return result


def compare_runs(left, right, left_compile, right_compile):
    a, b = left["result"], right["result"]
    ca = json.loads((Path(left["directory"]) / "last_accepted_checkpoint.json").read_text())
    cb = json.loads((Path(right["directory"]) / "last_accepted_checkpoint.json").read_text())
    initial_a, initial_b = copy.deepcopy(ca["initial_config"]), copy.deepcopy(cb["initial_config"])
    initial_a.pop("compile_solver", None)
    initial_b.pop("compile_solver", None)
    if initial_a != initial_b:
        raise ValueError("Initial configurations differ outside the compiler option")
    pa, pb = normalized_checkpoint(ca, left_compile), normalized_checkpoint(cb, right_compile)
    fa = [cell["fingerprint"] for cell in pa["cells"]]
    fb = [cell["fingerprint"] for cell in pb["cells"]]
    if fa != fb:
        raise ValueError("Cell fingerprint physics/configuration differs after compiler-only normalization")
    if len(fa) != 864 or len(fb) != 864:
        raise ValueError("Benchmark did not retain all864 independent DFN states")
    if len(a["steps"]) != 3 or len(b["steps"]) != 3:
        raise ValueError("Benchmark did not complete its three one-second steps")
    observations = numeric_comparison(
        [a["initial_state"], *[step["state"] for step in a["steps"]]],
        [b["initial_state"], *[step["state"] for step in b["steps"]]],
    )
    physics = numeric_comparison(pa, pb)
    heat = []
    for index, (sa, sb) in enumerate(zip(a["steps"], b["steps"])):
        if (len(sa[HEAT_KEYS[0]]) != 864 or len(sb[HEAT_KEYS[0]]) != 864):
            raise ValueError("Step interval heat omits representative DFN states")
        heat.append(dict(step_index=index + 1, comparison=numeric_comparison(
            {key: sa[key] for key in HEAT_KEYS}, {key: sb[key] for key in HEAT_KEYS})))
    return dict(
        baseline=left["variant"], candidate=right["variant"],
        fingerprint_physics_exactly_equal=True,
        accepted_observables=observations, full_checkpoint_physics=physics,
        interval_heat=heat,
        total_wall_speedup=left["measurement"]["wall_seconds"] / right["measurement"]["wall_seconds"],
        integration_speedup=a["integration_wall_seconds"] / b["integration_wall_seconds"],
        warm_transition_speedup=a["warm_transition_steps_wall_seconds"] / b["warm_transition_steps_wall_seconds"],
        passed=observations["passed"] and physics["passed"] and all(h["comparison"]["passed"] for h in heat),
    )


def compact_run(run):
    result = run["result"]
    return dict(
        variant=run["variant"], requested_compile=run["requested_compile"],
        directory=run["directory"], status=result["status"], measurement=run["measurement"],
        compiler_backend_policy=result.get("execution_policy"),
        import_wall_seconds=result.get("import_wall_seconds"),
        construction_wall_seconds=result.get("construction_wall_seconds"),
        integration_wall_seconds=result.get("integration_wall_seconds"),
        warm_transition_steps_wall_seconds=result.get("warm_transition_steps_wall_seconds"),
        checkpoint_write_wall_seconds=result.get("checkpoint_write_wall_seconds"),
        close_wall_seconds=result.get("close_wall_seconds"),
        steps=[dict(step_index=s["step_index"], requested_current_a=s["requested_current_a"],
                    wall_seconds=s["wall_seconds"], iterations=s.get("iterations"),
                    preview_integrations=s.get("preview_integrations"),
                    max_kcl_residual_a=s.get("max_kcl_residual_a"),
                    max_common_voltage_residual_v=s.get("max_common_voltage_residual_v"),
                    parallel_timing=s.get("parallel_timing")) for s in result.get("steps", [])],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-wall-seconds", type=float, default=180.)
    args = parser.parse_args()
    if not 1 <= args.max_wall_seconds <= 180:
        parser.error("Each variant wall budget must be1..180seconds")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources, harness_hash = source_manifest(), harness_sha256()

    def frozen():
        return source_manifest() == sources and harness_sha256() == harness_hash

    config = dict(configuration(True), parallel_workers=8)
    declaration = dict(
        protocol=PROTOCOL, physical_configuration=config, full=True,
        currents_a=[40., -20., 0.], dt_s=[1., 1., 1.],
        variants=[dict(name=name, compile_solver=compile_) for name, compile_ in VARIANTS],
        max_wall_seconds_per_variant=args.max_wall_seconds,
        sources=sources, harness_sha256=harness_hash, runtime=runtime_metadata(),
        scope="Short full-pack numerical/execution comparison; not cycle, lifetime, power-controller or real-vehicle validation",
        cache_caveat="First AOT means first within this benchmark; a valid preexisting host-specific cache may already exist. No native cache is cleared or transferred.",
        checkpoint_normalization=["cell.fingerprint.solver_settings.options.compile", "cell.fingerprint.shared_graph_sha256",
                                  "cell.fingerprint_sha256", "payload seals"],
        inherited_checkpoint_exclusions=["initial_config (checked separately except compile_solver)",
                                         "zone_states.diagnostics", "last_step_diagnostics"],
        comparison_absolute_tolerance=1e-8, comparison_relative_tolerance=1e-10,
    )
    write_json(out / "protocol.json", declaration)
    runs = []
    for name, compile_ in VARIANTS:
        if not frozen():
            raise RuntimeError("Sources changed between variants; results are not comparable")
        run = run_variant(out / name, dict(config, compile_solver=compile_),
                          declaration["currents_a"], sources, args.max_wall_seconds)
        run.update(variant=name, requested_compile=compile_)
        runs.append(run)
        write_json(out / "progress.json", dict(protocol=PROTOCOL, runs=[compact_run(r) for r in runs]))
        print(json.dumps(dict(variant=name, status=run["result"]["status"],
                              wall_seconds=run["measurement"]["wall_seconds"])), flush=True)
        if run["result"]["status"] != "completed" or run["measurement"]["deadline_reached"]:
            break
    comparisons, comparison_error = [], None
    if len(runs) == 3 and all(r["result"]["status"] == "completed" for r in runs):
        try:
            for run in runs:
                policy = run["result"]["execution_policy"]
                if (policy["actual_workers"] != 8 or policy["independently_solved_cells"] != 864
                        or policy["native_threads_per_solver"] != 1):
                    raise ValueError("Variant did not execute the declared8worker/864DFN policy")
            comparisons = [compare_runs(runs[0], runs[1], False, True),
                           compare_runs(runs[0], runs[2], False, True),
                           compare_runs(runs[1], runs[2], True, True)]
        except Exception as error:
            comparison_error = dict(type=type(error).__name__, message=str(error))
    unchanged = frozen()
    passed = (len(comparisons) == 3 and all(c["passed"] for c in comparisons) and unchanged
              and all(not r["measurement"]["deadline_reached"]
                      and r["result"].get("source_hashes_unchanged") for r in runs))
    assessment = dict(
        status="passed" if passed else "incomplete_or_failed", protocol=PROTOCOL,
        source_hashes_unchanged=unchanged, comparisons=comparisons,
        comparison_error=comparison_error, runs=[compact_run(r) for r in runs],
        scope=declaration["scope"], cache_caveat=declaration["cache_caveat"],
    )
    write_json(out / "assessment.json", assessment)
    print(json.dumps(dict(status=assessment["status"], comparison_error=comparison_error,
                          comparisons=comparisons), ensure_ascii=False), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
