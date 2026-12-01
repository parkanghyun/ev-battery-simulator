"""Explicit native/VM execution policy; no changes to DFN physics or tolerances.

``compile_solver`` is False, True, or "auto" (default). Auto chooses native only
when GCC exists; a selected native backend must really compile or construction
fails. ``PYBAMM_CASADI_AOT_CACHE`` is treated as a *root*, with a CPU/runtime/GCC
fingerprint subdirectory appended; old unqualified binaries are never reused.
The parent resolves once, compiles first, then passes this policy to workers.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

_MANAGED_CACHE = None
_MANAGED_ROOT = None


def _runtime_identity(compiler):
    cpu = dict(machine=platform.machine(), processor=platform.processor(),
               identifier=os.environ.get("PROCESSOR_IDENTIFIER", ""))
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        first = cpuinfo.read_text(encoding="utf-8").split("\n\n", 1)[0]
        entries = dict(line.split(":", 1) for line in first.splitlines() if ":" in line)
        selected = {key.strip(): value.strip() for key, value in entries.items()
                    if key.strip() in {"vendor_id", "cpu family", "model", "model name", "stepping", "flags", "Features"}}
        cpu["cpu_features"] = selected
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True,
                             check=True, timeout=5).stdout.strip()
    return dict(schema="M50T_host_native_cache_v1", cpu=cpu,
        system=platform.system(), machine=platform.machine(),
        python=list(sys.version_info[:3]), implementation=platform.python_implementation(),
        packages={name: importlib.metadata.version(name)
                  for name in ("pybamm", "casadi", "pybammsolvers")},
        compiler=str(Path(compiler).resolve()), compiler_version=version,
        flags=["-O3", "-march=native", "-fPIC"])


def resolve_compile_policy(requested="auto"):
    if type(requested) is not bool and requested != "auto":
        raise ValueError("compile_solver must be a bool or 'auto'")
    compiler = shutil.which("gcc")
    enabled = compiler is not None if requested == "auto" else requested
    if enabled and compiler is None:
        raise RuntimeError("compile_solver=True requires GCC; no VM fallback was requested")
    result = dict(requested=requested, compile_solver=enabled,
                  solver_backend="casadi_aot" if enabled else "casadi_vm",
                  cache_directory=None, cache_fingerprint=None,
                  cache_root_environment_semantics="root_plus_CPU_runtime_compiler_subdirectory",
                  fallback_policy="fail_closed_after_native_selected", native_verified=False)
    if not enabled:
        return result
    runtime = _runtime_identity(compiler)
    key = hashlib.sha256(json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    external = os.environ.get("PYBAMM_CASADI_AOT_CACHE")
    root = (_MANAGED_ROOT if external is not None and external == _MANAGED_CACHE else external)
    root = Path(root).expanduser() if root else Path.home() / ".cache/ev_battery_simulator/casadi_aot"
    root = root.resolve()
    result.update(cache_directory=str(root / ("m50t_" + key)), cache_root=str(root),
                  cache_fingerprint=key, native_runtime=runtime)
    return result


def activate_compile_policy(policy):
    """Use the parent's resolved cache verbatim; never re-resolve in a worker."""
    global _MANAGED_CACHE, _MANAGED_ROOT
    if type(policy.get("compile_solver")) is not bool:
        raise ValueError("Native policy has no resolved boolean")
    if not policy["compile_solver"]:
        return
    expected = policy.get("native_runtime")
    compiler = shutil.which("gcc")
    if compiler is None or _runtime_identity(compiler) != expected:
        raise RuntimeError("Native worker CPU/runtime/compiler differs from the parent policy")
    expected_key=hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
    if policy.get("cache_fingerprint")!=expected_key:
        raise ValueError("Native cache fingerprint does not match its CPU/runtime/compiler")
    cache = Path(policy["cache_directory"])
    if not cache.is_absolute() or cache.name != "m50t_" + policy["cache_fingerprint"]:
        raise ValueError("Native cache must be an absolute fingerprinted directory")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["PYBAMM_CASADI_AOT_CACHE"] = str(cache)
    _MANAGED_CACHE, _MANAGED_ROOT = str(cache), policy["cache_root"]


def verify_template_backend(template, policy):
    """PyBaMM warns and silently returns VM functions on AOT failure; reject it."""
    root = template.prototype.simulation.solver._setup.get("rootfn_casadi")
    actual = root.class_name() if root is not None else None
    observer_class=template.observer.class_name()
    temperature_class=template.temperature.class_name()
    expected_native = policy["compile_solver"]
    if any((name=="External")!=expected_native for name in (actual,observer_class,temperature_class)):
        raise RuntimeError("Selected M50T native/VM backend differs from the actual solver: " + str(actual))
    return dict(solver_backend=policy["solver_backend"], root_function_class=actual,
                observer_function_class=observer_class,temperature_function_class=temperature_class,
                backend_verified=True,native_verified=expected_native)


def public_execution_policy(policy, receipts):
    result = copy.deepcopy(policy)
    result["template_backends"] = copy.deepcopy(receipts)
    result["native_verified"] = bool(policy["compile_solver"] and receipts
                                     and all(r["native_verified"] for r in receipts))
    return result
