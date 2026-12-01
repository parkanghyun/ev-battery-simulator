"""Explicit parameter provenance and a deliberately named LG M50 test fixture.

Custom cell manifests contain the complete parameter dictionary. They never
inherit an M50 geometry or a nominal capacity implicitly. Functions are selected
from an explicit registry rather than evaluating code supplied in JSON.
"""

from __future__ import annotations

import inspect
import hashlib
import json
import linecache
import math
from collections import OrderedDict
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pybamm

from .checkpoint import content_hash, finite_json


FIXTURE_CELL_NAME = "LG_M50_validation_fixture"

# Cache only source text. Executable code, mutable defaults, closures and
# referenced module constants are still traversed on every parameter hash.
_CACHE_LOCK = threading.RLock()
_SOURCE_TEXT_CACHE = OrderedDict()
_SOURCE_FILE_DIGESTS = OrderedDict()
_SOURCE_CACHE_LIMIT = 512
_SOURCE_FILE_LIMIT = 128


def _bounded_put(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _code_content(code: types.CodeType) -> dict:
    constants = []
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            constants.append({"code": _code_content(item)})
        elif item is None or isinstance(item, (str, bool, int, float)):
            constants.append(item)
        elif isinstance(item, bytes):
            constants.append({"bytes_hex": item.hex()})
        elif isinstance(item, tuple):
            constants.append(_value_content(item))
        else:
            raise ValueError(f"Unsupported callable constant: {type(item).__name__}")
    return {"bytecode_hex": code.co_code.hex(), "constants": constants,
            "names": list(code.co_names), "variables": list(code.co_varnames),
            "free_variables": list(code.co_freevars)}


def _inspect_source(function):
    try:
        return inspect.getsource(function).strip()
    except (OSError, TypeError):
        return None


def _source_text(function, source_context):
    """Reuse extraction only after binding a real file's entire current bytes.

    Each parameter_content invocation takes its own file snapshots. Do not use
    mtime/size as evidence of unchanged source: same-size edits with a restored
    timestamp must invalidate. Also bind current linecache contents so manual
    changes to inspect's source backing cannot silently reuse an older result.
    Wrapped and virtual/missing-file cases use plain inspect.
    """
    if "__wrapped__" in function.__dict__:
        return _inspect_source(function)
    try:
        # Ordinary Python function code already names its source. Avoid
        # repeating inspect/getmodule/stat walks for every constitutive
        # function sharing a file. Non-source filenames keep plain inspect.
        filename = function.__code__.co_filename
        if not filename.endswith((".py", ".pyw")):
            return _inspect_source(function)
        with _CACHE_LOCK:
            if filename not in source_context:
                digest = hashlib.sha256(Path(filename).read_bytes()).digest()
                previous = _SOURCE_FILE_DIGESTS.get(filename)
                if previous != digest:
                    # inspect normally invalidates on stat metadata only. Force
                    # fresh extraction on first use or a full-content change.
                    linecache.cache.pop(filename, None)
                linecache.checkcache(filename)
                lines = linecache.getlines(filename, function.__globals__)
                line_digest = hashlib.sha256("".join(lines).encode("utf-8")).digest()
                source_context[filename] = digest, line_digest
                _bounded_put(_SOURCE_FILE_DIGESTS, filename, digest, _SOURCE_FILE_LIMIT)
            key = (function.__code__, function.__code__.co_firstlineno,
                   filename, *source_context[filename])
            if key in _SOURCE_TEXT_CACHE:
                _SOURCE_TEXT_CACHE.move_to_end(key)
                return _SOURCE_TEXT_CACHE[key]
            source = _inspect_source(function)
            if source is not None:
                _bounded_put(_SOURCE_TEXT_CACHE, key, source, _SOURCE_CACHE_LIMIT)
            return source
    except (OSError, TypeError):
        return _inspect_source(function)


def _value_content(value: Any, source_context=None) -> Any:
    if source_context is None:
        source_context = {}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating, np.integer)):
        result = float(value) if isinstance(value, (float, np.floating)) else int(value)
        if not math.isfinite(result):
            raise ValueError("Parameter values must be finite")
        return result
    if isinstance(value, np.ndarray):
        return {"array": _value_content(value.tolist(), source_context), "dtype": str(value.dtype),
                "shape": list(value.shape)}
    if isinstance(value, pybamm.InputParameter):
        return {"input_parameter": value.name, "domain": list(value.domain),
                "expected_size": int(value._expected_size)}
    if isinstance(value, (list, tuple)):
        return [_value_content(item, source_context) for item in value]
    if isinstance(value, dict):
        return {str(key): _value_content(item, source_context) for key, item in sorted(value.items())}
    if inspect.isfunction(value):
        source = _source_text(value, source_context)
        # Source is retained in the hashed content, together with executable code,
        # defaults, and closure values. A function's name alone is insufficient.
        result = {"function_module": value.__module__, "function_name": value.__qualname__,
                  "source": source, "code": _code_content(value.__code__),
                  "defaults": _value_content(value.__defaults__, source_context),
                  "keyword_defaults": _value_content(value.__kwdefaults__, source_context),
                  "closure": [_value_content(cell.cell_contents, source_context)
                              for cell in (value.__closure__ or ())]}
        # A custom function may read numeric module constants. Bind those values
        # as well; module implementation versions are bound by runtime metadata.
        globals_used = {}
        for name in value.__code__.co_names:
            item = value.__globals__.get(name)
            if item is not None and isinstance(item, (str, bool, int, float, np.ndarray)):
                globals_used[name] = _value_content(item, source_context)
        result["global_constants"] = globals_used
        return result
    raise ValueError(f"Cannot fingerprint parameter type {type(value).__name__}")


def parameter_content(parameter_values: pybamm.ParameterValues) -> dict:
    if not isinstance(parameter_values, pybamm.ParameterValues):
        raise TypeError("parameter_values must be an actual pybamm.ParameterValues")
    source_context = {}
    return {key: _value_content(value, source_context) for key, value in sorted(parameter_values.items())}


def parameter_hash(parameter_values: pybamm.ParameterValues) -> str:
    return content_hash(parameter_content(parameter_values))


def bind_identity(parameter_values: pybamm.ParameterValues, identity: dict) -> dict:
    """Bind a human-readable identity to the actual supplied parameter contents."""
    if not isinstance(identity, dict):
        raise ValueError("A cell identity with cell_name and provenance is required")
    result = dict(identity)
    if not isinstance(result.get("cell_name"), str) or not result["cell_name"].strip():
        raise ValueError("identity.cell_name is required")
    if not result.get("provenance"):
        raise ValueError("identity.provenance is required")
    if result.get("validation_fixture") and result["cell_name"] != FIXTURE_CELL_NAME:
        raise ValueError(f"The built-in validation fixture must be named {FIXTURE_CELL_NAME}")
    actual = parameter_hash(parameter_values)
    if result.get("parameter_sha256") not in (None, actual):
        raise ValueError("Identity parameter_sha256 does not match supplied parameters")
    result["parameter_sha256"] = actual
    result.setdefault("validation_fixture", False)
    finite_json(result)
    return result


def function_registry() -> dict:
    """Named, inspectable constitutive functions; selecting one is explicit reuse."""
    registry = {}
    for value in pybamm.ParameterValues("OKane2022").values():
        if inspect.isfunction(value):
            registry[f"pybamm:OKane2022:{value.__name__}"] = value
    return registry


def validation_fixture_parameters() -> tuple[pybamm.ParameterValues, dict]:
    """5 Ah LG M50 / OKane2022 debugging fixture. This is never LG E78."""
    parameters = pybamm.ParameterValues("OKane2022")
    identity = {"cell_name": FIXTURE_CELL_NAME, "validation_fixture": True,
                "provenance": {"parameter_set": "PyBaMM OKane2022",
                               "role": "numerical validation fixture only",
                               "pybamm_version": pybamm.__version__},
                "calibration_status": "unvalidated_for_target_cell"}
    return parameters, bind_identity(parameters, identity)


def load_parameter_manifest(path: str | Path) -> tuple[pybamm.ParameterValues, dict]:
    manifest_path = Path(path).resolve()
    with manifest_path.open(encoding="utf-8") as stream:
        document = json.load(stream, parse_constant=lambda x: (_ for _ in ()).throw(
            ValueError(f"Non-finite parameter JSON: {x}")))
    finite_json(document)
    if document.get("schema_version") != 1:
        raise ValueError("Parameter manifest schema_version must be 1")
    identity = document.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Parameter manifest needs an identity object")
    baseline = document.get("base_parameter_set")
    if baseline is not None:
        if (baseline != "OKane2022" or not identity.get("validation_fixture")
                or identity.get("cell_name") != FIXTURE_CELL_NAME):
            raise ValueError("A named baseline is permitted only for the explicit LG M50 fixture")
        values = dict(pybamm.ParameterValues("OKane2022").items())
    else:
        values = {}
    supplied = document.get("parameters")
    if not isinstance(supplied, dict) or (not supplied and not baseline):
        raise ValueError("Custom manifests must supply their full parameter dictionary")
    registry = function_registry()
    for name, value in supplied.items():
        if isinstance(value, dict):
            if set(value) != {"function"} or value["function"] not in registry:
                raise ValueError(f"Unknown registered function for parameter {name!r}")
            value = registry[value["function"]]
        elif not isinstance(value, (int, float, list, str)) or isinstance(value, bool):
            raise ValueError(f"Unsupported manifest value for parameter {name!r}")
        values[name] = value
    parameters = pybamm.ParameterValues(values)
    identity = dict(identity)
    identity["manifest_sha256"] = content_hash(document)
    return parameters, bind_identity(parameters, identity)


# A short alias is useful in CLI code, while preserving the explicit API name.
load_parameters = load_parameter_manifest
