"""Immutable fingerprint caches must preserve mutable provenance detection."""
from concurrent.futures import ThreadPoolExecutor
import functools
import importlib.util
import inspect
import linecache
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pybamm

import echem.parameters as parameters
from echem.checkpoint import content_hash


GLOBAL_ARRAY = np.array([.25, .5])
GLOBAL_NUMBER = .125


def global_parameter(sto):
    return sto * GLOBAL_ARRAY[0] + GLOBAL_NUMBER


def original_source(function, unused_context):
    try:
        return inspect.getsource(function).strip()
    except (OSError, TypeError):
        return None


class ParameterCacheTests(unittest.TestCase):
    def setUp(self):
        for cache in (parameters._SOURCE_TEXT_CACHE, parameters._SOURCE_FILE_DIGESTS):
            cache.clear()

    def test_actual_m50t_parameter_content_and_digest_match_uncached_golden(self):
        from echem.m50t_calibrated import build_calibrated_candidate
        values, _ = build_calibrated_candidate(Path(__file__).resolve().parents[1] /
                                                "calibration/m50t_initial_state.json")
        with patch.object(parameters, "_source_text", original_source):
            golden = parameters.parameter_content(values)
            digest = parameters.parameter_hash(values)
        self.assertEqual(parameters.parameter_content(values), golden)
        self.assertEqual(parameters.parameter_hash(values), digest)
        self.assertEqual(content_hash(golden), digest)
        # A caller may mutate the returned JSON; it cannot poison a cache.
        first = parameters.parameter_content(values)
        function = next(v for v in first.values() if isinstance(v, dict) and "code" in v)
        function["code"]["names"].append("caller_poison")
        self.assertEqual(parameters.parameter_hash(values), digest)

    def test_defaults_keyword_defaults_closure_and_global_arrays_are_rechecked(self):
        def with_default(sto, coefficients=[.2]):
            return sto * coefficients[0]
        def with_keyword(sto, *, coefficients=[.3]):
            return sto * coefficients[0]
        closed = np.array([.4])
        def with_closure(sto):
            return sto * closed[0]
        for function, mutate in [
                (with_default, lambda: with_default.__defaults__[0].__setitem__(0, .21)),
                (with_keyword, lambda: with_keyword.__kwdefaults__["coefficients"].__setitem__(0, .31)),
                (with_closure, lambda: closed.__setitem__(0, .41))]:
            values = pybamm.ParameterValues({"test": function})
            before = parameters.parameter_hash(values)
            mutate()
            self.assertNotEqual(parameters.parameter_hash(values), before)
            with self.assertRaises(ValueError):
                parameters.bind_identity(values, {"cell_name": "test", "provenance": "test",
                                                   "parameter_sha256": before})
        global GLOBAL_NUMBER
        old_array, old_number = GLOBAL_ARRAY.copy(), GLOBAL_NUMBER
        try:
            values = pybamm.ParameterValues({"test": global_parameter})
            before = parameters.parameter_hash(values)
            GLOBAL_ARRAY[0] += .01
            after_array = parameters.parameter_hash(values)
            self.assertNotEqual(after_array, before)
            GLOBAL_NUMBER += .01
            self.assertNotEqual(parameters.parameter_hash(values), after_array)
        finally:
            GLOBAL_ARRAY[:] = old_array
            GLOBAL_NUMBER = old_number

    def test_same_size_source_edit_with_restored_mtime_invalidates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parameter_source.py"
            before_text = "def f(sto):\n    return sto + 1.0\n"
            after_text = "def f(sto):\n    return sto + 2.0\n"
            self.assertEqual(len(before_text), len(after_text))
            path.write_text(before_text, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("m50t_cached_source_test", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
                values = pybamm.ParameterValues({"test": module.f})
                before = parameters.parameter_hash(values)
                original_code, stat = module.f.__code__, path.stat()
                path.write_text(after_text, encoding="utf-8")
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                self.assertEqual(path.stat().st_mtime_ns, stat.st_mtime_ns)
                self.assertIs(module.f.__code__, original_code)
                self.assertNotEqual(parameters.parameter_hash(values), before)
                self.assertIn("2.0", parameters.parameter_content(values)["test"]["source"])
            finally:
                sys.modules.pop(spec.name, None)
                linecache.cache.pop(str(path), None)

    def test_source_bytes_are_read_once_per_parameter_content_and_caches_are_bounded(self):
        values = pybamm.ParameterValues({"a": global_parameter, "b": global_parameter})
        expected = parameters.parameter_hash(values)
        original = Path.read_bytes
        reads = []
        def record(path):
            reads.append(str(path))
            return original(path)
        with patch.object(Path, "read_bytes", record):
            self.assertEqual(parameters.parameter_hash(values), expected)
        self.assertEqual(reads.count(inspect.getsourcefile(global_parameter)), 1)
        with parameters._CACHE_LOCK:
            sample = type(parameters._SOURCE_TEXT_CACHE)()
            for index in range(10):
                parameters._bounded_put(sample, index, str(index), 3)
            self.assertEqual(list(sample), [7, 8, 9])

    def test_dynamic_functions_and_mutable_code_constants_are_not_stale(self):
        namespace = {}
        exec(compile("def f(sto):\n    return sto + 1\n", "<dynamic_parameter>", "exec"), namespace)
        values = pybamm.ParameterValues({"test": namespace["f"]})
        self.assertIsNone(parameters.parameter_content(values)["test"]["source"])
        with patch.object(parameters, "_source_text", original_source):
            expected = parameters.parameter_hash(values)
        self.assertEqual(parameters.parameter_hash(values), expected)
        def constant():
            return None
        mutable = [1.]
        constant.__code__ = constant.__code__.replace(co_consts=((mutable,),))
        values = pybamm.ParameterValues({"test": constant})
        before = parameters.parameter_hash(values)
        mutable[0] = 2.
        self.assertNotEqual(parameters.parameter_hash(values), before)

    def test_wrapped_source_changes_and_concurrent_readers_remain_visible(self):
        def first(sto):
            return sto + 1.
        def second(sto):
            return sto + 2.
        @functools.wraps(first)
        def wrapper(sto):
            return first(sto)
        values = pybamm.ParameterValues({"test": wrapper})
        before = parameters.parameter_hash(values)
        wrapper.__wrapped__ = second
        after = parameters.parameter_hash(values)
        self.assertNotEqual(after, before)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(lambda _: parameters.parameter_hash(values), range(20))),
                             [after] * 20)


if __name__ == "__main__":
    unittest.main()
