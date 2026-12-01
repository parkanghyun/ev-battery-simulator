"""Golden compatibility checks for fast finite checkpoint validation."""
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from echem.checkpoint import (canonical_json, content_hash, finite_json,
                              seal_checkpoint, validate_checkpoint, write_checkpoint)


def reference(value, path="root"):
    """Unchanged pre-optimization validator used as an independent oracle."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite checkpoint number at {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            reference(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string checkpoint key at {path}")
            reference(item, f"{path}.{key}")
        return
    raise ValueError(f"Non-JSON checkpoint value at {path}: {type(value).__name__}")


def outcome(function, value, path="root"):
    try:
        function(value, path)
        return None
    except Exception as error:
        return type(error), str(error)


class FastCheckpointTests(unittest.TestCase):
    def test_randomized_valid_json_preserves_exact_canonical_bytes_and_hashes(self):
        rng = random.Random(20261105)

        def data(depth):
            if depth == 0 or rng.random() < .4:
                return rng.choice([None, True, False, 0, -123, 10**70, 0., -0.,
                                   rng.uniform(-1e8, 1e8), "한글🪫\n\"é"])
            if rng.random() < .5:
                return [data(depth-1) for _ in range(rng.randrange(8))]
            return {f"키{i}": data(depth-1) for i in range(rng.randrange(8))}

        for _ in range(300):
            value = data(4)
            self.assertIsNone(outcome(reference, value))
            self.assertIsNone(outcome(finite_json, value))
            golden = json.dumps(value, sort_keys=True, ensure_ascii=False,
                                allow_nan=False, separators=(",", ":"))
            self.assertEqual(canonical_json(value).encode("utf-8"), golden.encode("utf-8"))
            self.assertEqual(content_hash(value), hashlib.sha256(golden.encode("utf-8")).hexdigest())
        self.assertEqual(canonical_json([0., -0.]), "[0.0,-0.0]")

    def test_invalid_values_keep_the_original_exception_and_precise_first_path(self):
        invalid = [float("nan"), float("inf"), -float("inf"), (1.,),
                   np.array([1., 2.]), np.float32(1.), np.int64(1),
                   {1: "bad key"}, {"first": [0., {"bad": float("nan")}],
                                     "later": (1,)}]
        for bad in invalid:
            for value in (bad, {"outer": [1., bad]}):
                with self.subTest(value_type=type(bad).__name__):
                    self.assertIsNotNone(outcome(reference, value, "custom"))
                    self.assertEqual(outcome(finite_json, value, "custom"),
                                     outcome(reference, value, "custom"))

    def test_python_subclasses_and_numpy_float64_keep_the_same_acceptance(self):
        class Float(float):
            pass
        class Integer(int):
            pass
        class String(str):
            pass
        class List(list):
            pass
        class Dictionary(dict):
            pass
        for value in [Float(1.), Float("nan"), Integer(2), String("한글"),
                      List([1., -0.]), Dictionary({String("x"): Float(2.)}),
                      np.float64(1.), np.float64("nan"), np.bool_(True)]:
            with self.subTest(value_type=type(value).__name__):
                self.assertEqual(outcome(finite_json, value), outcome(reference, value))

    def test_checkpoint_seals_corruption_and_atomic_file_bytes_are_unchanged(self):
        payload = {"schema_version": 1, "cells": [{"y": [1., -0., 2.5], "yp": [0., 1.]}],
                   "label": "배터리🪫"}
        sealed = seal_checkpoint(payload)
        golden_body = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":"))
        self.assertEqual(sealed["payload_sha256"], hashlib.sha256(golden_body.encode()).hexdigest())
        self.assertIs(validate_checkpoint(sealed), sealed)
        for field, bad in [("payload_sha256", "0"*64), ("cells", [[float("nan")]])]:
            corrupted = dict(sealed, **{field: bad})
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_checkpoint(corrupted)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.json"
            write_checkpoint(path, sealed)
            golden = json.dumps(sealed, sort_keys=True, ensure_ascii=False,
                                allow_nan=False, separators=(",", ":")) + "\n"
            self.assertEqual(path.read_bytes(), golden.encode("utf-8"))
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                write_checkpoint(path, dict(sealed, cells=[float("inf")]))
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
