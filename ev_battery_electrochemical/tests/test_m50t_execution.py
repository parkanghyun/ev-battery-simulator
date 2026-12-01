"""Execution policy unit checks; no battery or numerical solve is constructed."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from echem import m50t_execution as execution


class M50TExecutionTests(unittest.TestCase):
    def test_policy_type_and_explicit_missing_compiler(self):
        for value in (1,0,None,"true","False"):
            with self.assertRaises(ValueError):
                execution.resolve_compile_policy(value)
        with patch.object(execution.shutil,"which",return_value=None):
            self.assertFalse(execution.resolve_compile_policy("auto")["compile_solver"])
            self.assertFalse(execution.resolve_compile_policy(False)["compile_solver"])
            with self.assertRaises(RuntimeError):execution.resolve_compile_policy(True)

    def test_native_cache_is_host_namespaced_and_does_not_nest(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch.dict(os.environ,{"PYBAMM_CASADI_AOT_CACHE":temporary}), \
             patch.object(execution.shutil,"which",return_value="gcc"), \
             patch.object(execution,"_runtime_identity",return_value={"cpu":"test","gcc":"v1"}), \
             patch.object(execution,"_MANAGED_CACHE",None),patch.object(execution,"_MANAGED_ROOT",None):
            policy=execution.resolve_compile_policy("auto")
            self.assertTrue(policy["compile_solver"])
            self.assertEqual(Path(policy["cache_directory"]).parent,Path(temporary).resolve())
            self.assertTrue(Path(policy["cache_directory"]).name.startswith("m50t_"))
            execution.activate_compile_policy(policy)
            again=execution.resolve_compile_policy("auto")
            self.assertEqual(again["cache_directory"],policy["cache_directory"])
            self.assertEqual(os.environ["PYBAMM_CASADI_AOT_CACHE"],policy["cache_directory"])

    def test_changed_cpu_runtime_fails_closed(self):
        with patch.object(execution.shutil,"which",return_value="gcc"), \
             patch.object(execution,"_runtime_identity",return_value={"cpu":"original"}):
            policy=execution.resolve_compile_policy(True)
        with patch.object(execution.shutil,"which",return_value="gcc"), \
             patch.object(execution,"_runtime_identity",return_value={"cpu":"different"}):
            with self.assertRaises(RuntimeError):execution.activate_compile_policy(policy)

    def test_bad_cache_fingerprint_rejected(self):
        with patch.object(execution.shutil,"which",return_value="gcc"), \
             patch.object(execution,"_runtime_identity",return_value={"cpu":"test"}):
            policy=execution.resolve_compile_policy(True)
            policy["cache_fingerprint"]="0"*64
            with self.assertRaises(ValueError):execution.activate_compile_policy(policy)

    def test_vm_does_not_activate_native_cache(self):
        with patch.object(execution.shutil,"which") as compiler:
            execution.activate_compile_policy({"compile_solver":False})
            compiler.assert_not_called()

    def test_silent_fallback_and_unexpected_native_rejected(self):
        function=Mock()
        template=SimpleNamespace(prototype=SimpleNamespace(simulation=SimpleNamespace(
            solver=SimpleNamespace(_setup={"rootfn_casadi":function}))),observer=function,temperature=function)
        function.class_name.return_value="SXFunction"
        with self.assertRaises(RuntimeError):
            execution.verify_template_backend(template,{"compile_solver":True,"solver_backend":"casadi_aot"})
        function.class_name.return_value="External"
        receipt=execution.verify_template_backend(template,{"compile_solver":True,"solver_backend":"casadi_aot"})
        self.assertTrue(receipt["native_verified"])
        with self.assertRaises(RuntimeError):
            execution.verify_template_backend(template,{"compile_solver":False,"solver_backend":"casadi_vm"})


if __name__=="__main__":unittest.main()
