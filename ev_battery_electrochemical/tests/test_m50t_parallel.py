"""Short independent serial/process equivalence and transaction-boundary checks.

Only four DFN states are integrated. These tests do not change coefficients,
mesh or tolerances and do not validate a vehicle or a battery lifetime.
"""
import concurrent.futures
import copy
import multiprocessing
import time
import unittest
from unittest.mock import patch

import numpy as np

from echem.m50t_pack import M50TPack


class M50TParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=dict(series=4,parallel=4,modules=1,series_zones=2,
            parallel_representatives=2,parallel_workers=1,initial_soc_pct=63.4,
            initial_soc_spread_pct=.15,initial_temperature_c=25.,seed=42)
        cls.serial=M50TPack(cls.config,progress=lambda _:None)
        cls.start_checkpoint=cls.serial.checkpoint()
        try:
            # The saved initial physical state must win over a new UI request;
            # worker count is an execution choice and must remain the new one.
            cls.parallel=M50TPack(dict(cls.config,parallel_workers=2,
                initial_soc_pct=88.,initial_temperature_c=10.),
                checkpoint=cls.start_checkpoint,progress=lambda _:None)
        except BaseException:
            cls.serial.close()
            raise
        cls.serial_origin=cls.serial.runtime_snapshot()
        cls.parallel_origin=cls.parallel.runtime_snapshot()

    @classmethod
    def tearDownClass(cls):
        try:cls.parallel.close()
        finally:cls.serial.close()

    def setUp(self):
        self.serial.restore_runtime(self.serial_origin)
        self.parallel.restore_runtime(self.parallel_origin)

    def assert_physical_equal(self,a,b):
        self.assertEqual(a.signature,b.signature)
        self.assertEqual(a.mapping,b.mapping)
        self.assertEqual(a.mapping_sha256,b.mapping_sha256)
        left,right=a.state,b.state
        for key in ("time_s","pack_voltage_v","pack_current_a","soc_reference_pct",
                    "cumulative_charge_ah","cumulative_discharge_ah","age_days","efc"):
            self.assertAlmostEqual(left[key],right[key],places=10,msg=key)
        np.testing.assert_allclose(left["group_voltages_v"],right["group_voltages_v"],rtol=0,atol=1e-10)
        for x,y in zip(left["cells"],right["cells"],strict=True):
            for key in ("voltage_v","current_a","temperature_c","soc_pct","capacity_ah"):
                self.assertAlmostEqual(x[key],y[key],places=10,msg=key)
        # No averaged state or reconstructed SOC may replace the full saved DAE.
        ca,cb=a.checkpoint(),b.checkpoint()
        for x,y in zip(ca["cells"],cb["cells"],strict=True):
            self.assertEqual(x["fingerprint"],y["fingerprint"])
            self.assertEqual(x["inputs"],y["inputs"])
            self.assertEqual(x["counters"],y["counters"])
            self.assertEqual(x["time_s"],y["time_s"])
            np.testing.assert_allclose(x["y"],y["y"],rtol=1e-12,atol=1e-11)
            np.testing.assert_allclose(x["yp"],y["yp"],rtol=1e-12,atol=1e-11)
        for key in ("capacity_retention","resistance_growth_ohm","last_boundary_c"):
            np.testing.assert_array_equal(ca[key],cb[key])

    def test_10_serial_and_two_workers_preserve_current_heat_and_full_state(self):
        self.assertEqual(self.serial.execution_policy["workers"],1)
        self.assertEqual(self.parallel.execution_policy["workers"],2)
        self.assertEqual(self.parallel.initial_config["initial_soc_pct"],63.4)
        self.assertEqual(self.parallel.initial_config["initial_temperature_c"],25.)
        self.assert_physical_equal(self.serial,self.parallel)
        for current in (4.,-2.,.058626):
            with self.subTest(current_a=current):
                kwargs=dict(capacity_retention=.995,extra_resistance_ohm=.0001,
                            boundary_temperatures_c=[25.,25.1,25.2,25.3])
                a=self.serial.step_current(.5,current,25.,**kwargs)
                b=self.parallel.step_current(.5,current,25.,**kwargs)
                self.assert_physical_equal(self.serial,self.parallel)
                for key in ("mean_heat_to_boundary_w_total","max_kcl_residual_a",
                            "max_common_voltage_residual_v"):
                    self.assertAlmostEqual(a[key],b[key],places=10,msg=key)
                np.testing.assert_allclose(a["mean_heat_to_boundary_w_by_engine"],
                                           b["mean_heat_to_boundary_w_by_engine"],rtol=1e-11,atol=1e-10)

    def test_20_one_to_two_to_one_checkpoint_continuation(self):
        self.parallel.step_current(.5,2.,25.)
        checkpoint=self.parallel.checkpoint()
        restored=M50TPack(dict(self.config,initial_soc_pct=82.,initial_temperature_c=5.),
                         checkpoint=checkpoint,progress=lambda _:None)
        try:
            self.assertEqual(restored.execution_policy["workers"],1)
            self.assertEqual(restored.initial_config["initial_soc_pct"],63.4)
            self.assert_physical_equal(self.parallel,restored)
            self.parallel.step_current(.5,-1.,25.)
            restored.step_current(.5,-1.,25.)
            self.assert_physical_equal(self.parallel,restored)
        finally:restored.close()

    def test_30_rejected_request_does_not_advance_physical_state(self):
        self.parallel.step_current(.25,1.,25.)
        before=self.parallel.checkpoint()
        pool=self.parallel._pool
        with self.assertRaises((ValueError,RuntimeError)):
            self.parallel.step_current(1.,100.,25.)
        self.assertEqual(before,self.parallel.checkpoint())
        self.assertIs(self.parallel._pool,pool)
        self.assertEqual(self.parallel.step_current(.25,1.,25.)["time_s"],.5)

    def test_90_completed_first_batch_cannot_commit_if_another_worker_crashes(self):
        self.parallel.step_current(.25,1.,25.)
        before=self.parallel.checkpoint()
        pool=self.parallel._pool
        pids=set(pool.process_ids)
        self.assertEqual(len(pids),2)
        first=[]
        real_submit=pool._executors[0].submit
        def record_first(*args,**kwargs):
            future=real_submit(*args,**kwargs)
            first.append(future)
            return future
        failure=concurrent.futures.Future()
        failure.set_exception(RuntimeError("injected second worker crash"))
        try:
            with patch.object(pool._executors[0],"submit",side_effect=record_first), \
                 patch.object(pool._executors[1],"submit",return_value=failure):
                with self.assertRaisesRegex(Exception,"injected second worker crash"):
                    self.parallel.step_current(.5,2.,25.,capacity_retention=.9)
            self.assertTrue(first)
            # Real work in the earlier chunk finished, so this exercises the
            # all-or-nothing commit boundary rather than input validation.
            self.assertTrue(first[0].done())
            self.assertIsNone(first[0].exception())
            self.assertEqual(before,self.parallel.checkpoint())
            self.assertIsNone(self.parallel._pool)
            self.assertTrue(pool.closed)
            deadline=time.monotonic()+3
            while pids & {p.pid for p in multiprocessing.active_children()} and time.monotonic()<deadline:
                time.sleep(.05)
            self.assertFalse(pids & {p.pid for p in multiprocessing.active_children()})
        finally:self.parallel.close()


if __name__=="__main__":unittest.main()
