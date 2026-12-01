"""Power-search accuracy/cost contract using an independently solvable plant."""
import copy
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsim.config import ROOT, ConfigError, validate_config

# Importing the adapter installs the sibling electrochemical-library path.
from evsim.m50t_pack import M50TDFNPack  # noqa: F401
from evsim.dfn_controller import DFNPowerController
from evsim.battery import SimulationLimit


class AnalyticPack(DFNPowerController):
    """V=400-0.02I; exact low-current root of P=400I-0.02I² is known."""
    def __init__(self, tolerance=None):
        battery=dict(pack_max_charge_a=300.,pack_max_discharge_a=300.)
        if tolerance is not None:
            battery["dfn_power_tolerance_relative"]=tolerance
        self.full_config={"battery":battery}
        self.config=battery
        self.mode="drive"
        self.inner=SimpleNamespace(current_a=0.)
        self.clock=0.;self.charge_ah=self.discharge_ah=0.
        self.voltage=self.mean_voltage_v=400.;self.last_voltage_peak_v=4.
        self.trial_count=0

    @property
    def state(self):
        return dict(time_s=self.clock,pack_voltage_v=self.voltage,pack_current_a=self.inner.current_a,
                    charge_ah=self.charge_ah,discharge_ah=self.discharge_ah)

    def _thermal_state(self):return {}

    def _snapshot(self):
        return self.clock,self.charge_ah,self.discharge_ah,self.voltage,self.mean_voltage_v,self.inner.current_a,self.last_voltage_peak_v

    def _restore(self, saved):
        self.clock,self.charge_ah,self.discharge_ah,self.voltage,self.mean_voltage_v,self.inner.current_a,self.last_voltage_peak_v=saved

    def _held_interval(self,dt,current,ambient,command):
        self.trial_count+=1
        self.clock+=dt
        self.inner.current_a=current
        self.charge_ah+=max(-current,0.)*dt/3600
        self.discharge_ah+=max(current,0.)*dt/3600
        self.voltage=self.mean_voltage_v=400.-.02*current
        self.last_voltage_peak_v=self.voltage/100


class M50TPowerToleranceTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/"configs/m50t_dfn.json").read_text(encoding="utf-8-sig"))
        patcher=patch("evsim.dfn_controller.cooling_power",return_value={})
        patcher.start();self.addCleanup(patcher.stop)

    def test_optional_setting_accepts_bounds_without_changing_omitted_default(self):
        omitted=copy.deepcopy(self.config)
        omitted["battery"].pop("dfn_power_tolerance_relative",None)
        baseline=validate_config(omitted)
        self.assertNotIn("dfn_power_tolerance_relative",baseline["battery"])
        for tolerance in (1e-6,1e-5,1e-4,1e-3):
            c=copy.deepcopy(self.config);c["battery"]["dfn_power_tolerance_relative"]=tolerance
            self.assertEqual(validate_config(c)["battery"]["dfn_power_tolerance_relative"],tolerance)

    def test_config_rejects_invalid_values(self):
        for value in (True,False,None,"0.001",0.,1e-7,.00101,float("nan"),float("inf")):
            c=copy.deepcopy(self.config);c["battery"]["dfn_power_tolerance_relative"]=value
            with self.subTest(value=value),self.assertRaises(ConfigError):validate_config(c)

    def test_strict_default_matches_explicit_setting(self):
        implicit,explicit=AnalyticPack(),AnalyticPack(1e-6)
        a=implicit.step_power(1.,20000.,25.)
        b=explicit.step_power(1.,20000.,25.)
        self.assertEqual(a,b);self.assertEqual(implicit.state,explicit.state)

    def test_relaxed_search_uses_fewer_trials_and_bounds_signed_power_error(self):
        for target in (1000.,20000.,-1000.,-20000.):
            strict,fast=AnalyticPack(1e-6),AnalyticPack(1e-3)
            a=strict.step_power(1.,target,25.)
            b=fast.step_power(1.,target,25.)
            with self.subTest(target=target):
                self.assertLess(b["iterations"],a["iterations"])
                self.assertEqual(fast.trial_count,b["iterations"])
                self.assertLessEqual(abs(b["actual_power_w"]-target),abs(target)*1e-3)
                self.assertLessEqual(abs(a["actual_power_w"]-target),abs(target)*1e-6)
                exact=(400.-math.sqrt(400.**2-4*.02*target))/(2*.02)
                self.assertAlmostEqual(a["current_a"],exact,delta=abs(exact)*2e-6)
                self.assertFalse(b["power_limited"])
                self.assertEqual(b["accepted_power_w"],target)

    def test_trial_rollback_advances_time_and_Ah_once(self):
        for target in (20000.,-20000.):
            pack=AnalyticPack(1e-3)
            result=pack.step_power(2.,target,25.)
            self.assertGreater(result["iterations"],1)
            self.assertEqual(pack.clock,2.)
            self.assertAlmostEqual(pack.discharge_ah,max(result["current_a"],0.)*2/3600,places=14)
            self.assertAlmostEqual(pack.charge_ah,max(-result["current_a"],0.)*2/3600,places=14)

    def test_current_limited_charge_remains_explicit_at_either_tolerance(self):
        for tolerance in (1e-6,1e-3):
            pack=AnalyticPack(tolerance)
            result=pack.step_power(1.,-20000.,25.,min_current_a=-5.)
            self.assertTrue(result["power_limited"])
            self.assertEqual(result["current_a"],-5.)
            self.assertEqual(result["accepted_power_w"],result["actual_power_w"])

    def test_infeasible_discharge_restores_starting_state(self):
        pack=AnalyticPack(1e-3);before=pack.state
        with self.assertRaises(SimulationLimit):pack.step_power(1.,20000.,25.,max_current_a=1.)
        self.assertEqual(pack.state,before)

    def test_direct_invalid_policy_cannot_advance_state(self):
        for value in (True,"0.001",float("nan"),1e-7,.01):
            pack=AnalyticPack(value);before=pack.state
            with self.subTest(value=value),self.assertRaises(ValueError):pack.step_power(1.,20000.,25.)
            self.assertEqual(pack.state,before);self.assertEqual(pack.trial_count,0)

    def test_voltage_bound_still_uses_unchanged_predictive_search(self):
        pack=AnalyticPack(1e-3)
        result=pack.step_power(1.,-20000.,25.,voltage_ceiling_v=4.005)
        self.assertTrue(result["voltage_limited"])
        self.assertTrue(result["power_limited"])
        self.assertLessEqual(pack.last_voltage_peak_v,4.005+1e-8)
        self.assertEqual(pack.clock,1.)


if __name__=="__main__":unittest.main()
