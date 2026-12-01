"""Separate DFN regenerative acceptance from a user's external-charge target."""
from copy import deepcopy
import json
import unittest

from evsim.battery import create_pack
from evsim.config import ROOT, ConfigError, read_config
from evsim.operating import regen_charge_limit, regen_charge_policy


class DFNRegenerationControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=read_config(ROOT/"configs/id3_dfn.json")
        cls.policy=regen_charge_policy(cls.config)

    def limit(self,soc=90,temperature=20,voltage=3.8,mode="drive",config=None):
        return regen_charge_limit(config or self.config,temperature,soc,voltage,mode,self.policy)

    def test_warm_regen_above85_does_not_depend_on_external_charge_target(self):
        values=[]
        for target in (80,85,90):
            c=deepcopy(self.config);c["battery"]["charge_target_soc_pct"]=target
            values.append(self.limit(config=c)["current_limit_a"])
            self.assertEqual(self.limit(mode="charge",config=c)["current_limit_a"],0)
        self.assertGreater(values[0],0)
        self.assertEqual(values,[values[0]]*3)
        self.assertEqual(self.limit()["soc_guard_basis"],"separate_drive_full_soc_taper")

    def test_external_charge_still_stops_at_target_and_tapers_below_it(self):
        self.assertEqual(self.limit(soc=85,mode="charge")["current_limit_a"],0)
        self.assertAlmostEqual(self.limit(soc=82.5,mode="charge")["current_limit_a"],150)
        self.assertEqual(self.limit(soc=60,temperature=-5,mode="charge")["current_limit_a"],0)
        self.assertEqual(self.limit(mode="charge")["soc_guard_basis"],"external_charge_target")

    def test_separate_full_soc_taper_is_explicit_and_does_not_cut95_to_zero(self):
        self.assertEqual(self.limit(soc=95)["soc_guard_factor"],1)
        self.assertAlmostEqual(self.limit(soc=96)["soc_guard_factor"],.8)
        self.assertGreater(self.limit(soc=96)["current_limit_a"],0)
        self.assertEqual(self.limit(soc=100)["current_limit_a"],0)
        self.assertIn("unfitted_engineering",self.policy["drive_soc_guard"]["source_kind"])

    def test_drive_voltage_permission_requires_predictive_trial_not_old_multiplier(self):
        c=deepcopy(self.config);c["battery"]["pack_max_charge_a"]=120
        for voltage in (3.8,4.165,4.18,4.21):
            limit=self.limit(soc=90,voltage=voltage)
            self.assertEqual(limit["current_limit_a"],300)
            self.assertEqual(limit["voltage_guard_factor"],1)
            self.assertEqual(limit["predictive_voltage_ceiling_v"],4.2)
            self.assertIs(limit["voltage_constraint_required"],True)
            self.assertEqual(limit["voltage_guard_basis"],"DFN_trial_endpoint_constraint_required")
            self.assertIn("provisional",limit["voltage_permission_note"])
        self.assertEqual(self.limit(soc=90,config=c)["current_limit_a"],120)

    def test_current_temperature_and_soc_limits_remain_before_predictive_trial(self):
        self.assertGreater(self.limit(soc=60,temperature=20)["current_limit_a"],
                           self.limit(soc=60,temperature=-5)["current_limit_a"])
        self.assertEqual(self.limit(soc=60,temperature=20)["current_limit_a"],
                         self.limit(soc=60,temperature=45)["current_limit_a"])

    def test_external_charge_and_rest_keep_original_proportional_voltage_guard(self):
        for mode in ("charge","rest"):
            self.assertEqual(self.limit(soc=60,voltage=4.18,mode=mode)["current_limit_a"],0)
            self.assertAlmostEqual(self.limit(soc=60,voltage=4.165,mode=mode)["current_limit_a"],30)
            external=self.limit(soc=60,mode=mode)
            self.assertIsNone(external["predictive_voltage_ceiling_v"])
            self.assertIs(external["voltage_constraint_required"],False)
            self.assertEqual(external["voltage_guard_basis"],"external_charge_target_guard")
            self.assertEqual(set(external),set(self.limit(soc=60,mode="drive")))

    def test_legacy_2rc_policy_and_shared_target_guard_are_preserved(self):
        c=read_config(ROOT/"configs/id3_realistic.json")
        policy=regen_charge_policy(c)
        self.assertEqual(policy,regen_charge_policy())
        self.assertEqual(policy["policy_id"],"approximate_temperature_soc_regen_v1")
        self.assertNotIn("drive_soc_guard",policy)
        self.assertEqual(regen_charge_limit(c,20,90,3.8,"drive",policy)["current_limit_a"],0)
        self.assertNotIn("predictive_voltage_ceiling_v",regen_charge_limit(c,20,90,3.8,"drive",policy))

    def test_missing_or_invalid_DFN_drive_guard_is_rejected(self):
        bad=deepcopy(self.policy);bad["drive_soc_guard"]["taper_start_pct"]=100
        with self.assertRaises(ConfigError):
            regen_charge_limit(self.config,20,90,3.8,"drive",bad)
        with self.assertRaises(ConfigError):
            regen_charge_limit(self.config,20,90,3.8,"drive",regen_charge_policy())

    def test_missing_or_invalid_DFN_trial_voltage_constraint_is_rejected(self):
        for value in (None,True,float("nan"),float("inf"),2.5,3.79,4.20001,"4.2"):
            bad=deepcopy(self.policy)
            bad["drive_voltage_control"]["upper_voltage_v"]=value
            with self.subTest(value=value),self.assertRaises(ConfigError):
                regen_charge_limit(self.config,20,90,3.8,"drive",bad)
        for change in ({},{"upper_voltage_v":4.2,"method":"bypass"}):
            bad=deepcopy(self.policy);bad["drive_voltage_control"]=change
            with self.assertRaises(ConfigError):
                regen_charge_limit(self.config,20,90,3.8,"drive",bad)

    def test_trial_ceiling_is_labelled_as_model_constraint_not_OEM_map(self):
        self.assertIn("NOT_OEM",self.policy["drive_voltage_control"]["source_kind"])
        self.assertEqual(self.policy["voltage_control_train_diagnosis"]["raw_source_rows_read"],60000)
        self.assertEqual(self.policy["voltage_control_train_diagnosis"]["observed_acceptance_exceeds_old_guard_by_5a_intervals"],75)

    def test_construction_evidence_uses_only_authorized_train_window(self):
        evidence=self.policy["train_observation_check"]
        self.assertEqual(evidence["time_window_s"],[0,6000])
        self.assertEqual(evidence["samples"],6001)
        self.assertGreater(evidence["SOC_bins"][2]["negative_current_samples"],0)
        self.assertGreater(evidence["SOC_bins"][3]["negative_current_samples"],0)
        self.assertIn("no current-limit fit",evidence["use"])

    def test_actual_warm_DFN_accepts_regenerative_current_at90_without_history(self):
        c=deepcopy(self.config)
        c["battery"].update(initial_soc_pct=90,initial_temperature_c=20,
                            dfn_resolution="representative")
        c["lifetime"]={"enabled":False}
        pack=create_pack(c,progress=lambda _:None)
        voltage=max(cell["voltage_v"] for cell in pack.state["cells"])
        allowed=self.limit(soc=90,voltage=voltage,config=c)
        self.assertGreater(allowed["current_limit_a"],0)
        command=pack.step_power(1,-5000,20,min_current_a=-allowed["current_limit_a"],mode="drive",
                                voltage_ceiling_v=allowed["predictive_voltage_ceiling_v"])
        self.assertLess(command["current_a"],0)
        self.assertAlmostEqual(command["actual_power_w"],-5000,delta=.01)
        self.assertGreater(pack.inner.charge_ah,0)
        self.assertEqual(pack.dfn_provenance["independently_solved_cells"],1)
        self.assertEqual(len(pack.state["cells"]),216)


if __name__=="__main__":
    unittest.main()
