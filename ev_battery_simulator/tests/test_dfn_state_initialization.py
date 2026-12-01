"""Past-input seeding cannot use validation voltage or overwrite saved states."""
from copy import deepcopy
import unittest
from evsim.config import ROOT,ConfigError,read_config
from evsim.state_initialization import dfn_pack_from_current_history
from evsim.simulator import run_simulation


class DFNStateInitializationTests(unittest.TestCase):
    def config(self):
        c=read_config(ROOT/'configs/id3_dfn.json')
        c['battery'].update(dfn_resolution='representative',initial_soc_pct=72,initial_temperature_c=20)
        c['phases']=[dict(name='offline_after_cutoff',mode='rest',duration_s=1,
                          ambient_temperature_c=20,park_power_w=24,sample_period_s=1)]
        return c

    def history(self):
        return [dict(timestamp_s=t,pack_current_a=i,battery_temperature_c=20,ambient_temperature_c=20)
                for t,i in [(0,0),(1,100),(2,100),(3,100)]]

    def test_reported_SOC_is_not_reinjected_into_physical_state(self):
        c=self.config();p=dfn_pack_from_current_history(c,self.history(),60,warmup_s=2,progress=lambda _:None)
        info=p.state_initialization_diagnostics
        self.assertEqual(info['latest_reported_BMS_prior_pct'],72)
        self.assertAlmostEqual(info['signed_history_ah'],300/3600,places=12)
        self.assertLess(p.state['cells'][0]['soc_pct'],65)
        self.assertIn('reported_SOC_disagrees_with_fixed_capacity_current_history',info['quality_flags'])
        self.assertFalse(info['voltage_targets_used']);self.assertFalse(info['future_observations_used'])
        result=run_simulation(c,progress=lambda _:None,initial_pack=p)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['observations'][0]['soc_bms_pct'],72)
        self.assertEqual(result['duration_s'],1)
        self.assertEqual(result['state_initialization'],info)

    def test_future_target_fields_and_nonmonotonic_time_are_rejected(self):
        c=self.config();rows=self.history();rows[-1]['measured_voltage_v']=420
        with self.assertRaises(ConfigError):dfn_pack_from_current_history(c,rows,60,progress=lambda _:None)
        rows=self.history();rows[-1]['timestamp_s']=1
        with self.assertRaises(ConfigError):dfn_pack_from_current_history(c,rows,60,progress=lambda _:None)

    def test_saved_state_cannot_be_replaced_by_a_replay_seed(self):
        c=self.config();c['lifetime']={'enabled':True,'battery_id':'forbidden_state_override','repeat_days':1}
        with self.assertRaises(ConfigError):dfn_pack_from_current_history(c,self.history(),60,progress=lambda _:None)


if __name__=='__main__':unittest.main()
