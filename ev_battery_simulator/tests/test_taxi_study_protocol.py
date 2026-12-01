"""Workload and clock checks only; no battery integration or external state."""
from copy import deepcopy
import hashlib
import json
import unittest

from evsim.config import ConfigError, ROOT, read_config, validate_config
from tools.build_taxi_study import build_protocol


class TaxiProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol=build_protocol()

    def test_engine_configuration_and_clock_are_explicit(self):
        value=self.protocol
        self.assertEqual(validate_config(value['config']),value['config'])
        study=value['study']
        self.assertEqual(study['target_cycles'],100)
        self.assertEqual(study['cycle_duration_s'],43200)
        self.assertEqual(study['operating_duration_s'],36000)
        self.assertEqual(study['charge_budget_s'],7200)
        self.assertAlmostEqual(sum(p['duration_s'] for p in value['config']['phases'][:-1]),36000)
        self.assertEqual(len(value['config']['phases']),9)
        self.assertEqual(study['timetable']['total_requested_distance_km'],22000)
        self.assertEqual(study['timetable']['daily_distance_km'],440)

    def test_old_physical_parameters_are_preserved(self):
        actual=deepcopy(self.protocol['config']['battery'])
        original=read_config(ROOT/'configs/id3_dfn.json')['battery']
        for key in ('initial_soc_pct','initial_temperature_c','charge_target_soc_pct','dfn_parallel_workers'):
            actual.pop(key,None)
            original.pop(key,None)
        self.assertEqual(actual,original)
        self.assertEqual(self.protocol['config']['battery']['series_groups'],108)
        self.assertEqual(self.protocol['config']['battery']['parallel_cells'],2)

    def test_trace_stops_are_not_counted_as_additional_wait(self):
        study=self.protocol['study']
        drive=study['timetable']['driving_including_signal_stops_s']
        wait=study['timetable']['additional_powered_waiting_s']
        self.assertAlmostEqual(drive+wait,36000)
        self.assertGreater(study['dry_workload_preview']['per_block']['stationary_trace_s'],0)
        self.assertTrue(all(p['park_power_w']==400 for p in self.protocol['config']['phases'] if p['mode']=='rest'))
        self.assertEqual(study['route_generation']['added_hard_brakes'],0)
        self.assertTrue(study['route_generation']['normal_acceleration_and_braking'])

    def test_no_compression_when_trace_does_not_fit_clock(self):
        with self.assertRaisesRegex(ConfigError,'beyond the operating budget'):
            build_protocol(operating_duration_s=100,preview_demand=False)

    def test_no_battery_simulation_or_measurement_claim(self):
        s=self.protocol['study']
        self.assertFalse(s['dry_workload_preview']['battery_or_soc_validation'])
        self.assertFalse(s['route_generation']['route_is_seoul_measured'])
        self.assertEqual(s['empirical_reference']['year'],2016)
        self.assertIn('not current electric-taxi telemetry',s['empirical_reference']['limitation'])
        self.assertIn('20C constant ambient',s['assumptions'][3])
        self.assertEqual(s['output_contract']['columns'],['vehicle_id','cycle_id','timestamp_s','voltage_v','current_a','temperature_c'])

    def test_protocol_hash_excludes_only_its_own_field(self):
        value=deepcopy(self.protocol)
        expected=value['study'].pop('protocol_sha256')
        actual=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(actual,expected)


if __name__=='__main__':
    unittest.main()
