"""Physical energy boundaries and production adoption of the TRAIN-only fit."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evsim.config import ROOT, read_config, validate_config, ConfigError
from evsim.vehicle import drive_demand
from evsim.web_config import from_web
from evsim.vehicle_calibration import calibrated_vehicle_overrides, auxiliary_power_for_mode, M50T_DEMAND_MODEL_ID
from evsim.simulator import run_simulation


class DFNVehicleLoadTests(unittest.TestCase):
    def vehicle(self):
        return deepcopy(read_config(ROOT/'configs/id3_dfn.json')['vehicle'])

    def test_rotational_inertia_uses_exact_interval_kinetic_energy(self):
        v=self.vehicle()
        v.update(road_load_f0_n=0,road_load_f1_n_per_kph=0,road_load_f2_n_per_kph2=0,
                 auxiliary_power_w=0,drivetrain_efficiency=1,regen_efficiency=.9,max_regen_kw=150)
        v['power_model'].update(effective_mass_factor=1.1,motor_loss_w_at_100kph=0,
                                regen_full_efficiency_speed_kph=0)
        acceleration=drive_demand(v,0,36,0,2)
        braking=drive_demand(v,36,0,0,2)
        kinetic=.5*v['mass_kg']*1.1*10**2
        self.assertAlmostEqual(acceleration['requested_battery_power_w']*2,kinetic,places=7)
        self.assertAlmostEqual(braking['requested_battery_power_w']*2,-.9*kinetic,places=7)
        self.assertGreater(acceleration['requested_battery_power_w']+braking['requested_battery_power_w'],0)

    def test_regen_cap_and_low_speed_blend_account_for_friction(self):
        v=self.vehicle();v.update(auxiliary_power_w=0,max_regen_kw=20)
        d=drive_demand(v,120,100,0,1)
        self.assertGreater(d['friction_brake_power_w'],0)
        self.assertGreaterEqual(d['requested_battery_power_w'],-20000)
        v['power_model']['regen_full_efficiency_speed_kph']=20
        d=drive_demand(v,12,0,0,1)
        self.assertGreaterEqual(d['friction_brake_power_w'],0)
        self.assertLessEqual(-d['requested_battery_power_w']+d['friction_brake_power_w'],-d['wheel_power_w']+1e-8)

    def test_legacy_demand_matches_preserved_source(self):
        source=ROOT/'backups/dfn_before_vehicle_calibration_20261103/ev_battery_simulator/evsim/vehicle.py'
        spec=importlib.util.spec_from_file_location('evsim._vehicle_before_load_calibration',source)
        previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
        v=read_config(ROOT/'configs/id3_realistic.json')['vehicle']
        for start,end in [(0,0),(0,60),(60,0),(50,60),(100,99),(160,160)]:
            for grade in (-2,0,2):
                self.assertEqual(drive_demand(v,start,end,grade,1),previous.drive_demand(v,start,end,grade,1))

    def test_ui_builds_routes_after_applying_calibrated_vehicle(self):
        request=dict(interface_version=3,driving_mode='urban',distance_km=1,speed_kph=60,
                     park_time=0,park_unit='minutes',temperature_c=20,hard_acceleration_count=2,
                     hard_braking_count=2,seed=42,initial_soc_pct=90)
        c=from_web(request)
        self.assertEqual(c['vehicle']['power_model']['model_id'], M50T_DEMAND_MODEL_ID)
        self.assertEqual(c['vehicle']['max_regen_kw'],110)
        self.assertEqual(c,validate_config(c))
        self.assertEqual(c['vehicle']['auxiliary_power_w'],calibrated_vehicle_overrides()['auxiliary_power_w'])

    def test_invalid_power_model_is_rejected_and_thevenin_is_not_overridden(self):
        c=read_config(ROOT/'configs/id3_dfn.json')
        c['vehicle']['power_model']['effective_mass_factor']=float('nan')
        with self.assertRaises(ConfigError):validate_config(c)
        c=read_config(ROOT/'configs/id3_realistic.json')
        c['vehicle']['power_model']=self.vehicle()['power_model']
        with self.assertRaises(ConfigError):validate_config(c)

    def test_missing_vehicle_calibration_cannot_silently_start_old_ui_model(self):
        with patch('evsim.vehicle_calibration.CALIBRATION_FILE',ROOT/'.test_tmp/does_not_exist.json'):
            with self.assertRaisesRegex(ConfigError,'보정 파일'):
                calibrated_vehicle_overrides(required=True)

    def test_measured_aux_component_gets_residual_exactly_once(self):
        (ROOT/'.test_tmp').mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT/'.test_tmp',prefix='dfn_aux_') as td:
            profile=Path(td)/'aux.csv'
            profile.write_text('time_s,speed_kph,grade_pct,auxiliary_power_w\n0,0,0,1000\n1,0,0,1000\n',encoding='utf-8')
            c=read_config(ROOT/'configs/id3_dfn.json')
            c['battery'].update(dfn_resolution='representative',initial_temperature_c=20)
            c['phases']=[dict(name='measured_aux',mode='drive',duration_s=1,ambient_temperature_c=20,
                              profile_csv=str(profile),profile_time_mode='original')]
            r=run_simulation(c,progress=lambda _:None)
            target=r['power_control_events'][0]['requested_power_w']
            self.assertAlmostEqual(target,1000+c['vehicle']['auxiliary_offset_w'],places=7)
            self.assertAlmostEqual(r['power_control_events'][0]['actual_mean_power_w'],target,delta=.002)
            self.assertAlmostEqual(r['observations'][-1]['cumulative_discharge_kwh'],target/3600000,delta=1e-9)

    def test_driving_fit_does_not_recalibrate_external_charge_or_rest(self):
        v=self.vehicle()
        previous=read_config(ROOT/'backups/dfn_before_vehicle_calibration_20261103/ev_battery_simulator/configs/id3_dfn.json')['vehicle']['auxiliary_power_w']
        self.assertEqual(auxiliary_power_for_mode(v,'drive'),v['auxiliary_power_w'])
        self.assertEqual(auxiliary_power_for_mode(v,'charge'),previous)
        self.assertEqual(auxiliary_power_for_mode(v,'rest'),previous)
        c=read_config(ROOT/'configs/id3_dfn.json')
        c['battery'].update(dfn_resolution='representative',initial_temperature_c=20)
        c['phases']=[dict(name='charge_boundary',mode='charge',duration_s=1,ambient_temperature_c=20,
                          charger_type='DC',charger_power_kw=50,charger_efficiency=.96)]
        r=run_simulation(c,progress=lambda _:None)
        self.assertAlmostEqual(r['power_control_events'][0]['requested_power_w'],-48000+previous,places=7)


if __name__=='__main__':unittest.main()
