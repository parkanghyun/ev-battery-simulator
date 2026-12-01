"""Measured calibration acceptance, provenance and mutation isolation checks."""
from pathlib import Path
import json
import tempfile
import unittest

from echem.e78_parameters import build_e78_candidate, apply_e78_dynamic_fit
from echem.parameters import parameter_hash


ROOT=Path(__file__).resolve().parents[1]


class E78DynamicFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base,cls.identity,cls.manifest=build_e78_candidate()
        cls.fit=json.loads((ROOT/'calibration/e78_dynamic_fit.json').read_text())

    def changed_fit(self,change):
        d=json.loads(json.dumps(self.fit));change(d)
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        path=Path(t.name)/'fit.json';path.write_text(json.dumps(d))
        return path

    def test_bundled_sources_match_pinned_candidate(self):
        self.assertEqual(self.identity['parameter_sha256'],self.fit['base_parameter_sha256'])
        self.assertTrue(self.manifest['sources']['fullcell_pocv']['verified_raw_sha256'])

    def test_application_preserves_original_and_binds_actual_changed_parameters(self):
        before=parameter_hash(self.base)
        p,i,m=apply_e78_dynamic_fit(self.base,self.identity,self.manifest)
        self.assertEqual(parameter_hash(self.base),before)
        self.assertNotEqual(parameter_hash(p),before)
        self.assertEqual(parameter_hash(p),i['parameter_sha256'])
        self.assertEqual(p['Contact resistance [Ohm]'],self.fit['fitted_parameters']['contact_resistance_ohm'])
        self.assertNotIn('dynamic_fit',self.manifest)
        self.assertFalse(m['calibration_plan']['aging_fitted'])
        self.assertIn('not_validated',i['dynamic_validation_scope'])
        self.assertEqual(set(p.keys()),set(m['parameter_provenance']))

    def test_scientific_identity_survives_copy_to_another_host_path(self):
        p1,i1,m1=apply_e78_dynamic_fit(self.base,self.identity,self.manifest)
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        path=Path(t.name)/'copied_calibration.json'
        path.write_bytes((ROOT/'calibration/e78_dynamic_fit.json').read_bytes())
        p2,i2,m2=apply_e78_dynamic_fit(self.base,self.identity,self.manifest,path)
        self.assertEqual(i1,i2)
        self.assertEqual(parameter_hash(p1),parameter_hash(p2))
        self.assertEqual(m1['dynamic_fit']['source']['path'],'calibration/e78_dynamic_fit.json')
        self.assertNotIn(str(ROOT),json.dumps(m1['dynamic_fit']['source']))

    def test_wrong_base_or_failed_optimizer_rejected(self):
        for change in (lambda d:d.update(base_parameter_sha256='0'*64),
                       lambda d:d['optimizer'].update(success=False)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                apply_e78_dynamic_fit(self.base,self.identity,self.manifest,self.changed_fit(change))

    def test_compensating_diffusion_trial_and_invalid_values_rejected(self):
        for change in (lambda d:d.update(fixed_parameters={}),
                       lambda d:d['fitted_parameters'].update(solid_diffusivity_scale=100.),
                       lambda d:d['fitted_parameters'].update(contact_resistance_ohm=-.001),
                       lambda d:d['fitted_parameters'].update(reaction_scale=float('nan'))):
            with self.subTest(change=change),self.assertRaises(ValueError):
                apply_e78_dynamic_fit(self.base,self.identity,self.manifest,self.changed_fit(change))

    def test_fake_heldout_failure_and_train_leak_rejected(self):
        for change in (lambda d:d['records'][0].update(status='failed'),
                       lambda d:next(r for r in d['records'] if r['split']=='train').update(temperature_c=0)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                apply_e78_dynamic_fit(self.base,self.identity,self.manifest,self.changed_fit(change))


if __name__=='__main__':
    unittest.main()
