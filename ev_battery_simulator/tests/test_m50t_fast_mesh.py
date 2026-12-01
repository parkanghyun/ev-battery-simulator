"""Mesh identity and adapter forwarding checks; no electrochemical solve."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evsim.config import ROOT,ConfigError,read_config,validate_config
from evsim.m50t_reference import MESH_PROFILES,model_identity
from evsim.m50t_pack import M50TDFNPack


class FastMeshTests(unittest.TestCase):
    def setUp(self):
        self.config=read_config(ROOT/"configs/m50t_dfn.json")
        # Reference comparison is intentional; app presets use guarded/fast.
        self.config["battery"].update(dfn_series_grouping="independent",
            dfn_mesh_profile="reference",dfn_power_tolerance_relative=1e-6)

    @staticmethod
    def fake_inner():
        return SimpleNamespace(
            mapping=[dict(module_id=1,represented_physical_cells=3456)],
            engines=[SimpleNamespace(nominal_capacity_ah=5.)],
            state=dict(cells=[dict(soc_pct=60.,voltage_v=3.8)]),
            capacity_retention=np.ones(1),source_cell_ids=["mock"],
            initial_representatives=[dict(initial_temperature_c=25.)],
            _metadata={"cohort_sha256":"mock"},execution_policy={"workers":8},
            mean_voltage_v=400.,charge_ah=0.,discharge_ah=0.,age_days=0.,efc=0.,
            checkpoint=lambda:{"mock":"full-state-placeholder"})

    def make(self,config,checkpoint=None):
        with patch("evsim.m50t_pack.M50TEvidence") as evidence,patch("evsim.m50t_pack.M50TPack") as factory:
            evidence.return_value.cycling_state.return_value={
                "capacity_retention_fraction":1.,"condition":{"temperature_setpoint_c":25}}
            factory.return_value=self.fake_inner()
            pack=M50TDFNPack(config,progress=lambda _:None,checkpoint=checkpoint)
            arguments=copy.deepcopy(factory.call_args.args[0])
            kwargs=copy.deepcopy(factory.call_args.kwargs)
        return pack,arguments,kwargs

    def test_omitted_mesh_stays_reference_and_retains_every_cell_group(self):
        config=copy.deepcopy(self.config);config["battery"].pop("dfn_mesh_profile",None)
        pack,arguments,_=self.make(config)
        self.assertEqual(pack.mesh_profile,"reference")
        self.assertEqual(arguments["mesh"],MESH_PROFILES["reference"])
        self.assertEqual((arguments["series"],arguments["parallel"],arguments["series_zones"],
                          arguments["parallel_representatives"]),(108,32,108,8))
        self.assertTrue(arguments["rom_current_predictor"])
        self.assertEqual(arguments["current_seed_policy"],"equal_current_transition")
        arguments["mesh"]["x_n"]=999
        self.assertEqual(MESH_PROFILES["reference"]["x_n"],10)

    def test_fast_mesh_is_explicit_and_different_history_identity(self):
        fast=copy.deepcopy(self.config);fast["battery"]["dfn_mesh_profile"]="fast"
        pack,arguments,_=self.make(fast)
        self.assertEqual(arguments["mesh"],MESH_PROFILES["fast"])
        self.assertEqual(pack.dfn_provenance["finite_volume_mesh"],MESH_PROFILES["fast"])
        self.assertNotEqual(model_identity(fast),model_identity(self.config))
        self.assertEqual(model_identity(fast)["mesh_profile"],"fast")

    def test_same_fast_state_resumes_with_requested_worker_policy(self):
        fast=copy.deepcopy(self.config);fast["battery"]["dfn_mesh_profile"]="fast"
        pack,_,_=self.make(fast);saved=pack.checkpoint()
        saved["initial_dfn_config"].update(rom_current_predictor=False,current_seed_policy="near_zero_expensive")
        changed=copy.deepcopy(fast);changed["battery"]["dfn_parallel_workers"]=4
        restored,arguments,kwargs=self.make(changed,checkpoint=saved)
        self.assertEqual(arguments["mesh"],MESH_PROFILES["fast"])
        self.assertEqual(arguments["parallel_workers"],4)
        self.assertTrue(arguments["rom_current_predictor"])
        self.assertEqual(arguments["current_seed_policy"],"equal_current_transition")
        self.assertEqual(kwargs["checkpoint"],saved["dfn"])
        self.assertEqual(restored.identity,pack.identity)

    def test_reference_checkpoint_cannot_resume_as_fast(self):
        reference,_,_=self.make(self.config);saved=reference.checkpoint()
        fast=copy.deepcopy(self.config);fast["battery"]["dfn_mesh_profile"]="fast"
        with self.assertRaisesRegex(ValueError,"저장된 배터리"):
            self.make(fast,checkpoint=saved)

    def test_saved_mesh_is_never_overwritten_to_match_selected_profile(self):
        fast=copy.deepcopy(self.config);fast["battery"]["dfn_mesh_profile"]="fast"
        pack,_,_=self.make(fast);saved=pack.checkpoint()
        saved["initial_dfn_config"]["mesh"]=dict(MESH_PROFILES["reference"])
        with self.assertRaisesRegex(ValueError,"저장된 DFN 메시"):
            self.make(fast,checkpoint=saved)

    def test_config_enum_is_strict_and_default_is_reference(self):
        for value in (None,True,1,"FAST","unknown",{}):
            config=copy.deepcopy(self.config);config["battery"]["dfn_mesh_profile"]=value
            with self.assertRaises(ConfigError):validate_config(config)
        for value in ("reference","fast"):
            config=copy.deepcopy(self.config);config["battery"]["dfn_mesh_profile"]=value
            self.assertEqual(validate_config(config)["battery"]["dfn_mesh_profile"],value)


if __name__=="__main__":unittest.main()
