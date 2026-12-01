"""Guarded-series app contracts and nonuniform weights; no DFN solve."""
import copy
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evsim.config import ROOT,ConfigError,read_config,validate_config
from evsim.export import _apply_dfn_metadata,physical_cell_vit,write_csv
from evsim.m50t_pack import M50TDFNPack
from evsim.m50t_reference import model_identity
from evsim.public_output import RAW_FIELDS,finalize_public_output
from evsim.signals import M50TObservationLayer


def fake_inner(config):
    guarded=config.get("series_grouping","independent")=="guarded_module3"
    zones=[];mapping=[];retention=[];heat=[]
    for module in range(1,10):
        ids=list(range(12*(module-1)+1,12*module+1))
        members=([ids[1]],[ids[10]],[sid for sid in ids if sid not in (ids[1],ids[10])]) if guarded else ([sid] for sid in ids)
        for member_ids in members:
            zone=len(zones)+1;zones.append(list(member_ids))
            representative_source=member_ids[len(member_ids)//2]
            role=(zone-1)%3 if guarded else 2
            for branch in range(1,9):
                mapping.append(dict(module_id=module,series_group=representative_source,
                    series_zone=zone,parallel_branch=branch,independent_engine_id=len(mapping)+1,
                    physical_series_group_ids=list(member_ids),source_physical_series_group_id=representative_source,
                    parallel_multiplicity=4,series_multiplicity=len(member_ids),
                    represented_physical_cells=4*len(member_ids)))
                retention.append((.8,.9,1.)[role]);heat.append((2.,3.,.5)[role])
    cells=[dict(soc_pct=60.,voltage_v=3.8,temperature_c=25.) for _ in mapping]
    group_voltages=[3.8]*108;group_voltages[10]=3.7
    state=dict(cells=cells,modules=[dict(module_id=i+1,temperature_c=25.) for i in range(9)],
        pack_voltage_v=sum(group_voltages),pack_current_a=10.,group_voltages_v=group_voltages)
    inner=SimpleNamespace(mapping=mapping,engines=[SimpleNamespace(nominal_capacity_ah=5.) for _ in mapping],
        state=state,capacity_retention=np.array(retention),source_cell_ids=["mock"]*len(mapping),
        initial_representatives=[dict(initial_temperature_c=25.) for _ in mapping],
        _metadata=dict(cohort_sha256="mock",independently_solved_cells=len(mapping)),
        execution_policy={"workers":config["parallel_workers"]},mean_voltage_v=400.,current_a=10.,
        charge_ah=0.,discharge_ah=0.,age_days=0.,efc=0.,series_zones=len(zones),
        zone_series_group_ids=zones,zone_serial_multiplicities=[len(ids) for ids in zones],
        serial_multiplicity=None if guarded else 1,
        checkpoint=lambda:{"mock":"DFN-state-placeholder"})
    inner.step_current=lambda *args,**kwargs:dict(state,mean_heat_to_boundary_w_by_engine=heat)
    return inner


class GuardedSeriesTests(unittest.TestCase):
    def setUp(self):
        self.config=read_config(ROOT/"configs/m50t_dfn.json")
        # Library reference fixture is explicit and separate from app defaults.
        self.config["battery"].update(dfn_series_grouping="independent",
            dfn_mesh_profile="reference",dfn_power_tolerance_relative=1e-6)
        self.guarded=copy.deepcopy(self.config)
        self.guarded["battery"]["dfn_series_grouping"]="guarded_module3"

    def make(self,config=None,checkpoint=None):
        config=self.guarded if config is None else config
        with patch("evsim.m50t_pack.M50TEvidence") as evidence,patch("evsim.m50t_pack.M50TPack",side_effect=lambda c,**kw:fake_inner(c)) as factory:
            evidence.return_value.cycling_state.return_value={"capacity_retention_fraction":1.,"condition":{}}
            pack=M50TDFNPack(config,progress=lambda _:None,checkpoint=checkpoint)
            arguments=copy.deepcopy(factory.call_args.args[0])
        return pack,arguments

    def test_option_is_explicit_and_physical_configuration_stays_108S32P(self):
        for option in (None,True,27,{},"guarded","independent "):
            invalid=copy.deepcopy(self.guarded);invalid["battery"]["dfn_series_grouping"]=option
            with self.assertRaises(ConfigError):validate_config(invalid)
        checked=validate_config(self.guarded)
        self.assertEqual(checked["battery"]["dfn_series_zones"],108)
        for config,zones,mode in ((self.config,108,"independent"),(self.guarded,27,"guarded_module3")):
            pack,args=self.make(config)
            self.assertEqual((args["series"],args["parallel"],args["modules"]),(108,32,9))
            self.assertEqual((args["series_zones"],args["series_grouping"]),(zones,mode))
            self.assertEqual(len(pack.inner.engines),zones*8)

    def test_noncontiguous_membership_expands_exactly_3456_physical_ids(self):
        pack,_=self.make();rows=pack.dfn_cell_mapping
        self.assertEqual([r["cell_id"] for r in rows],list(range(1,3457)))
        self.assertEqual(len({r["independent_engine_id"] for r in rows}),216)
        for m in pack.inner.mapping:
            expanded=[r for r in rows if r["independent_engine_id"]==m["independent_engine_id"]]
            self.assertEqual({r["series_group"] for r in expanded},set(m["physical_series_group_ids"]))
            self.assertEqual(len(expanded),m["represented_physical_cells"])
        normal=next(m for m in pack.inner.mapping if m["series_multiplicity"]==10)
        self.assertNotIn(2,normal["physical_series_group_ids"])
        self.assertNotIn(11,normal["physical_series_group_ids"])
        pack.inner.mapping[0]["physical_series_group_ids"]=[13]
        with self.assertRaisesRegex(ValueError,"membership"):pack.dfn_cell_mapping

    def test_nonuniform_weights_preserve_ageing_and_module_heat_totals(self):
        pack,_=self.make()
        self.assertAlmostEqual(pack.aging_diagnostics["capacity_soh_model_pct"],97.5)
        self.assertEqual(sum(pack._physical_weights),3456)
        pack._held_interval(1.,0.,25.,{"heat_rejection_per_node_w":[0.]*9})
        self.assertAlmostEqual(pack.last_thermal_balance["cell_to_jig_j"],2880.)
        th=pack.thermal_parameters
        expected=25+(320/384)/th["jig_air_w_k"]*(1-math.exp(-th["jig_air_w_k"]/th["jig_mass_j_k"]))
        np.testing.assert_allclose(pack.jig,[expected]*9,rtol=0,atol=1e-12)

    def test_grouping_is_a_different_state_identity_and_cannot_be_overwritten(self):
        self.assertNotEqual(model_identity(self.config),model_identity(self.guarded))
        pack,_=self.make();saved=pack.checkpoint()
        with self.assertRaisesRegex(ValueError,"저장된 배터리"):self.make(self.config,saved)
        restored,args=self.make(checkpoint=saved)
        self.assertEqual(restored.identity,pack.identity)
        self.assertEqual(args["series_zones"],27)
        for key,value in (("series_grouping","independent"),("series_zones",108)):
            bad=copy.deepcopy(saved);bad["initial_dfn_config"][key]=value
            with self.assertRaisesRegex(ValueError,"직렬 그룹화"):self.make(checkpoint=bad)

    def test_physical_sensor_ids_and_six_column_public_contract_are_preserved(self):
        pack,_=self.make()
        observer=M50TObservationLayer(self.guarded,pack,origin_pack_id="guarded-origin")
        row=observer.observe(pack,1.,dict(name="drive",mode="drive",ambient_temperature_c=25.),dt=1.)
        self.assertEqual(row["cell_voltage_min_id"],11)
        self.assertIn("cell_108_voltage_v",row)
        result=dict(config=self.guarded,dfn_provenance=pack.dfn_provenance,
            dfn_cell_mapping=pack.dfn_cell_mapping,observations=[row],cell_parameters=pack.cell_parameters,
            cell_samples=[[(3.8,1.,25.,60.)]*216])
        private=list(physical_cell_vit(result))
        self.assertEqual(len(private),216)
        normal=next(r for r in private if r["series_multiplicity"]==10)
        self.assertEqual(len(json.loads(normal["physical_series_group_ids"])),10)
        with TemporaryDirectory() as temp:
            output=Path(temp);manifest=dict(physical_cell_count=3456,observation_rows=1,columns=len(row),status="completed")
            _apply_dfn_metadata(result,manifest,output)
            self.assertEqual(manifest["independent_pybamm_models"],216)
            scope=manifest["series_coarsening"]
            self.assertEqual(scope["independent_series_zones"],27)
            self.assertTrue(scope["serial_coarsening_applied"])
            self.assertIsNone(scope["series_groups_per_zone"])
            self.assertEqual(scope["series_group_count_distribution"],{"1":18,"10":9})
            self.assertNotIn("864 DFNs",json.dumps(manifest))
            self.assertIn("future weakest",json.dumps(manifest))
            write_csv(output/"team_data/obd_timeseries.csv",[row])
            for target in (output/"manifest.json",output/"team_data/metadata.json"):
                target.write_text(json.dumps(manifest),encoding="utf-8")
            finalize_public_output(output,vehicle_id="guarded-test")
            with (output/"team_data/raw_input.csv").open(encoding="utf-8",newline="") as handle:
                reader=csv.DictReader(handle);self.assertEqual(tuple(reader.fieldnames),RAW_FIELDS)
                self.assertEqual(float(next(reader)["current_a"]),10.)
        pack.inner.state["group_voltages_v"]=[3.8]*27
        with self.assertRaisesRegex(ValueError,"physical series-group"):observer.observe(pack,2.,dict(name="drive",mode="drive",ambient_temperature_c=25.))


if __name__=="__main__":unittest.main()
