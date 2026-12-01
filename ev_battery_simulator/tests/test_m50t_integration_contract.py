"""Fast boundary checks; no electrochemical solve or ageing experiment."""
import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evsim.backend import history_db_path
from evsim.config import ROOT, ConfigError, read_config, validate_config
from evsim.export import _apply_dfn_metadata, write_csv, physical_cell_vit
from evsim.public_output import RAW_FIELDS, finalize_public_output
from evsim.signals import M50TObservationLayer
from evsim.web_config import from_web


class M50TIntegrationContractTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(ROOT / "configs/m50t_dfn.json")
        # These comparison/export fixtures deliberately retain the full reference.
        self.config["battery"].update(dfn_series_grouping="independent",
            dfn_mesh_profile="reference",dfn_power_tolerance_relative=1e-6)

    def test_preset_is_separate_and_rejects_unreviewed_grouping_or_workers(self):
        for model, parameter in (("DFN", "TUM_ID3_E78_DFN"), ("Thevenin", "TUM_ID3_78Ah"),
                                 ("SPMe", "OKane2022")):
            old = copy.deepcopy(self.config)
            old["battery"].update(model=model, parameter_set=parameter)
            old["vehicle"].pop("power_model", None)
            with self.assertRaises(ConfigError): validate_config(old)
            with self.assertRaises(ValueError): history_db_path(old)
        self.assertEqual(history_db_path().name, "m50t_dfn_batteries.sqlite3")
        self.assertEqual(history_db_path(self.config).name, "m50t_dfn_batteries.sqlite3")
        self.assertEqual(self.config["battery"]["parallel_cells"] * self.config["battery"]["series_groups"], 3456)
        for key, value in (("dfn_parallel_representatives", 4), ("dfn_series_zones", 27),
                           ("dfn_parallel_workers", 0), ("dfn_parallel_workers", True),
                           ("dfn_parallel_workers", 33), ("enable_sei", True),
                           ("dfn_solver_compile", 1), ("dfn_solver_compile", "yes"),
                           ("dfn_solver_compile", None),
                           ("dfn_native_batch", 1), ("dfn_native_batch", "true"),
                           ("m50t_aging_reference_cell", "not_a_measured_cell")):
            c = copy.deepcopy(self.config); c["battery"][key] = value
            with self.assertRaises(ConfigError): validate_config(c)
        for workers in (1,2,4,8,32):
            c=copy.deepcopy(self.config);c["battery"]["dfn_parallel_workers"]=workers
            self.assertEqual(validate_config(c)["battery"]["dfn_parallel_workers"],workers)
        for policy in (True,False,"auto"):
            c=copy.deepcopy(self.config);c["battery"]["dfn_solver_compile"]=policy
            self.assertEqual(validate_config(c)["battery"]["dfn_solver_compile"],policy)

    def test_existing_web_conditions_are_retained_with_new_plant(self):
        c = from_web(dict(interface_version=3, driving_mode="general", distance_km=1,
            speed_kph=40, park_time=3, park_unit="minutes", temperature_c=12,
            initial_soc_pct=75, hard_acceleration_count=2, hard_braking_count=3, seed=17))
        self.assertEqual(c["battery"]["parameter_set"], "M50T_COMPOSITE_DFN_RESEARCH")
        self.assertEqual(c["battery"]["initial_soc_pct"], 75)
        self.assertEqual(c["battery"]["initial_temperature_c"], 12)
        self.assertEqual(c["phases"][-1]["duration_s"], 180)
        from evsim.m50t_reference import model_identity
        self.assertEqual(c["battery"]["dfn_series_zones"],108)  # physical declaration
        self.assertEqual(c["battery"]["dfn_series_grouping"],"guarded_module3")
        self.assertEqual(c["battery"]["dfn_mesh_profile"],"fast")
        self.assertEqual(c["battery"]["dfn_power_tolerance_relative"],1e-3)
        self.assertEqual(model_identity(c)["series_zones"] * c["battery"]["dfn_parallel_representatives"],216)

    def test_worker_count_is_not_a_different_battery_history_identity(self):
        from evsim.backend import history_compatibility
        single=copy.deepcopy(self.config);single["battery"]["dfn_parallel_workers"]=1
        parallel=copy.deepcopy(single);parallel["battery"]["dfn_parallel_workers"]=4
        self.assertEqual(history_compatibility(single),history_compatibility(parallel))
        batch=copy.deepcopy(parallel);batch["battery"]["dfn_native_batch"]=False
        self.assertEqual(history_compatibility(batch),history_compatibility(parallel))

    def test_observer_uses_fresh_usable_ah_and_never_instantiates_id3_soh(self):
        c = self.config
        c["lifetime"] = dict(enabled=True, battery_id="M50T-001", repeat_days=1)
        pack = SimpleNamespace(nominal_pack_ah=160., reference_usable_pack_ah=4.8421280913*32,
            mean_voltage_v=400., state=dict(pack_voltage_v=400., pack_current_a=10.,
            group_voltages_v=[400/108]*108, modules=[dict(temperature_c=25.)]*9))
        with patch("evsim.id3.bms_data", side_effect=AssertionError("ID3 BMS must not be loaded")):
            observer = M50TObservationLayer(c, pack, origin_pack_id="M50T-origin")
            row = observer.observe(pack, 60, dict(name="drive", mode="drive", ambient_temperature_c=25), dt=60)
        self.assertIsNone(observer.soh_estimator)
        self.assertEqual(observer.soh_records, [])
        self.assertAlmostEqual(row["soc_bms_pct"], 60-100*10*60/3600/(4.8421280913*32))
        self.assertEqual(row["soh_bms_pct"], 100.)
        snapshot = observer.checkpoint()
        restored = M50TObservationLayer(c, pack, snapshot, "M50T-origin")
        self.assertEqual(restored.checkpoint(), snapshot)
        bad = dict(snapshot, soh_estimator={"legacy": True})
        with self.assertRaises(ValueError): M50TObservationLayer(c, pack, bad)

    def test_grouped_metadata_is_truthful_and_public_csv_remains_six_columns(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            row = dict(timestamp_s=0., scenario_id="test", origin_pack_id="M50T-origin",
                       pack_voltage_v=400., pack_current_a=-10., module_01_temperature_c=25.)
            result = dict(config=self.config,
                dfn_provenance=dict(independently_solved_cells=864),
                dfn_cell_mapping=[dict(cell_id=i+1, independent_engine_id=i//4+1) for i in range(3456)],
                dfn_aging_diagnostics={"capacity_retention":.97}, observations=[row], cell_parameters=[{}]*864)
            metadata = dict(physical_cell_count=3456, observation_rows=1, columns=len(row), status="completed")
            _apply_dfn_metadata(result, metadata, output)
            self.assertEqual(metadata["chemistry"], "LG_M50T_NMC811_graphite_SiOx")
            self.assertEqual(metadata["independent_pybamm_models"], 864)
            self.assertEqual(metadata["cell_vit_rows"], 864)
            self.assertFalse(metadata["series_coarsening"]["full_pack_grouping_validated"])
            self.assertFalse(metadata["series_coarsening"]["serial_coarsening_applied"])
            self.assertEqual(metadata["series_coarsening"]["series_groups_per_zone"], 1)
            self.assertFalse(metadata["soh_estimation"]["enabled"])
            self.assertNotIn('"capacity_retention"', json.dumps(metadata))
            self.assertNotIn("ID3_E78_NMC_graphite", json.dumps(metadata))
            write_csv(output/"team_data/obd_timeseries.csv", [row])
            (output/"manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
            (output/"team_data/metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            finalize_public_output(output, vehicle_id="M50T-001")
            with (output/"team_data/raw_input.csv").open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), RAW_FIELDS)
                exported = next(reader)
            self.assertEqual(exported["voltage_v"], "400.0")
            self.assertEqual(exported["current_a"], "-10.0")
            self.assertNotIn("soh", " ".join(exported))

    def test_representative_csv_uses_actual_series_mapping_and_weights(self):
        result=dict(config=self.config, observations=[dict(timestamp_s=1.,scenario_id="test",origin_pack_id="origin")],
            cell_samples=[[(3.8,2.,20.,60.),(3.7,3.,30.,50.)]],
            cell_parameters=[dict(independent_engine_id=7,module_id=1,series_group=2,parallel_branch=3,
                                  parallel_multiplicity=3,series_multiplicity=1,represented_physical_cells=3),
                             dict(independent_engine_id=864,module_id=9,series_group=108,parallel_branch=8,
                                  parallel_multiplicity=7,series_multiplicity=1,represented_physical_cells=7)])
        rows=list(physical_cell_vit(result))
        self.assertEqual([row["series_group_id"] for row in rows],[2,108])
        self.assertEqual([row["module_id"] for row in rows],[1,9])
        self.assertEqual([row["independent_engine_id"] for row in rows],[7,864])
        self.assertEqual([row["parallel_multiplicity"] for row in rows],[3,7])
        self.assertEqual([row["represented_physical_cells"] for row in rows],[3,7])
        self.assertEqual([row["parallel_group_current_a"] for row in rows],[6.,21.])
        self.assertEqual(rows[1]["origin_cell_id"],"origin_representative_0002")
        self.assertIn("not_independent_physical_cell",rows[0]["state_basis"])
        self.assertNotIn("cell_id",rows[0])


if __name__ == "__main__": unittest.main()
