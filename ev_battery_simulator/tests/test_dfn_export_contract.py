"""DFN provenance and private aging labels must not change predictor contracts."""
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import control_panel
from evsim.export import _apply_dfn_metadata, _dfn_regen_control_metadata, _dfn_vehicle_metadata, physical_cell_vit
from evsim.fleet import public_fleet_file


class DfnExportContractTests(unittest.TestCase):
    def result(self):
        return dict(
            config={"battery":{"model":"DFN","parallel_cells":2,"series_groups":2,"modules":1}},
            dfn_provenance={"independently_solved_cells":4,"parallel_coupling":"DFN_common_voltage"},
            dfn_cell_mapping=[dict(cell_id=i,independent_engine_id=f"DFN-{i}") for i in range(1,5)],
            dfn_aging_diagnostics={"capacity_soh_model_pct":97.25,"aging_in_domain":False},
            observations=[dict(timestamp_s=10,scenario_id="test",origin_pack_id="origin")],
            cell_samples=[[(3.8,4,20,60),(3.8,6,21,59),(3.7,3,22,58),(3.7,7,23,57)]],
            cell_parameters=[{}]*4)

    def test_actual_independent_ids_and_unequal_branch_currents_survive_cell_csv_rows(self):
        rows=list(physical_cell_vit(self.result()))
        self.assertEqual([r["independent_engine_id"] for r in rows],["DFN-1","DFN-2","DFN-3","DFN-4"])
        self.assertEqual([r["current_a"] for r in rows],[4,6,3,7])
        self.assertEqual(rows[0]["voltage_v"],rows[1]["voltage_v"])
        self.assertEqual(rows[0]["current_a"]+rows[1]["current_a"],10)
        self.assertEqual(rows[0]["current_source"],"DFN_common_voltage")

    def test_metadata_is_dfn_and_model_capacity_label_stays_private(self):
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_export_") as temp:
            output=Path(temp)
            manifest={"physical_cell_count":4}
            _apply_dfn_metadata(self.result(),manifest,output)
            public=json.dumps(manifest)
            self.assertIn("DFN/P2D",manifest["model"])
            self.assertEqual(manifest["independent_pybamm_models"],4)
            self.assertEqual(manifest["cell_vit_rows"],4)
            self.assertNotIn("Kokam",public)
            self.assertNotIn("capacity_soh_model_pct",public)
            self.assertNotIn("97.25",public)
            self.assertEqual(control_panel.App.model_diagnostics(output)["capacity_soh_model_pct"],97.25)
            self.assertNotIn("private/dfn_aging_diagnostics.json",control_panel.PUBLIC_FILES)
            self.assertFalse(public_fleet_file("vehicles/EV-001/private/dfn_aging_diagnostics.json"))

    def test_count_or_mapping_mismatch_is_rejected_instead_of_claiming_independent_cells(self):
        for change in ("count","mapping"):
            result=self.result()
            if change=="count":result["dfn_provenance"]["independently_solved_cells"]=1
            else:result["dfn_cell_mapping"]=result["dfn_cell_mapping"][:-1]
            with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_bad_mapping_") as temp:
                with self.assertRaisesRegex(ValueError,"mapping"):
                    _apply_dfn_metadata(result,{"physical_cell_count":4},Path(temp))

    def test_local_status_keeps_model_diagnostics_outside_public_summary(self):
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_status_") as temp:
            folder=Path(temp);output=folder/"result"
            (output/"private").mkdir(parents=True)
            (output/"manifest.json").write_text('{"model":"DFN/P2D","columns":149}',encoding="utf-8")
            (output/"private/dfn_aging_diagnostics.json").write_text('{"capacity_soh_model_pct":97.25}',encoding="utf-8")
            log=folder/"worker.log";log.write_text("done",encoding="utf-8")
            app=control_panel.App();app.jobs["job"]={"process":Mock(poll=Mock(return_value=0)),"output":output,"log":log}
            status=app.status("job")
            self.assertEqual(status["summary"]["columns"],149)
            self.assertNotIn("capacity_soh_model_pct",status["summary"])
            self.assertEqual(status["model_diagnostics"]["capacity_soh_model_pct"],97.25)

    def test_rejected_power_request_is_not_reported_as_accepted_solver_error(self):
        result=self.result()
        result["power_control_events"]=[
            dict(requested_power_w=-50000,accepted_target_power_w=0,actual_mean_power_w=0,
                 power_error_w=50000,interval_s=5,iterations=1),
            dict(requested_power_w=1000,accepted_target_power_w=1000,actual_mean_power_w=1000.002,
                 power_error_w=.002,interval_s=1,iterations=2)]
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_power_metadata_") as temp:
            metadata={"physical_cell_count":4}
            _apply_dfn_metadata(result,metadata,Path(temp))
            power=metadata["power_control"]
            self.assertAlmostEqual(power["maximum_accepted_power_error_w"],.002)
            self.assertEqual(power["maximum_request_power_gap_w"],50000)
            self.assertFalse(power["energy_counters_adjusted"])

    def test_voltage_constraint_summary_separates_policy_declaration_from_actual_logs(self):
        policy={"policy_id":"fixture_predictive","drive_soc_guard":{"stop_pct":100},
                "drive_voltage_control":{"method":"DFN_trial_endpoint_ceiling","upper_voltage_v":4.2,
                                         "plating_scope":"not an OEM or plating-safe current map"}}
        result=self.result();result["power_control_events"]=[
            {"mode":"drive","requested_power_w":-5000,"voltage_ceiling_v":4.2},
            {"mode":"drive","requested_power_w":-1000},
            {"mode":"charge","requested_power_w":-1000}]
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_voltage_metadata_") as temp:
            root=Path(temp);snapshot=root/"policy.json";snapshot.write_text(json.dumps(policy),encoding="utf-8")
            value=_dfn_regen_control_metadata(result,policy,snapshot,root)
            self.assertTrue(value["trial_voltage_constraint_required"])
            self.assertIs(value["voltage_factor_one_is_unconstrained_permission"],False)
            self.assertEqual(value["drive_voltage_control"]["upper_voltage_v"],4.2)
            self.assertEqual(value["drive_control_records"],2)
            self.assertEqual(value["drive_trial_voltage_records"],1)
            self.assertEqual(value["drive_charging_records_missing_trial_voltage_constraint"],1)
            self.assertEqual(value["sha256"],hashlib.sha256(snapshot.read_bytes()).hexdigest())

    def test_initialization_metadata_keeps_physical_seed_states_out_of_public_features(self):
        result=self.result()
        result["state_initialization"]={"method":"causal_history_current_warmup",
            "first_anchor_timestamp_s":0,"past_signed_ah":12.34,"warmup_s":180,
            "quality_flags":["BMS_recalibration_is_not_physical_SOC"],
            "provenance":{"source":"fixture","physical_seed_soc":[90.123456]},
            "history_first_timestamp_s":0,"observation_cutoff_s":1800,"warmup_start_s":1620,
            "warmup_end_s":1800,"warmup_simulated_s":180,"signed_history_ah":12.34,
            "physical_clock_offset_s":180,"public_window_clock_start_s":0,
            "clock_contract":"solver=offset+public_time","counter_contract":"window_starts_at_zero",
            "signed_polarization_window_ah":2.1,"source_id":"TRAIN_fixture",
            "voltage_targets_used":False,"future_observations_used":False,
            "current_history_physical_reference_pct":90.123456,
            "physical_cell_soc_pct":[90.123456],"target_cell_voltage_v":4.123456,
            "latest_reported_bms_ignored_as_physical_soc":True}
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_init_metadata_") as temp:
            root=Path(temp);manifest={"physical_cell_count":4}
            _apply_dfn_metadata(result,manifest,root)
            self.assertEqual(manifest["initialization_method"],"causal_history_current_warmup")
            value=manifest["measurement_replay_initialization"]
            self.assertEqual(value["past_signed_ah"],12.34)
            self.assertEqual(value["signed_history_ah"],12.34)
            self.assertEqual(value["observation_cutoff_s"],1800)
            self.assertEqual(value["physical_clock_offset_s"],180)
            self.assertEqual(value["public_window_clock_start_s"],0)
            self.assertFalse(value["voltage_targets_used"])
            self.assertEqual(value["quality_flags"],["BMS_recalibration_is_not_physical_SOC"])
            public=json.dumps(manifest)
            self.assertNotIn("90.123456",public)
            self.assertNotIn("4.123456",public)
            self.assertNotIn("physical_cell_soc_pct",public)
            private=json.loads((root/"private/state_initialization.json").read_text(encoding="utf-8"))
            self.assertEqual(private,result["state_initialization"])

    def test_selected_vehicle_calibration_is_copied_exactly_with_scope_and_runtime_override(self):
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_vehicle_metadata_") as temp:
            root=Path(temp);(root/"calibration").mkdir()
            source=root/"calibration/dfn_vehicle_load.json"
            artifact={"model_id":"fixture_demand_model","status":"fixture_only",
                "vehicle_overrides":{"auxiliary_power_w":100,"power_model":{"model_id":"fixture_demand_model"}},
                "default_auxiliary_scope":"fixture scope; not real calibration",
                "measured_auxiliary_profile":"profile component plus residual once",
                "cooling_electric_policy":"separate once","source_fit_limit_s":6000,
                "limitations":["fixture"]}
            source.write_text(json.dumps(artifact),encoding="utf-8")
            result=self.result();result["config"]["vehicle"]={
                "power_model":{"model_id":"fixture_demand_model",
                    "calibration_sha256":hashlib.sha256(source.read_bytes()).hexdigest()},"auxiliary_power_w":120}
            metadata={};_dfn_vehicle_metadata(result,metadata,root/"output",root)
            value=metadata["dfn_vehicle_demand"]
            copied=root/"output/reproducibility/dfn_vehicle_load.json"
            self.assertEqual(copied.read_bytes(),source.read_bytes())
            self.assertEqual(value["calibration_sha256"],hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(value["auxiliary_scope"],artifact["default_auxiliary_scope"])
            self.assertEqual(value["runtime_parameter_overrides"],{"auxiliary_power_w":120})
            self.assertEqual(value["training_source_fit_limit_s"],6000)
            result["config"]["vehicle"]["power_model"]["calibration_sha256"]="wrong hash"
            _dfn_vehicle_metadata(result,metadata,root/"mismatch_output",root)
            self.assertEqual(metadata["dfn_vehicle_demand"]["artifact_status"],"declared_hash_mismatch")
            self.assertIsNone(metadata["dfn_vehicle_demand"]["calibration_sha256"])
            self.assertFalse((root/"mismatch_output/reproducibility/dfn_vehicle_load.json").exists())

    def test_missing_or_unselected_vehicle_artifact_does_not_claim_new_calibration(self):
        with TemporaryDirectory(dir=Path(__file__).parent,prefix=".dfn_unavailable_metadata_") as temp:
            root=Path(temp);result=self.result();result["config"]["vehicle"]={
                "power_model":{"model_id":"fixture_demand_model"}}
            metadata={};_dfn_vehicle_metadata(result,metadata,root/"output",root)
            self.assertEqual(metadata["dfn_vehicle_demand"]["artifact_status"],"unavailable")
            self.assertIsNone(metadata["dfn_vehicle_demand"]["calibration_sha256"])
            self.assertFalse((root/"output/reproducibility/dfn_vehicle_load.json").exists())
            result["config"]["vehicle"]={};_dfn_vehicle_metadata(result,metadata,root/"output",root)
            self.assertEqual(metadata["dfn_vehicle_demand"]["artifact_status"],"not_selected")


if __name__=="__main__":
    unittest.main()
