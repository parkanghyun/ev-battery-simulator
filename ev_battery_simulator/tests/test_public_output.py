"""Default public CSV projection and preservation of internal simulation records."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evsim.public_output import RAW_FIELDS, finalize_public_output


class PublicOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "run"
        self.team = self.output / "team_data"
        self.team.mkdir(parents=True)
        self.rows = [dict(timestamp_s="7200.125", pack_voltage_v="400.123456789",
            pack_current_a="-12.3456789", module_01_temperature_c="23.5",
            module_02_temperature_c="26.5", soc_bms_pct="60", interval_s="0"),
            dict(timestamp_s="7210.125", pack_voltage_v="399.123456789",
            pack_current_a="17.123456789", module_01_temperature_c="24",
            module_02_temperature_c="28", soc_bms_pct="59.9", interval_s="10")]

    def prepare(self, rows=None, **manifest):
        rows = rows or self.rows
        with (self.team / "obd_timeseries.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        (self.team / "cell_vit.csv").write_text("cell_id,voltage_v\n1,3.7\n", encoding="utf-8")
        manifest = dict(observation_rows=len(rows), columns=len(rows[0]), status="completed",
            battery_soc=dict(initial_bms_pct=60, final_bms_pct=59.9), **manifest)
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (self.team / "metadata.json").write_text(json.dumps(manifest), encoding="utf-8")
        return (self.team / "obd_timeseries.csv").read_bytes()

    def raw(self):
        path = self.team / "raw_input.csv"
        self.assertFalse(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, list(RAW_FIELDS))
            return reader.fieldnames, list(reader)

    def test_default_is_exactly_six_pack_columns_and_detailed_bytes_are_preserved(self):
        original = self.prepare()
        manifest = finalize_public_output(self.output)
        fields, rows = self.raw()
        self.assertEqual(tuple(fields), RAW_FIELDS)
        self.assertEqual([p.name for p in self.team.glob("*.csv")], ["raw_input.csv"])
        self.assertEqual(rows[0]["voltage_v"], "400.123456789")
        self.assertEqual(rows[0]["current_a"], "-12.3456789")
        self.assertEqual(rows[0]["timestamp_s"], "7200.125")
        self.assertEqual([r["cycle_id"] for r in rows], ["0", "0"])
        self.assertEqual([r["temperature_c"] for r in rows], ["23.5", "24"])
        self.assertEqual((self.output / "private/diagnostics/obd_timeseries.csv").read_bytes(), original)
        self.assertEqual(manifest["columns"], 6)
        self.assertEqual(manifest["battery_soc"]["final_bms_pct"], 59.9)
        self.assertEqual(manifest["public_export"]["temperature"], "fixed_module_sensor")
        self.assertEqual(manifest["public_export"]["temperature_channel_id"], "module_01_temperature_c")
        self.assertEqual(manifest["public_export"]["temperature_channels"], ["module_01_temperature_c"])
        self.assertEqual(manifest["public_export"]["csv_encoding"], "utf-8")
        self.assertFalse(manifest["public_export"]["byte_order_mark"])
        self.assertEqual(manifest["acquisition_metadata"]["temperature_channel_id"], "module_01_temperature_c")

    def test_temperature_is_a_fixed_sensor_not_a_mean_or_a_changing_extreme(self):
        rows = [dict(self.rows[0],module_01_temperature_c="23.500000",
                     module_02_temperature_c="18.5"),
                dict(self.rows[1],module_01_temperature_c="24.000000",
                     module_02_temperature_c="28.5")]
        self.prepare(rows)
        finalize_public_output(self.output)
        self.assertEqual([row["temperature_c"] for row in self.raw()[1]], ["23.500000", "24.000000"])

    def test_other_module_cannot_silently_replace_a_missing_fixed_sensor(self):
        row = dict(self.rows[0])
        row.pop("module_01_temperature_c")
        self.prepare([row])
        with self.assertRaisesRegex(ValueError, "fixed module_01 temperature sensor"):
            finalize_public_output(self.output)
        self.assertTrue((self.team / "obd_timeseries.csv").exists())
        self.assertFalse((self.team / "raw_input.csv").exists())

    def test_duplicate_or_backwards_time_within_one_cycle_is_rejected_before_publication(self):
        for final_time in ("7200.125", "7199.125"):
            with self.subTest(final_time=final_time):
                rows = [dict(self.rows[0],cycle_id="1"),
                        dict(self.rows[1],cycle_id="1",timestamp_s=final_time)]
                original = self.prepare(rows)
                with self.assertRaisesRegex(ValueError, "increase without duplicates"):
                    finalize_public_output(self.output)
                self.assertEqual((self.team / "obd_timeseries.csv").read_bytes(), original)
                self.assertFalse((self.team / "raw_input.csv").exists())

    def test_attempt_ids_and_partial_preparation_rows_are_not_filtered(self):
        rows = [dict(self.rows[0], cycle_id=str(cycle)) for cycle in (0, 8, 9)]
        self.prepare(rows, cycle_protocol=dict(completed_cycles=1, last_attempted_cycle_id=9),
                     lifetime=dict(battery_id="my_saved_battery"))
        manifest = finalize_public_output(self.output)
        _, raw = self.raw()
        self.assertEqual([r["cycle_id"] for r in raw], ["0", "8", "9"])
        self.assertEqual({r["vehicle_id"] for r in raw}, {"my_saved_battery"})
        self.assertEqual(manifest["cycle_protocol"]["completed_cycles"], 1)

    def test_sessions_become_private_without_rewriting_the_original_records(self):
        self.prepare()
        session = self.output / "sessions/cycle_000001/team_data"
        session.mkdir(parents=True)
        (session / "obd_timeseries.csv").write_text("original record", encoding="utf-8")
        finalize_public_output(self.output, vehicle_id="EV-005")
        self.assertFalse((self.output / "sessions").exists())
        self.assertEqual((self.output / "private/sessions/cycle_000001/team_data/obd_timeseries.csv").read_text(), "original record")
        self.assertEqual({r["vehicle_id"] for r in self.raw()[1]}, {"EV-005"})

    def test_invalid_numbers_fail_before_moving_diagnostics(self):
        for key in ("pack_voltage_v", "pack_current_a", "module_01_temperature_c"):
            with self.subTest(key=key):
                rows = [dict(self.rows[0], **{key:"nan"})]
                self.prepare(rows)
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    finalize_public_output(self.output)
                self.assertTrue((self.team / "obd_timeseries.csv").exists())
                self.assertFalse((self.team / "raw_input.csv").exists())

    def test_existing_raw_output_is_never_replaced(self):
        self.prepare()
        (self.team / "raw_input.csv").write_text("keep me", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already exists"):
            finalize_public_output(self.output)
        self.assertEqual((self.team / "raw_input.csv").read_text(), "keep me")

    def test_publication_failure_restores_originals_and_can_retry_without_recalculating(self):
        original = self.prepare()
        original_manifest = (self.output / "manifest.json").read_bytes()
        rename = Path.rename
        def fail_metadata_publish(path, target):
            if path.suffix == ".tmp" and Path(target).name == "metadata.json":
                raise OSError("injected publication failure")
            return rename(path, target)
        with patch.object(Path, "rename", fail_metadata_publish):
            with self.assertRaisesRegex(OSError, "injected"):
                finalize_public_output(self.output)
        self.assertEqual((self.team / "obd_timeseries.csv").read_bytes(), original)
        self.assertEqual((self.output / "manifest.json").read_bytes(), original_manifest)
        self.assertFalse((self.team / "raw_input.csv").exists())
        self.assertEqual(finalize_public_output(self.output)["columns"], 6)

    def test_cleanup_failure_does_not_mark_a_committed_run_failed(self):
        self.prepare()
        unlink = Path.unlink
        def fail_backup_cleanup(path, *args, **kwargs):
            if path.suffix == ".backup":
                raise OSError("injected cleanup failure")
            return unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", fail_backup_cleanup):
            manifest = finalize_public_output(self.output)
        self.assertEqual(manifest["columns"], 6)
        self.assertEqual(tuple(self.raw()[0]), RAW_FIELDS)
        self.assertTrue(list(self.output.rglob("*.backup")))

    def test_cli_itself_automatically_finalizes_without_a_conversion_command(self):
        import simulate
        config = self.output.parent / "config.json"
        # Stub the expensive plant/export only; exercise the real CLI publication hook.
        with patch.object(simulate, "read_config", return_value={}), \
             patch("evsim.simulator.run_simulation", return_value=dict(status="completed")), \
             patch("evsim.export.export_run", side_effect=lambda result, output:self.prepare()):
            self.team.rmdir(); self.output.rmdir()
            def export(result, output):
                self.team.mkdir(parents=True)
                self.prepare()
            with patch("evsim.export.export_run", side_effect=export):
                self.assertEqual(simulate.main(["--config", str(config), "--output", str(self.output)]), 0)
        self.assertEqual(tuple(self.raw()[0]), RAW_FIELDS)


if __name__ == "__main__":
    unittest.main()
