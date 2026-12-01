"""Lifetime web contracts, calendar schedule, and public-history boundaries."""
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import control_panel
from evsim.config import ConfigError
from evsim.history import HistoryStore
from evsim.web_config import from_web, preview


@contextmanager
def workspace_temp():
    base=Path(__file__).resolve().parent
    with TemporaryDirectory(dir=base,prefix=".lifetime_web_") as folder:
        if not Path(folder).resolve().is_relative_to(base):
            raise RuntimeError("Test cleanup must stay inside the workspace")
        yield folder


def payload(enabled=True):
    result=dict(interface_version=3,driving_mode="general",distance_km=1,speed_kph=40,
        park_time=60,park_unit="minutes",temperature_c=25,initial_soc_pct=60,
        hard_acceleration_count=0,hard_braking_count=0,seed=42)
    if enabled:
        result.update(lifetime_enabled=True,battery_id="my_ev_001",repeat_days=30,
            charge_minutes=90,charge_kw=7,charger_type="AC")
    return result


class LifetimeWebTests(unittest.TestCase):
    def test_daily_schedule_retains_drive_park_charge_and_fills_day(self):
        config=from_web(payload())
        self.assertEqual(config["lifetime"],dict(enabled=True,battery_id="my_ev_001",repeat_days=30))
        self.assertEqual([phase["mode"] for phase in config["phases"]],["drive","rest","charge","rest"])
        self.assertAlmostEqual(sum(phase["duration_s"] for phase in config["phases"]),86400)
        self.assertEqual(config["phases"][1]["duration_s"],3600)
        self.assertEqual(config["phases"][2]["duration_s"],5400)
        self.assertEqual(config["phases"][2]["charger_power_kw"],7)
        self.assertEqual(config["phases"][-1]["sample_period_s"],300)
        self.assertEqual(config["battery"]["charge_target_soc_pct"],80)

    def test_charge_zero_skips_charger_without_erasing_park_time(self):
        p=payload(); p["charge_minutes"]=0
        config=from_web(p)
        self.assertEqual([phase["mode"] for phase in config["phases"]],["drive","rest","rest"])
        self.assertEqual(config["phases"][1]["duration_s"],3600)
        self.assertAlmostEqual(sum(phase["duration_s"] for phase in config["phases"]),86400)

    def test_single_drive_payload_remains_a_single_session(self):
        config=from_web(payload(False))
        self.assertNotIn("lifetime",config)
        self.assertEqual([phase["mode"] for phase in config["phases"]],["drive","rest"])
        self.assertLess(sum(phase["duration_s"] for phase in config["phases"]),86400)

    def test_preview_distinguishes_daily_duration_from_total_requested_days(self):
        result=preview(payload())
        self.assertEqual(result["lifetime"]["repeat_days"],30)
        self.assertEqual(result["lifetime"]["daily_duration_s"],86400)
        self.assertEqual(result["lifetime"]["total_requested_duration_s"],30*86400)
        self.assertGreater(result["drive_duration_s"],0)

    def test_total_daily_schedule_cannot_exceed_twenty_four_hours(self):
        p=payload(); p["park_time"]=24; p["park_unit"]="hours"
        with self.assertRaisesRegex(ConfigError,"24"):
            from_web(p)

    def test_battery_id_rejects_paths_unicode_and_empty_names(self):
        for value in ("../battery","a/b","C:\\battery","뽀삐","", "x"*65,False,None):
            with self.subTest(value=value):
                p=payload(); p["battery_id"]=value
                with self.assertRaises(ConfigError):
                    from_web(p)

    def test_repeat_days_requires_bounded_integer(self):
        for value in (0,3651,1.5,True,"10",None):
            with self.subTest(value=value):
                p=payload(); p["repeat_days"]=value
                with self.assertRaises(ConfigError):
                    from_web(p)

    def test_charge_duration_power_and_type_are_validated(self):
        for name,values in {"charge_minutes":[-1,601,True,float("nan")],
                            "charge_kw":[0,151,True,float("inf")],
                            "charger_type":["fast",None]}.items():
            for value in values:
                with self.subTest(name=name,value=value):
                    p=payload(); p[name]=value
                    with self.assertRaises(ConfigError):
                        from_web(p)

    def test_lifetime_enable_cannot_be_coerced_and_conditions_are_complete(self):
        p=payload(); p["lifetime_enabled"]="true"
        with self.assertRaises(ConfigError):
            from_web(p)
        p=payload(); del p["battery_id"]
        with self.assertRaises(ConfigError):
            from_web(p)
        p=payload(); p["lifetime_enabled"]=False
        with self.assertRaises(ConfigError):
            from_web(p)

    def test_public_battery_inventory_excludes_private_snapshot_and_labels(self):
        with workspace_temp() as folder:
            store=HistoryStore(Path(folder)/"history.sqlite3")
            opened=store.open_session("test_ev",{"chemistry":"NMC"},initial_state={"private_secret":123})
            store.commit_session("test_ev",0,{"private_secret":456},
                {"soc_bms_pct":58.2,"soh_bms_pct":95.4,"odometer_km":111,
                 "lifetime_elapsed_s":86400,"efc_discharge":0.2,
                 "soh_estimation_status":"valid_hold","soh_true_pct":94.1,
                 "output_path":"C:/private/run","future_rul_efc":999},
                "completed",session_id=opened["session_id"])
            result=control_panel.App().batteries(store)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["battery_id"],"test_ev")
        self.assertEqual(result[0]["revision"],1)
        self.assertEqual(result[0]["summary"]["soc_bms_pct"],58.2)
        serialized=str(result)
        for forbidden in ("private_secret","snapshot","soh_true_pct","future_rul_efc","output_path","compatibility"):
            self.assertNotIn(forbidden,serialized)

    def test_worker_selects_lifetime_entry_point_only_for_lifetime(self):
        for enabled,expected in ((True,"run_lifetime.py"),(False,"simulate.py")):
            with self.subTest(enabled=enabled),workspace_temp() as folder:
                process=Mock(); process.poll.return_value=0
                with patch.object(control_panel,"ROOT",Path(folder)),patch.object(
                        control_panel.subprocess,"Popen",return_value=process) as launch:
                    control_panel.App().start(payload(enabled))
                self.assertEqual(Path(launch.call_args.args[0][1]).name,expected)

    def test_only_public_lifetime_downloads_are_exposed(self):
        for name in ("raw_input.csv","metadata.json","model_contract.json","observation_analysis.json"):
            self.assertIn("team_data/"+name,control_panel.PUBLIC_FILES)
        for name in ("private/aging_truth.csv","history/batteries.sqlite3","private/checkpoint.json",
                     "team_data/lifetime_history.csv","team_data/soh_estimation.csv",
                     "team_data/lifetime_summary.csv","team_data/obd_timeseries.csv",
                     "team_data/cell_vit.csv"):
            self.assertNotIn(name,control_panel.PUBLIC_FILES)


if __name__=="__main__":
    unittest.main()
