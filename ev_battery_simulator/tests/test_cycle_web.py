"""Cycle UI requests must retain route physics and truthful endpoint semantics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import control_panel
from evsim.config import ConfigError
from evsim.history import HistoryStore
from evsim.web_config import from_web, preview


def payload():
    return dict(interface_version=4,driving_mode="general",distance_km=1,speed_kph=40,
        park_time=10,park_unit="minutes",temperature_c=25,initial_soc_pct=60,
        hard_acceleration_count=1,hard_braking_count=1,seed=42,
        lifetime_enabled=True,battery_id="cycle_ev_001",cycle_count=3,
        discharge_stop_mode="soc",lower_soc_pct=20,upper_soc_pct=80,
        post_charge_rest_minutes=5,charge_kw=7,charger_type="AC")


def plain_payload():
    p=payload()
    allowed={"interface_version","driving_mode","distance_km","speed_kph","park_time","park_unit",
             "temperature_c","initial_soc_pct","hard_acceleration_count","hard_braking_count","seed"}
    p={key:value for key,value in p.items() if key in allowed}
    p["interface_version"]=3
    return p


class CycleWebTests(unittest.TestCase):
    def test_soc_cycle_has_endpoint_driving_charge_and_requested_rests(self):
        c=from_web(payload())
        self.assertEqual(c["cycling"]["cycle_count"],3)
        self.assertEqual(c["lifetime"],dict(enabled=True,battery_id="cycle_ev_001",repeat_days=1))
        self.assertEqual([p["cycle_stage"] for p in c["phases"]],
            ["discharge","rest_after_discharge","charge","rest_after_charge"])
        drive,park,charge,rest=c["phases"]
        self.assertEqual((drive["stop_when"],drive["stop_soc_pct"],drive["repeat_profile"]),("below",20,True))
        self.assertEqual(drive["duration_s"],43200)
        self.assertEqual(park["duration_s"],600)
        self.assertEqual((charge["stop_when"],charge["stop_soc_pct"]),("above",80))
        self.assertEqual(charge["charger_efficiency"],.93)
        self.assertEqual(rest["duration_s"],300)
        self.assertEqual(c["battery"]["charge_target_soc_pct"],80)

    def test_cycle_does_not_reset_initial_soc_or_fill_to_a_day(self):
        c=from_web(payload())
        self.assertEqual(c["battery"]["initial_soc_pct"],60)
        self.assertNotIn("overnight_park",[p["name"] for p in c["phases"]])
        self.assertNotEqual(sum(p["duration_s"] for p in c["phases"]),86400)

    def test_distance_cycle_ends_after_one_preserved_route(self):
        p=payload();p["discharge_stop_mode"]="distance";p["lower_soc_pct"]=90
        c=from_web(p);ordinary=from_web(plain_payload())
        drive=c["phases"][0]
        self.assertEqual(drive["duration_s"],ordinary["phases"][0]["duration_s"])
        self.assertEqual(drive["data_drive"],ordinary["phases"][0]["data_drive"])
        self.assertEqual(c["vehicle"],ordinary["vehicle"])
        self.assertNotIn("repeat_profile",drive)
        self.assertNotIn("stop_soc_pct",drive)

    def test_zero_rests_are_omitted_and_dc_efficiency_retained(self):
        p=payload();p.update(park_time=0,post_charge_rest_minutes=0,charger_type="DC")
        c=from_web(p)
        self.assertEqual([q["mode"] for q in c["phases"]],["drive","charge"])
        self.assertEqual(c["phases"][-1]["charger_efficiency"],.96)

    def test_real_rest_times_may_extend_beyond_a_calendar_day(self):
        p=payload();p.update(park_time=24,park_unit="hours",post_charge_rest_minutes=1440)
        c=from_web(p)
        self.assertEqual(c["phases"][1]["duration_s"],86400)
        self.assertEqual(c["phases"][-1]["duration_s"],86400)
        self.assertEqual(c["phases"][-1]["sample_period_s"],300)

    def test_invalid_cycle_counts_are_not_coerced(self):
        for value in (0,10001,1.5,True,"3",float("nan"),None):
            with self.subTest(value=value):
                p=payload();p["cycle_count"]=value
                with self.assertRaises(ConfigError):from_web(p)

    def test_soc_bounds_and_one_percentage_point_span_are_enforced(self):
        for lower,upper in ((10,80),(20,96),(20,20),(20,20.5),(90,80)):
            with self.subTest(lower=lower,upper=upper):
                p=payload();p.update(lower_soc_pct=lower,upper_soc_pct=upper)
                with self.assertRaises(ConfigError):from_web(p)
        p=payload();p.update(lower_soc_pct=20,upper_soc_pct=21)
        self.assertEqual(from_web(p)["cycling"]["upper_soc_pct"],21)

    def test_rest_and_charger_validation_are_explicit(self):
        cases={"post_charge_rest_minutes":[-1,1441,True,float("inf"),.001],
               "charger_type":["fast",None],"discharge_stop_mode":["time",None],
               "charge_kw":[True,0,151,float("nan")]}
        for name,values in cases.items():
            for value in values:
                with self.subTest(name=name,value=value):
                    p=payload();p[name]=value
                    with self.assertRaises(ConfigError):from_web(p)

    def test_net_charger_power_must_exceed_auxiliary_consumption(self):
        p=payload();p["charge_kw"]=.1
        with self.assertRaisesRegex(ConfigError,"보조 소비전력"):
            from_web(p)

    def test_unknown_or_retired_controls_are_rejected(self):
        for extra in ("repeat_days","charge_minutes","unknown_cycle_field"):
            p=payload();p[extra]=5
            with self.subTest(extra=extra),self.assertRaises(ConfigError):from_web(p)

    def test_cycle_requires_enabled_history_and_complete_protocol(self):
        for value in (False,1,"true",None):
            p=payload();p["lifetime_enabled"]=value
            with self.subTest(value=value),self.assertRaises(ConfigError):from_web(p)
        p=payload();del p["upper_soc_pct"]
        with self.assertRaises(ConfigError):from_web(p)

    def test_unsafe_battery_ids_are_rejected(self):
        for name in ("", "../other", "a/b", "우리팩", "a"*65):
            p=payload();p["battery_id"]=name
            with self.subTest(name=name),self.assertRaises(ConfigError):from_web(p)

    def test_preview_separates_pattern_time_from_unknown_cycle_duration(self):
        result=preview(payload())
        cp=result["cycle_protocol"]
        self.assertEqual(cp["requested_cycles"],3)
        self.assertEqual(cp["discharge_stop_mode"],"soc")
        self.assertFalse(cp["preparation_counted_as_cycle"])
        self.assertTrue(cp["cycle_is_not_efc"])
        self.assertEqual(cp["termination_tolerance_pct"],.05)
        self.assertIsNone(result["estimated_cycle_duration_s"])
        self.assertNotIn("daily_duration_s",result["lifetime"])
        self.assertGreater(result["drive_duration_s"],0)
        self.assertLess(result["drive_duration_s"],result["maximum_cycle_duration_s"])

    def test_existing_single_trip_remains_nonpersistent(self):
        result=from_web(plain_payload())
        self.assertNotIn("cycling",result)
        self.assertNotIn("lifetime",result)

    def test_worker_dispatch_and_public_cycle_download(self):
        for p,script in ((payload(),"run_cycles.py"),(plain_payload(),"simulate.py")):
            with self.subTest(script=script),TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".cycle_web_") as folder:
                process=Mock();process.poll.return_value=0
                with patch.object(control_panel,"ROOT",Path(folder)),patch.object(control_panel.subprocess,"Popen",return_value=process) as launch:
                    control_panel.App().start(p)
                self.assertEqual(Path(launch.call_args.args[0][1]).name,script)
        self.assertIn("team_data/raw_input.csv",control_panel.PUBLIC_FILES)
        self.assertNotIn("team_data/cycle_summary.csv",control_panel.PUBLIC_FILES)
        self.assertNotIn("private/final_checkpoint.json",control_panel.PUBLIC_FILES)

    def test_public_inventory_exposes_counts_without_hidden_truth(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".cycle_inventory_") as folder:
            store=HistoryStore(Path(folder)/"history.sqlite3")
            session=store.open_session("cycle_ev",{"chemistry":"NMC"},initial_state={"true_q":123})
            store.commit_session("cycle_ev",0,{"true_q":124},{"completed_cycles":2,"last_cycle_id":3,
                "soh_true_pct":97,"future_rul_efc":800},"completed",session_id=session["session_id"])
            records=control_panel.App().batteries(store)
        self.assertEqual(records[0]["summary"],{"completed_cycles":2,"last_cycle_id":3})
        self.assertNotIn("true_q",str(records))
        self.assertNotIn("future_rul",str(records))


if __name__=="__main__":unittest.main()
