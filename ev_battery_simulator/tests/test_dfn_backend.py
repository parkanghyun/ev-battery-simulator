"""Retain the existing condition contract while separating DFN identities."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evsim.backend import history_compatibility, history_db_path
from evsim.config import ROOT, ConfigError, read_config, validate_config
from evsim.history import HistoryStore, HistoryError
from evsim.web_config import from_web, _from_web_request


def request():
    return dict(interface_version=4, driving_mode="general", distance_km=.05, speed_kph=20,
                park_time=0, park_unit="minutes", temperature_c=20, initial_soc_pct=60,
                hard_acceleration_count=0, hard_braking_count=0, seed=42,
                lifetime_enabled=True, battery_id="dfn_backend_test", cycle_count=2,
                discharge_stop_mode="distance", lower_soc_pct=20, upper_soc_pct=60,
                post_charge_rest_minutes=0, charge_kw=11, charger_type="AC")


class DFNBackendTests(unittest.TestCase):
    def test_existing_ui_contract_preserves_protocol_with_calibrated_dfn_vehicle(self):
        payload = request()
        old, new = _from_web_request(payload), from_web(payload)
        self.assertEqual(new["battery"]["model"], "DFN")
        self.assertEqual(new["battery"]["parameter_set"], "TUM_ID3_E78_DFN")
        self.assertEqual(old["battery"]["model"], "Thevenin")
        for key in ("phases", "bms", "sensors", "cycling", "lifetime", "seed"):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual(new["vehicle"]["power_model"]["model_id"],"id3_interval_power_v1")
        self.assertEqual(new["vehicle"]["initial_odometer_km"],old["vehicle"]["initial_odometer_km"])
        self.assertEqual(new["battery"]["initial_soc_pct"], old["battery"]["initial_soc_pct"])

    def test_history_defaults_are_separate_without_renaming_existing_ids(self):
        new = from_web(request())
        old = read_config(ROOT / "configs/cycles_demo.json")
        self.assertEqual(history_db_path(new), ROOT / "history/dfn_batteries.sqlite3")
        self.assertEqual(history_db_path(old), ROOT / "history/batteries.sqlite3")
        explicit = ROOT / ".test_tmp/isolated.sqlite3"
        self.assertEqual(history_db_path(new, explicit), explicit)
        self.assertEqual(history_db_path(old, explicit), explicit)
        self.assertEqual(history_compatibility(old)["model"], "cell_resolved_2RC_aging_v1")

    def test_changed_conditions_keep_identity_but_a_model_change_does_not(self):
        first = from_web(request())
        p = request(); p.update(distance_km=.1, temperature_c=5, initial_soc_pct=70, speed_kph=30)
        second = from_web(p)
        a, b = history_compatibility(first), history_compatibility(second)
        self.assertEqual(a, b)
        self.assertNotEqual(a, history_compatibility(_from_web_request(request())))
        (ROOT / ".test_tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT/".test_tmp", prefix="dfn_identity_") as folder:
            store = HistoryStore(Path(folder)/"history.sqlite3")
            opened = store.open_session("same_car", a, initial_state={"DFN_state": [1, 2, 3]})
            store.commit_session("same_car", 0, {"DFN_state": [4, 5, 6]},
                                 {"completed_cycles": 2}, "completed", session_id=opened["session_id"])
            resumed = store.open_session("same_car", b, initial_state={"must_not_reset": True})
            self.assertEqual(resumed["snapshot"], {"DFN_state": [4, 5, 6]})
            with self.assertRaises(HistoryError):
                store.open_session("same_car", history_compatibility(_from_web_request(request())),
                                   initial_state={"must_not_reset": True})
            self.assertEqual(store.get_battery("same_car")["snapshot"], {"DFN_state": [4, 5, 6]})

    def test_unsupported_dfn_parallel_circuit_and_double_aging_are_rejected(self):
        c = from_web(request())
        for change in ({"parallel_cells": 3}, {"enable_sei": True}, {"cell_variation_enabled": False}):
            bad = deepcopy(c); bad["battery"].update(change)
            with self.subTest(change=change), self.assertRaises(ConfigError):
                validate_config(bad)


if __name__ == "__main__":
    unittest.main()
