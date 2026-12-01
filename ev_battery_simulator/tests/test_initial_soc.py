"""Web initial-SOC mapping checks without executing a battery simulation."""
import unittest

from evsim.config import ConfigError
from evsim.web_config import from_web, preview


def payload():
    return dict(interface_version=3, driving_mode="general", distance_km=1,
        speed_kph=40, park_time=0, park_unit="minutes", temperature_c=25,
        hard_acceleration_count=0, hard_braking_count=0, seed=42)


class InitialSOCWebTests(unittest.TestCase):
    def test_selected_soc_reaches_actual_battery_configuration(self):
        configs=[]
        for soc in (20,80):
            p=payload()
            p["initial_soc_pct"]=soc
            config=from_web(p)
            self.assertEqual(config["battery"]["initial_soc_pct"],soc)
            self.assertTrue(config["battery"]["cell_variation_enabled"])
            configs.append(config)
        # Only the battery starting state changes; the requested route is held.
        self.assertEqual(configs[0]["phases"],configs[1]["phases"])
        self.assertEqual(configs[0]["battery"]["minimum_soc_pct"],10)
        self.assertEqual(configs[1]["battery"]["charge_target_soc_pct"],85)

    def test_older_v3_payload_keeps_previous_sixty_percent_default(self):
        self.assertEqual(from_web(payload())["battery"]["initial_soc_pct"],60)

    def test_preview_echoes_validated_initial_soc(self):
        p=payload()
        p["initial_soc_pct"]=37.5
        result=preview(p)
        self.assertEqual(result["initial_soc_pct"],37.5)
        self.assertEqual(result["distance_km"],1)
        self.assertGreater(result["drive_duration_s"],0)

    def test_valid_boundaries_and_fractional_soc(self):
        for soc in (11,95,62.5):
            with self.subTest(soc=soc):
                p=payload()
                p["initial_soc_pct"]=soc
                self.assertEqual(from_web(p)["battery"]["initial_soc_pct"],soc)

    def test_invalid_soc_is_rejected_without_coercion(self):
        for soc in (False,True,float("nan"),float("inf"),10,96,"60",None):
            with self.subTest(soc=soc):
                p=payload()
                p["initial_soc_pct"]=soc
                with self.assertRaises(ConfigError):
                    from_web(p)

    def test_unexpected_fields_still_rejected(self):
        p=payload()
        p["initial_soc_pct"]=80
        p["unrecognized_soc"]=50
        with self.assertRaises(ConfigError):
            from_web(p)


if __name__=="__main__":
    unittest.main()
