from contextlib import closing
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evsim.beamng_live import BeamNGStreamError, iter_beamng_speed_edges


class BeamNGLiveTests(unittest.TestCase):
    def setUp(self):
        self.vehicle = Mock()
        self.game = Mock()
        self.game.vehicles.get_player_vehicle_id.return_value = {"vid": "taxi", "id": 42}
        self.game.vehicles.get_current.return_value = {"taxi": self.vehicle}
        beamngpy = SimpleNamespace(BeamNGpy=Mock(return_value=self.game))
        self.enterContext(patch.dict(sys.modules, beamngpy=beamngpy))
        self.enterContext(patch("evsim.beamng_live.time.sleep"))

    def _set_states(self, readings):
        readings = iter(readings)

        def poll(sensor):
            self.assertEqual(sensor, "state")
            timestamp, speed_mps = next(readings)
            self.vehicle.state = {"time": timestamp, "vel": (speed_mps, 0, 0)}

        self.vehicle.sensors.poll.side_effect = poll

    def test_elapsed_edges_interpolate_and_skip_duplicate_time(self):
        self._set_states([
            (10.25, 0.0), (10.50, 2.5), (10.75, 5.0), (11.0, 7.5),
            (11.0, 999.0), (11.5, 12.5), (11.75, 15.0), (12.25, 20.0),
        ])
        edges = list(iter_beamng_speed_edges(duration_s=2))
        self.assertEqual([edge.time_s for edge in edges], [0, 1, 2])
        self.assertEqual([edge.sim_time_s for edge in edges], [10.25, 11.25, 12.25])
        self.assertEqual([edge.speed_kph for edge in edges], [0.0, 36.0, 72.0])
        self.assertTrue(all(edge.vehicle_id == "taxi" and edge.grade_pct == 0.0 for edge in edges))
        self.game.open.assert_called_once_with(launch=False)
        self.vehicle.connect.assert_called_once_with(self.game)
        self.vehicle.disconnect.assert_called_once_with()
        self.game.disconnect.assert_called_once_with()
        self.game.close.assert_not_called()

    def test_clock_reset_and_missing_samples_abort(self):
        for invalid_time, reason in [(9.9, "clock reset"), (10.7, "sample gap")]:
            with self.subTest(reason=reason):
                self._set_states([(10.0, 1.0), (invalid_time, 1.0)])
                with self.assertRaisesRegex(BeamNGStreamError, reason):
                    list(iter_beamng_speed_edges(duration_s=1))

    def test_motion_trigger_uses_last_stationary_sample_as_origin(self):
        self._set_states([(10.0, 0.0), (10.5, 0.0), (11.0, 0.0),
                          (11.25, 1.0), (11.5, 2.0), (12.0, 3.0)])
        edges = list(iter_beamng_speed_edges(duration_s=1, start_on_motion=True))
        self.assertEqual([edge.sim_time_s for edge in edges], [11.0, 12.0])
        self.assertAlmostEqual(edges[1].speed_kph, 10.8)

    def test_same_name_with_new_vehicle_id_aborts(self):
        self._set_states([(10.0, 1.0)])
        with closing(iter_beamng_speed_edges(duration_s=1)) as edges:
            self.assertEqual(next(edges).time_s, 0)
            self.game.vehicles.get_player_vehicle_id.return_value = {"vid": "taxi", "id": 43}
            with self.assertRaisesRegex(BeamNGStreamError, "vehicle changed"):
                next(edges)
        self.game.disconnect.assert_called_once_with()
        self.vehicle.disconnect.assert_called_once_with()

    def test_early_close_detaches_without_closing_game(self):
        self._set_states([(10.0, 1.0)])
        with closing(iter_beamng_speed_edges(duration_s=1)) as edges:
            self.assertEqual(next(edges).time_s, 0)
        self.game.disconnect.assert_called_once_with()
        self.vehicle.disconnect.assert_called_once_with()
        self.game.close.assert_not_called()
