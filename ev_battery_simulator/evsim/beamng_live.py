"""Read a manually driven BeamNG.tech vehicle without controlling the game."""

from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
import math
import time


class BeamNGStreamError(RuntimeError):
    """The current BeamNG drive cannot be captured as a continuous trace."""


@dataclass(frozen=True)
class BeamNGSpeedEdge:
    time_s: int
    sim_time_s: float
    speed_kph: float
    vehicle_id: str
    grade_pct: float = 0.0


def iter_beamng_speed_edges(
    host: str = "127.0.0.1",
    port: int = 25252,
    *,
    duration_s: int = 120,
    poll_hz: float = 10.0,
    max_sample_gap_s: float = 0.5,
    start_on_motion: bool = False,
) -> Iterator[BeamNGSpeedEdge]:
    """Yield speeds at elapsed seconds 0 through duration, inclusive.

    The first edge records the first sensor's simulation time as the origin.
    Later edges interpolate between adjacent polls in simulation time. Run
    this generator on a dedicated reader if processing an edge may block.
    Close the generator when ending a capture before its target duration.
    """
    if type(duration_s) is not int or duration_s < 1:
        raise ValueError("duration_s must be a positive integer")
    if not math.isfinite(poll_hz) or poll_hz <= 0:
        raise ValueError("poll_hz must be positive and finite")
    if not math.isfinite(max_sample_gap_s) or max_sample_gap_s <= 0:
        raise ValueError("max_sample_gap_s must be positive and finite")

    try:
        from beamngpy import BeamNGpy
    except ImportError as exc:
        raise BeamNGStreamError("Install the BeamNGpy version matching the running game.") from exc

    try:
        with ExitStack() as detach:
            bng = BeamNGpy(host, port, socket_timeout=5)
            bng.open(launch=False)
            detach.callback(bng.disconnect)

            player = _player_vehicle(bng)
            vehicle_id = player[0]
            vehicle = bng.vehicles.get_current(include_config=False).get(vehicle_id)
            if vehicle is None:
                raise BeamNGStreamError("The player vehicle changed before capture started.")
            vehicle.connect(bng)
            detach.callback(vehicle.disconnect)
            raw_samples = _read_speeds(bng, vehicle, player, interval_s=1.0 / poll_hz)
            if start_on_motion:
                raw_samples = _from_first_motion(raw_samples, max_sample_gap_s)
            yield from _resample_speed_edges(raw_samples, vehicle_id, duration_s, max_sample_gap_s)
    except BeamNGStreamError:
        raise
    except Exception as exc:
        raise BeamNGStreamError(f"BeamNG connection or sensor read failed: {exc}") from exc


def _player_vehicle(bng) -> tuple[str, int]:
    player = bng.vehicles.get_player_vehicle_id()
    vehicle_id = player.get("vid")
    object_id = player.get("id")
    if not vehicle_id or object_id is None:
        raise BeamNGStreamError("BeamNG has no active player vehicle. Enter a drive before recording.")
    return vehicle_id, object_id


def _read_speeds(bng, vehicle, player: tuple[str, int], *, interval_s: float) -> Iterator[tuple[float, float]]:
    while True:
        poll_started = time.monotonic()
        if _player_vehicle(bng) != player:
            raise BeamNGStreamError("BeamNG player vehicle changed during capture.")
        vehicle.sensors.poll("state")
        state = vehicle.state
        vx, vy, vz = state["vel"]
        yield float(state["time"]), 3.6 * math.hypot(vx, vy, vz)
        time.sleep(max(0.0, poll_started + interval_s - time.monotonic()))


def _from_first_motion(samples, max_sample_gap_s):
    previous = None
    for sample in samples:
        if sample[1] >= 1.0:
            if previous is not None and 0 <= sample[0] - previous[0] <= max_sample_gap_s:
                yield previous
            yield sample
            yield from samples
            return
        previous = sample


def _resample_speed_edges(
    raw_samples: Iterable[tuple[float, float]],
    vehicle_id: str,
    duration_s: int,
    max_gap_s: float,
) -> Iterator[BeamNGSpeedEdge]:
    origin = previous_time = None
    previous_speed = 0.0
    next_edge = 1
    for raw_time, speed_kph in raw_samples:
        if not (math.isfinite(raw_time) and math.isfinite(speed_kph)) or raw_time < 0 or speed_kph < 0:
            raise BeamNGStreamError("BeamNG returned an invalid simulation time or speed.")
        if previous_time is None:
            origin = previous_time = raw_time
            previous_speed = speed_kph
            yield BeamNGSpeedEdge(0, origin, speed_kph, vehicle_id)
            continue

        delta = raw_time - previous_time
        if delta < 0:
            raise BeamNGStreamError(f"BeamNG simulation clock reset: {previous_time:.6f} s to {raw_time:.6f} s.")
        if delta == 0:
            continue  # Pausing the simulator can return the same sample repeatedly.
        if delta > max_gap_s:
            raise BeamNGStreamError(f"BeamNG simulation sample gap {delta:.3f} s exceeds {max_gap_s:.3f} s.")

        while origin + next_edge <= raw_time:
            edge_time = origin + next_edge
            fraction = (edge_time - previous_time) / delta
            edge_speed = previous_speed + fraction * (speed_kph - previous_speed)
            yield BeamNGSpeedEdge(next_edge, edge_time, edge_speed, vehicle_id)
            if next_edge == duration_s:
                return
            next_edge += 1
        previous_time, previous_speed = raw_time, speed_kph

    raise BeamNGStreamError("BeamNG sample source ended before the target duration.")
