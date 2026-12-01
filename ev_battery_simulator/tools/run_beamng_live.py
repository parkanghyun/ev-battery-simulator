"""Send one M50T pack observation per BeamNG simulation second."""

import argparse
from contextlib import ExitStack, closing
from functools import partial
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
from queue import Empty
import sys
from threading import Event, Thread
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

from evsim.beamng_live import BeamNGStreamError, iter_beamng_speed_edges
from evsim.live_transport import DeliveryError, LiveOutbox, TelemetrySender, make_receiver
from evsim.public_output import TEMPERATURE_CHANNEL


def log(message):
    print(message, flush=True)


def capture_edges(edges, output, stop):
    try:
        with closing(edges()) as source:
            for edge in source:
                if stop.is_set():
                    return
                output.put((edge, time.time()))
    except Exception as exc:
        output.put(str(exc))
    finally:
        output.put(None)


class LiveDrive:
    preserve_time = True
    path = None

    def __init__(self, seconds, edges, on_start, on_row, *, wait_for_motion=False):
        self.times = range(seconds + 1)
        self.edges = edges
        self.on_start = on_start
        self.on_row = on_row
        self.wait_for_motion = wait_for_motion
        self.samples = []
        self.process = None
        self.context = get_context("spawn")
        self.queue = self.context.Queue()
        self.stop = self.context.Event()

    def _sample(self, index):
        if self.process is None:
            self.on_start()
            self.process = self.context.Process(target=capture_edges, args=(self.edges, self.queue, self.stop),
                                                name="beamng-sensors", daemon=True)
            self.process.start()
        while len(self.samples) <= index:
            try:
                sample = self.queue.get(timeout=300 if self.wait_for_motion and not self.samples else 20)
            except Empty as exc:
                raise BeamNGStreamError("No next BeamNG sample before the timeout. Check pause or the game connection.") from exc
            if isinstance(sample, str):
                raise BeamNGStreamError(sample)
            if sample is None or sample[0].time_s != len(self.samples):
                raise BeamNGStreamError("BeamNG did not produce a continuous speed trace")
            self.samples.append(sample)
        return self.samples[index]

    def at(self, time_s, duration_s):
        start, end = math.floor(time_s), min(self.times[-1], math.ceil(time_s))
        a, _ = self._sample(start)
        b, _ = self._sample(end)
        weight = time_s - start
        return (a.speed_kph + weight * (b.speed_kph - a.speed_kph),
                a.grade_pct + weight * (b.grade_pct - a.grade_pct))

    def conditions_at(self, time_s, duration_s):
        return {}

    def publish(self, second, observation):
        edge, received = self._sample(second)
        self.on_row(edge, received, observation)

    def close(self):
        self.stop.set()
        if self.process is not None and self.process.pid is not None:
            self.process.join(timeout=6)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
            self.process.close()
        self.queue.close()


def send_pending(sender, wake, done):
    last_error = None
    while True:
        wake.wait(timeout=0.25)
        wake.clear()
        stopping = done.is_set()
        try:
            while sender.flush():
                pass
            last_error = None
        except DeliveryError as exc:
            if str(exc) != last_error:
                log(f"DELIVERY_RETRY {exc}")
                last_error = str(exc)
            if done.wait(timeout=0.5):
                return
        if stopping:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=120, choices=range(1, 3601), metavar="1..3600")
    parser.add_argument("--vehicle-id", default="BEAMNG-TAXI-001")
    parser.add_argument("--beamng-host", default="127.0.0.1")
    parser.add_argument("--beamng-port", type=int, default=25252)
    parser.add_argument("--initial-soc", type=float, default=60.)
    parser.add_argument("--ambient-c", type=float, default=25.)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-file", type=Path)
    parser.add_argument("--start-on-motion", action="store_true")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--temporary-receiver", action="store_true")
    destination.add_argument("--url")
    args = parser.parse_args()

    from evsim.simulator import run_simulation
    from evsim.m50t_long_rom import M50TLongROMVehiclePack

    config = json.loads((ROOT / "configs/m50t_dfn.json").read_text(encoding="utf-8"))
    config["scenario_id"] = "beamng_live"
    config["battery"].update(initial_soc_pct=args.initial_soc, initial_temperature_c=args.ambient_c)
    config["sensors"]["enabled"] = False
    config["phases"] = [dict(name="beamng_live", mode="drive", duration_s=args.seconds,
                             ambient_temperature_c=args.ambient_c)]
    config.pop("lifetime", None)

    def prepared_pack(cfg, progress, checkpoint=None):
        pack = M50TLongROMVehiclePack(cfg, progress, checkpoint)
        initial = pack._snapshot()
        try:
            # Compile the one-second solver before reading the game, then undo the trial.
            log("WARMING_SOLVER")
            pack.step(1., 5., args.ambient_c)
            pack._restore(initial)
        except BaseException:
            pack.close()
            raise
        return pack

    args.output.mkdir(parents=True, exist_ok=False)
    outbox = LiveOutbox(args.output / "outbox.sqlite3")
    run_id = uuid4().hex
    wake, done = Event(), Event()

    def start():
        log(f"READY run_id={run_id} target={args.seconds}s")
        if args.start_file is not None:
            deadline = time.monotonic() + 900
            while not args.start_file.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError("No start signal after 15 minutes")
                time.sleep(0.1)
        log(f"CAPTURE_START unix_s={time.time():.6f}")

    def publish(edge, ready_at, observation):
        second = edge.time_s
        row = dict(vehicle_id=args.vehicle_id, cycle_id=0, timestamp_s=second,
                   voltage_v=float(observation["pack_voltage_v"]),
                   current_a=float(observation["pack_current_a"]),
                   temperature_c=float(observation[TEMPERATURE_CHANNEL]))
        outbox.enqueue(run_id, second, row)
        wake.set()
        log(f"ROW second={second} speed_kph={edge.speed_kph:.3f} edge_at={ready_at:.6f} "
            f"queued_at={time.time():.6f} limited={observation['power_limited']} "
            f"requested_kw={observation['requested_pack_power_kw']:.3f}")

    drive = LiveDrive(args.seconds, partial(iter_beamng_speed_edges, args.beamng_host, args.beamng_port,
                      duration_s=args.seconds, start_on_motion=args.start_on_motion), start, publish,
                      wait_for_motion=args.start_on_motion)
    with ExitStack() as cleanup:
        url = args.url
        if args.temporary_receiver:
            receiver = cleanup.enter_context(make_receiver(args.output / "inbox.sqlite3", port=0, token=""))
            service = Thread(target=receiver.serve_forever, daemon=True)
            service.start()
            cleanup.callback(receiver.shutdown)
            url = f"http://127.0.0.1:{receiver.server_port}/telemetry"
            log(f"RECEIVER {url}")
        sender = TelemetrySender(outbox, url, token="" if args.temporary_receiver else None)
        delivery = Thread(target=send_pending, args=(sender, wake, done), daemon=True)
        delivery.start()

        def finish_delivery():
            done.set()
            wake.set()
            delivery.join(timeout=10)

        cleanup.callback(finish_delivery)
        cleanup.callback(drive.close)
        result = run_simulation(config, log, pack_factory=prepared_pack, live_drive=drive)
    pending = bool(outbox.pending(1))
    log(f"FINISHED status={result['status']} elapsed_s={result['duration_s']:g} pending={pending} "
        f"reason={result['stop_reason']}")
    return 0 if result["status"] == "completed" and not pending else 1


if __name__ == "__main__":
    raise SystemExit(main())
