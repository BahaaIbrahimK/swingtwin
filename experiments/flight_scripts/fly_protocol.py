"""Fly one of the twin's flight protocols on the simulator or on the real drone, and store the
flight so ``experiments/identify_flight.py`` can use it directly.

Protocols (``twin_core.protocol``; the same objects drive the virtual laboratory):
  calibration   hover WITHOUT payload: settle, then the mass window (thrust calibration, once per
                drone and battery; weigh the drone first)
  identify      WITH the payload: settle, mass window, nudge 0.25 m in 1.2 s, 6 s free swing, nudge
                back, 6 s free swing (payload mass, string length and damping)
  hover         settle 6 s, then hover for --hover-s seconds (in-flight IMU noise, rotor jitter,
                the ambient swing)
  static        no flight: log for --hover-s seconds with the drone still on the floor and the
                motors off (position/velocity-estimate noise, battery reading, IMU at rest);
                experiments/lab_noise_analysis.py turns static + hover into the noise model

Sequence: arm, take off, wait --settle-s for the take-off to settle (15 s: the take-off
overshoot needs ~15 s, Sec. 5 of the report), run the protocol's commands at their times, then
land slowly (``land_duration``). ``protocol_t0_cf_s`` in meta.json maps the protocol's windows
onto the Crazyflie clock. Ctrl-C lands the drone.

Real drone: write what you weighed and measured into the flight (``--scale-*``, ``--ruler-*``);
they are the reference the identification is checked against. Simulator: ``--sim-payload`` sets
the hidden payload (``auto``: the config's bead for identify, none otherwise), and the hidden
truth is stored with the flight.

    .venv/Scripts/python experiments/flight_scripts/fly_protocol.py calibration --out data/sim/cal_x
    .venv/Scripts/python experiments/flight_scripts/fly_protocol.py identify --sim-payload 6.5,0.30
    .venv/Scripts/python experiments/flight_scripts/fly_protocol.py identify \
        --uri radio://0/80/2M/E7E7E7E7E7 --out data/raw/ident_001 \
        --scale-vehicle-g 46.8 --scale-payload-g 6.52 --ruler-length-m 0.300
    .venv/Scripts/python experiments/identify_flight.py --flight data/raw/ident_001 \
        --calibration data/raw/cal_001 --vehicle-mass 0.0468
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # fly_hover_goto_land (same folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # twin_core

from fly_hover_goto_land import BLOCKS, Logbook, connect, land_duration, save  # noqa: E402

from twin_core.protocol import (SETTLE_AFTER_LOAD_CHANGE_S, FlightProtocol,  # noqa: E402
                                HoldFor, calibration_protocol, nudge_protocol)

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
TAKEOFF_S = 2.5
SETTLE_S = 15.0
NUDGE_M, NUDGE_S = 0.25, 1.2


def protocol_for(name: str, height: float, hover_s: float) -> FlightProtocol:
    if name == "calibration":
        return calibration_protocol(height)
    if name == "identify":
        return nudge_protocol(NUDGE_M, NUDGE_S, height)
    if name == "hover":
        return FlightProtocol("hover_noise", [0.0, 0.0, height],
                              [HoldFor(SETTLE_AFTER_LOAD_CHANGE_S, "settle"),
                               HoldFor(hover_s, "hover")])
    raise ValueError(f"unknown protocol {name!r}")


def sim_link(uri: str, protocol: str, payload: str = "auto", noise: str = "assumed_inflight",
             seed: int = 0, realtime: bool = False):
    """A sim:// link with a chosen hidden payload and sensor noise.

    Returns (SyncCrazyflie, LogConfig, sleep, recorder of the hidden truth, the simulation's meta
    entries in the virtual laboratory's layout: config_file, vehicle, payload, options)."""
    from dataclasses import asdict

    from twin_core.models.params import load_config
    from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE, SensorNoise
    from twin_core.sim.cflib_facade import LogConfig, SimCrazyflie, SyncCrazyflie
    from twin_core.sim.crazyflie import CrazyflieSim
    from twin_core.sim.recorder import FlightRecorder
    from twin_core.sim.simulator import SimOptions

    cfg = load_config(CONFIG)
    if payload == "auto":
        payload = "config" if protocol == "identify" else "none"
    if payload == "none":
        cfg = cfg.with_payload(None)
    elif payload != "config":
        mass_g, length_m = (float(v) for v in payload.split(","))
        cfg = cfg.with_payload(replace(cfg.payload, mass=1e-3 * mass_g, cable_length=length_m))
    noise_model = {"assumed_inflight": ASSUMED_INFLIGHT_NOISE, "none": SensorNoise()}[noise]
    options = SimOptions(noise=noise_model, seed=seed)
    sim = CrazyflieSim(cfg, options)
    rec = FlightRecorder(sim, blocks=(), truth=True)
    scf = SyncCrazyflie(uri, cf=SimCrazyflie(sim=sim, realtime=realtime))
    meta = {"config_file": str(CONFIG), "vehicle": asdict(cfg.vehicle),
            "payload": asdict(cfg.payload) if cfg.payload else None,
            "options": {**asdict(options), "noise_preset": noise}}
    return scf, LogConfig, scf.cf.sleep, rec, meta


def start_logging(cf, LogConfig, book: Logbook) -> list:
    """The four log blocks at 100 Hz into ``book``; returns the started log configs."""
    configs = []
    for name, variables in BLOCKS.items():
        lc = LogConfig(name=name, period_in_ms=10)
        for var, ctype in variables:
            lc.add_variable(var, ctype)
        cf.log.add_config(lc)
        lc.data_received_cb.add_callback(book.callback(name))
        lc.start()
        configs.append(lc)
    return configs


def record_static(scf, LogConfig, sleep, book: Logbook, seconds: float,
                  startup_s: float = 1.0) -> float:
    """Log without arming (the drone sits still on the floor, motors off); returns the Crazyflie
    time (s) at which the static window starts."""
    configs = start_logging(scf.cf, LogConfig, book)
    try:
        sleep(startup_s)
        t0_cf = book.last_ts / 1000.0
        book.command("protocol_start", name="static")
        sleep(seconds)
    finally:
        for lc in configs:
            lc.stop()
    return t0_cf


def fly(scf, LogConfig, sleep, book: Logbook, protocol: FlightProtocol,
        settle_s: float = SETTLE_S) -> float:
    """Fly the protocol; returns the Crazyflie time (s) at which the protocol started."""
    cf = scf.cf
    configs = start_logging(cf, LogConfig, book)
    hlc = cf.high_level_commander
    x0, y0, z0 = protocol.start
    t0_cf = float("nan")
    try:
        cf.param.set_value("stabilizer.controller", 1)  # PID, the controller the twin replicates
        sleep(0.5)
        book.command("arm")
        cf.supervisor.send_arming_request(True)
        sleep(1.0)
        book.command("takeoff", height=z0, duration_s=TAKEOFF_S)
        hlc.takeoff(z0, TAKEOFF_S)
        sleep(TAKEOFF_S)
        if (x0, y0) != (0.0, 0.0):
            book.command("go_to", x=x0, y=y0, z=z0, yaw=0.0, duration_s=3.0)
            hlc.go_to(x0, y0, z0, 0.0, 3.0)
        sleep(settle_s)
        t0_cf = book.last_ts / 1000.0  # protocol time 0 on the Crazyflie clock
        book.command("protocol_start", name=protocol.name)
        elapsed = 0.0
        for c in protocol.cflib_commands():
            if c["t"] > elapsed:
                sleep(c["t"] - elapsed)
                elapsed = c["t"]
            if c["type"] == "go_to":
                book.command("go_to", x=c["x"], y=c["y"], z=c["z"], yaw=c["yaw"],
                             duration_s=c["duration_s"], purpose=c["purpose"])
                hlc.go_to(c["x"], c["y"], c["z"], c["yaw"], c["duration_s"])
        sleep(protocol.duration - elapsed)
        T = land_duration(z0)
        book.command("land", height=0.0, duration_s=T)
        hlc.land(0.0, T)
        sleep(T + 1.0)
    except KeyboardInterrupt:
        T = land_duration(z0)
        book.command("land", height=0.0, duration_s=T, reason="interrupted")
        hlc.land(0.0, T)
        sleep(T + 1.0)
    finally:
        book.command("stop")
        hlc.stop()
        sleep(0.5)
        for lc in configs:
            lc.stop()
    return t0_cf


def protocol_meta(protocol: FlightProtocol) -> dict:
    """The protocol as the identification reads it (as the virtual laboratory stores it)."""
    return {"name": protocol.name, "start": list(protocol.start),
            "commands": protocol.cflib_commands(),
            "windows": {p: protocol.windows(p)
                        for p in ("settle", "mass", "nudge", "free_swing", "hover")}}


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("protocol", choices=("calibration", "identify", "hover", "static"))
    ap.add_argument("--uri", default="sim://cf21bl")
    ap.add_argument("--out", default=None, help="flight folder (default data/sim|raw/<timestamp>)")
    ap.add_argument("--height", type=float, default=1.0)
    ap.add_argument("--settle-s", type=float, default=SETTLE_S, help="wait after take-off (s)")
    ap.add_argument("--hover-s", type=float, default=30.0,
                    help="length of the 'hover' protocol and of the 'static' recording (s)")
    ap.add_argument("--note", default="", help="free text stored in meta.json")
    g = ap.add_argument_group("real drone: what was weighed and measured (stored in meta.json)")
    g.add_argument("--scale-vehicle-g", type=float, default=None,
                   help="drone with battery, without payload")
    g.add_argument("--scale-payload-g", type=float, default=None, help="bead + string + hook")
    g.add_argument("--ruler-length-m", type=float, default=None,
                   help="string, attachment point to bead centre")
    s = ap.add_argument_group("simulator (sim:// only)")
    s.add_argument("--sim-payload", default="auto",
                   help="auto | none | config | MASS_G,LENGTH_M  (auto: the bead only for identify)")
    s.add_argument("--sim-noise", default="assumed_inflight", choices=("assumed_inflight", "none"))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--realtime", action="store_true", help="pace to the wall clock")
    args = ap.parse_args(argv)

    static = args.protocol == "static"
    protocol = None if static else protocol_for(args.protocol, args.height, args.hover_s)
    if protocol is not None:
        protocol.validate()
    sim = args.uri.startswith("sim://")
    out = Path(args.out) if args.out else \
        REPO / "data" / ("sim" if sim else "raw") / time.strftime(f"{args.protocol}_%Y%m%d_%H%M%S")
    rec = None
    meta = {"script": Path(__file__).name, "note": args.note,
            "measured": {"vehicle_g": args.scale_vehicle_g, "payload_g": args.scale_payload_g,
                         "length_m": args.ruler_length_m}}
    if sim:
        scf, LogConfig, sleep, rec, sim_meta = sim_link(
            args.uri, args.protocol, args.sim_payload, args.sim_noise, args.seed, args.realtime)
        meta.update(sim_meta)
    else:
        scf, LogConfig, sleep = connect(args.uri)
    book = Logbook()
    with scf:
        if static:
            t0 = record_static(scf, LogConfig, sleep, book, args.hover_s)
        else:
            t0 = fly(scf, LogConfig, sleep, book, protocol, args.settle_s)
    truth = None
    if rec is not None:
        rec.stop()
        truth = rec.truth()
    meta.update({"protocol_t0_cf_s": t0,
                 "protocol": ({"name": "static", "start": None, "commands": [],
                               "windows": {"static": [[0.0, args.hover_s]]}} if static
                              else protocol_meta(protocol))})
    path = save(book, out, args.uri, meta, truth)
    n = {k: len(v) for k, v in book.rows.items()}
    print(f"flight stored in {path}  (protocol t0 = {t0:.3f} s on the Crazyflie clock; "
          f"samples per block: {n})")
    return Path(path)


if __name__ == "__main__":
    main()
