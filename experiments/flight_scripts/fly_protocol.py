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


def protocol_for(name: str, height: float, hover_s: float, nudge_m: float = NUDGE_M,
                 nudge_s: float = NUDGE_S) -> FlightProtocol:
    if name == "calibration":
        return calibration_protocol(height)
    if name == "identify":
        return nudge_protocol(nudge_m, nudge_s, height)
    if name == "hover":
        return FlightProtocol("hover_noise", [0.0, 0.0, height],
                              [HoldFor(SETTLE_AFTER_LOAD_CHANGE_S, "settle"),
                               HoldFor(hover_s, "hover")])
    raise ValueError(f"unknown protocol {name!r}")


def sim_link(uri: str, protocol: str, payload: str = "auto", noise: str = "assumed_inflight",
             seed: int = 0, realtime: bool = False, vehicle: str = "config",
             wake_q: float = 0.0):
    """A sim:// link with a chosen hidden payload and sensor noise. ``vehicle="c1"`` flies the
    measured lab drone (42 g, thrust scale; ``twin_core.lab``) instead of the configuration file,
    and ``wake_q`` adds the rotor-wake forcing of the bead (both for lab rehearsals).

    Returns (SyncCrazyflie, LogConfig, sleep, recorder of the hidden truth, the simulation's meta
    entries in the virtual laboratory's layout: config_file, vehicle, payload, options)."""
    from dataclasses import asdict

    from twin_core.models.params import load_config
    from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE, SensorNoise
    from twin_core.sim.cflib_facade import LogConfig, SimCrazyflie, SyncCrazyflie
    from twin_core.sim.crazyflie import CrazyflieSim
    from twin_core.sim.recorder import FlightRecorder
    from twin_core.sim.simulator import SimOptions

    if vehicle == "c1":
        from twin_core.lab import c1_config
        cfg = c1_config()
    elif vehicle == "config":
        cfg = load_config(CONFIG)
    else:
        raise ValueError(f"unknown simulated vehicle {vehicle!r} (config or c1)")
    if payload == "auto":
        payload = "config" if protocol == "identify" else "none"
    if payload == "none":
        cfg = cfg.with_payload(None)
    elif payload != "config":
        mass_g, length_m = (float(v) for v in payload.split(","))
        cfg = cfg.with_payload(replace(cfg.payload, mass=1e-3 * mass_g, cable_length=length_m))
    from twin_core.sensors.models import NOISE_PRESETS
    noise_model = {"assumed_inflight": ASSUMED_INFLIGHT_NOISE, "none": SensorNoise(),
                   "measured_c1": NOISE_PRESETS["measured_c1"]}[noise]
    options = SimOptions(noise=noise_model, seed=seed,
                         payload_turbulence_q=wake_q if cfg.payload is not None else 0.0)
    sim = CrazyflieSim(cfg, options)
    rec = FlightRecorder(sim, blocks=(), truth=True)
    scf = SyncCrazyflie(uri, cf=SimCrazyflie(sim=sim, realtime=realtime))
    meta = {"config_file": str(CONFIG), "sim_vehicle": vehicle, "vehicle": asdict(cfg.vehicle),
            "payload": asdict(cfg.payload) if cfg.payload else None,
            "options": {**asdict(options), "noise_preset": noise}}
    return scf, LogConfig, scf.cf.sleep, rec, meta


# Older firmware logs the rotor speeds as rpm.m1..m4 (same type and unit) instead of motor.m1_rpm..
RPM_ALIASES = {f"motor.m{i}_rpm": f"rpm.m{i}" for i in range(1, 5)}


def resolve_log_name(cf, var: str) -> str:
    """The name to log ``var`` under on this drone: ``var`` itself, or its alias when the drone's
    log table of contents has only the alias. The simulator's facade always has ``var``."""
    toc = getattr(getattr(cf, "log", None), "toc", None)
    find = getattr(toc, "get_element_by_complete_name", None)
    if find is None or var not in RPM_ALIASES:
        return var
    try:
        if find(var) is None and find(RPM_ALIASES[var]) is not None:
            return RPM_ALIASES[var]
    except Exception:
        pass
    return var


def start_logging(cf, LogConfig, book: Logbook) -> list:
    """The four log blocks at 100 Hz into ``book``; returns the started log configs. Variables are
    stored under the twin's names even when the firmware logs them under an alias."""
    configs = []
    for name, variables in BLOCKS.items():
        lc = LogConfig(name=name, period_in_ms=10)
        for var, ctype in variables:
            logged = resolve_log_name(cf, var)
            if logged != var:
                book.alias[var] = logged
            lc.add_variable(logged, ctype)
        cf.log.add_config(lc)
        lc.data_received_cb.add_callback(book.callback(name))
        lc.start()
        configs.append(lc)
    if book.alias:  # documented with the flight (commands.json)
        book.command("log_alias", aliases=dict(book.alias))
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


def start_position(book: Logbook, n: int = 50) -> tuple[float, float]:
    """Mean x, y of the last ``n`` logged position estimates (the take-off spot)."""
    names = [v for v, _ in BLOCKS["kin"]]
    rows = book.rows["kin"][-n:]
    if not rows:
        raise RuntimeError("no position estimate received before take-off: check the Loco system")
    ix, iy = 1 + names.index("stateEstimate.x"), 1 + names.index("stateEstimate.y")
    return (float(sum(r[ix] for r in rows) / len(rows)), float(sum(r[iy] for r in rows) / len(rows)))


def scf_is_sim(cf) -> bool:
    """True for the simulator's cflib facade (its take-off spot is the floor by construction)."""
    return type(cf).__module__.startswith("twin_core.sim")


class SafetyStop(Exception):
    """The position estimate jumped or left the safe zone: the motors were cut."""


class PreflightRefused(Exception):
    """The drone is not ready to fly (locked, crashed, tumbled or not armed): nothing was flown."""


SUP_BITS = {1: "armed", 5: "tumbled", 6: "locked", 7: "crashed"}


def supervisor_state(cf) -> set[str]:
    """Names of the relevant supervisor bits that are set (empty set if unreadable)."""
    try:
        bits = int(cf.supervisor.read_bitfield())
    except Exception:  # noqa: BLE001
        return set()
    return {name for b, name in SUP_BITS.items() if (bits >> b) & 1}


def check_supervisor(cf, book: Logbook, need_armed: bool) -> None:
    st = supervisor_state(cf)
    book.command("supervisor_check", state=sorted(st), need_armed=need_armed)
    bad = st & {"locked", "crashed", "tumbled"}
    if bad:
        raise PreflightRefused(f"the drone reports {', '.join(sorted(bad))}: restart it "
                               "(power off/on) on the take-off spot, nose to +x, then fly again")
    if need_armed and "armed" not in st:
        raise PreflightRefused("the drone did not arm (supervisor refused): restart it and check "
                               "that it stands level and still")


SAFE_XY_M = 1.2        # largest horizontal distance from the take-off spot
SAFE_ABOVE_M = 0.8     # largest height above the commanded height
JUMP_M = 0.25          # largest change of the estimate between two 10 ms samples
TILT_LAND_DEG = 18.0   # tilt that triggers a controlled landing (normal flight today: < ~6 deg;
                       # the unstable 42 cm swing of 2026-11-30 passed 18 deg ~2 s before the
                       # position glitch that cut the motors)


class TiltLand(KeyboardInterrupt):
    """The drone tilted beyond TILT_LAND_DEG: land now, under control (handled like Ctrl-C)."""


def latest_tilt_deg(book: Logbook) -> float | None:
    """Tilt of the thrust axis from the vertical (deg) in the newest attitude row."""
    import math
    rows = book.rows.get("att") or []
    if not rows:
        return None
    _, qx, qy, qz, qw = rows[-1][:5]
    tz = 1.0 - 2.0 * (qx * qx + qy * qy)
    return math.degrees(math.acos(max(-1.0, min(1.0, tz))))


def _kin_xyz(book: Logbook, n: int):
    names = [v for v, _ in BLOCKS["kin"]]
    ix, iy, iz = (1 + names.index(f"stateEstimate.{a}") for a in "xyz")
    return [(r[ix], r[iy], r[iz]) for r in book.rows["kin"][-n:]]


def reset_estimator_and_wait(cf, book: Logbook, sleep, timeout_s: float = 15.0,
                             still_m: float = 0.06, reset: bool = False) -> bool:
    """Wait until the on-board position estimate is steady (standard deviation of the last second
    below ``still_m`` on every axis) and plausible. With ``reset`` the estimator is restarted first;
    by default it is not (cfclient does not either, and on the lab drones a restart right before
    take-off could leave the estimate diverging). Returns False on the simulator, which has no
    estimator; raises if the estimate never settles or is implausible."""
    if scf_is_sim(cf):
        return False
    if reset:
        cf.param.set_value("kalman.resetEstimation", "1")
        sleep(0.1)
        cf.param.set_value("kalman.resetEstimation", "0")
    waited = 0.0
    while waited < timeout_s:
        sleep(0.5)
        waited += 0.5
        pts = _kin_xyz(book, 100)
        if waited >= 2.0 and len(pts) >= 100:
            sd = []
            for k in range(3):
                vals = [p[k] for p in pts]
                m = sum(vals) / len(vals)
                sd.append((sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5)
            if max(sd) < still_m:
                check_plausible(pts)
                return True
    raise RuntimeError("the position estimate did not settle after the reset: do not fly "
                       "(check the anchors with lab_checks.py)")


def check_plausible(pts, box_xy: float = 3.5, z_range=(-0.8, 2.6)) -> None:
    """Refuse an estimate that cannot be right: outside the anchor box, an absurd height, or x and y
    frozen at exactly zero (no positioning updates at all: Loco deck or anchors not working)."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    if all(v == 0.0 for v in xs) and all(v == 0.0 for v in ys):
        raise RuntimeError("x and y are frozen at exactly 0: the drone receives no positioning "
                           "updates (restart it; check the Loco deck and the anchors). Do not fly.")
    if max(abs(v) for v in xs + ys) > box_xy or not (z_range[0] <= sum(zs) / len(zs) <= z_range[1]):
        raise RuntimeError(f"implausible position estimate (x {xs[-1]:.2f}, y {ys[-1]:.2f}, "
                           f"z {zs[-1]:.2f} m): outside the flight volume. Do not fly.")


def _stop_panel_process(title, land, emergency, closed, status_q) -> None:
    """The stop window, in its own process (Tk must own its thread and interpreter)."""
    import queue
    import tkinter as tk
    root = tk.Tk()
    root.title(title)
    root.attributes("-topmost", True)
    root.geometry("420x300+40+40")
    lbl = tk.Label(root, text="connecting ...", font=("Segoe UI", 12))
    lbl.pack(pady=8)
    tk.Button(root, text="LAND", font=("Segoe UI", 18, "bold"), bg="#f0c419", height=2,
              command=land.set).pack(fill="x", padx=12, pady=6)
    tk.Button(root, text="EMERGENCY STOP\n(Space)", font=("Segoe UI", 18, "bold"), fg="white",
              bg="#c0392b", height=3, command=emergency.set).pack(fill="x", padx=12, pady=6)
    root.bind("<space>", lambda e: emergency.set())

    def tick():
        try:
            while True:
                lbl.config(text=status_q.get_nowait())
        except queue.Empty:
            pass
        if closed.is_set():
            root.destroy()
            return
        root.after(100, tick)

    root.protocol("WM_DELETE_WINDOW", land.set)  # closing the window = land
    tick()
    root.mainloop()


class StopPanel:
    """A small window with LAND and EMERGENCY STOP buttons (Space = emergency stop) for the
    operator during a real flight. The buttons only set flags; the flight loop acts on them."""

    def __init__(self, title: str = "SwingTwin flight"):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.land, self.emergency, self.closed = ctx.Event(), ctx.Event(), ctx.Event()
        self._q = ctx.Queue()
        self._proc = ctx.Process(target=_stop_panel_process, daemon=True,
                                 args=(title, self.land, self.emergency, self.closed, self._q))
        self._proc.start()

    def status(self, text: str) -> None:
        self._q.put(text)

    def close(self) -> None:
        self.closed.set()
        self._proc.join(timeout=3)
        if self._proc.is_alive():
            self._proc.terminate()


def make_guarded_sleep(cf, book: Logbook, sleep, xs: float, ys: float, z_cmd: float,
                       panel: "StopPanel | None" = None):
    """A sleep that watches the position estimate every 50 ms and cuts the motors (supervisor
    emergency stop) when it jumps or leaves the safe zone, or when the operator presses
    EMERGENCY STOP; LAND raises KeyboardInterrupt, which lands the drone like Ctrl-C.

    It also watches the attitude: a tilt above TILT_LAND_DEG on two checks in a row (a growing
    payload swing, as with the 42 cm string on 2026-11-30) raises ``TiltLand``, a
    KeyboardInterrupt, so the drone LANDS under control before the swing gets out of hand."""
    over = [0]

    def guarded(seconds: float) -> None:
        left = seconds
        while left > 1e-9:
            dt = min(0.05, left)
            sleep(dt)
            left -= dt
            tilt = latest_tilt_deg(book)
            over[0] = over[0] + 1 if tilt is not None and tilt > TILT_LAND_DEG else 0
            if over[0] >= 2:
                book.command("tilt_land", tilt_deg=round(tilt, 1), limit_deg=TILT_LAND_DEG)
                print(f"\n!!! TILT {tilt:.1f} deg > {TILT_LAND_DEG:g} deg: landing now.\n", flush=True)
                raise TiltLand
            if panel is not None and panel.emergency.is_set():
                cf.supervisor.send_emergency_stop()
                book.command("safety_stop", reason="operator: EMERGENCY STOP button")
                raise SafetyStop("operator pressed EMERGENCY STOP")
            if panel is not None and panel.land.is_set():
                panel.land.clear()
                book.command("operator_land")
                raise KeyboardInterrupt
            pts = _kin_xyz(book, 2)
            if len(pts) < 2:
                continue
            (x1, y1, z1), (x2, y2, z2) = pts
            jump = max(abs(x2 - x1), abs(y2 - y1), abs(z2 - z1))
            why = None
            if jump > JUMP_M:
                why = f"estimate jumped {jump:.2f} m in one sample"
            elif max(abs(x2 - xs), abs(y2 - ys)) > SAFE_XY_M:
                why = f"estimate {max(abs(x2 - xs), abs(y2 - ys)):.2f} m from the take-off spot"
            elif z2 > z_cmd + SAFE_ABOVE_M:
                why = f"estimate {z2:.2f} m high (target {z_cmd:.2f} m)"
            if why:
                cf.supervisor.send_emergency_stop()
                book.command("safety_stop", reason=why)
                raise SafetyStop(why)
    return guarded


def fly(scf, LogConfig, sleep, book: Logbook, protocol: FlightProtocol,
        settle_s: float = SETTLE_S, panel: "StopPanel | None" = None,
        reset_estimator: bool = False) -> float:
    """Fly the protocol; returns the Crazyflie time (s) at which the protocol started."""
    cf = scf.cf
    configs = start_logging(cf, LogConfig, book)
    hlc = cf.high_level_commander
    x0, y0, z0 = protocol.start
    t0_cf = float("nan")
    plain_sleep = sleep

    def raw_sleep(seconds: float) -> None:  # landing and clean-up: only EMERGENCY STOP interrupts
        left = seconds
        while left > 1e-9:
            dt = min(0.05, left)
            plain_sleep(dt)
            left -= dt
            if panel is not None and panel.emergency.is_set():
                cf.supervisor.send_emergency_stop()
                book.command("safety_stop", reason="operator: EMERGENCY STOP button (landing)")
                panel.emergency.clear()

    zs = 0.0           # height of the take-off spot (floor, desk ...): the landing height
    try:
        try:  # the drone flies with its own controller setting (as with cfclient); recorded
            book.command("controller", value=str(cf.param.get_value("stabilizer.controller")))
        except Exception:  # noqa: BLE001
            pass
        sleep(0.5)  # ~50 position estimates at 100 Hz before the take-off spot is taken
        if reset_estimator_and_wait(cf, book, sleep, reset=reset_estimator):
            book.command("estimate_checked", reset=reset_estimator)
        # Every move is relative to where the drone stands at take-off (the protocol is written
        # around (0, 0)): the drone never flies to the room's origin, wherever it starts.
        xs, ys = start_position(book)
        pts = _kin_xyz(book, 50)
        zs = max(0.0, sum(p[2] for p in pts) / len(pts)) if pts and not scf_is_sim(cf) else 0.0
        book.command("origin", x=xs, y=ys, z=zs)
        x0, y0 = x0 + xs, y0 + ys
        sleep = make_guarded_sleep(cf, book, sleep, xs, ys, z0, panel)
        if panel is not None:
            panel.status(f"FLYING to {z0:.2f} m from ({xs:.2f}, {ys:.2f})")
        check_supervisor(cf, book, need_armed=False)
        book.command("arm")
        cf.supervisor.send_arming_request(True)
        sleep(1.0)
        check_supervisor(cf, book, need_armed=True)
        book.command("takeoff", height=z0, duration_s=TAKEOFF_S)
        hlc.takeoff(z0, TAKEOFF_S)
        sleep(TAKEOFF_S)
        if (x0 - xs, y0 - ys) != (0.0, 0.0):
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
                gx, gy = c["x"] + xs, c["y"] + ys
                book.command("go_to", x=gx, y=gy, z=c["z"], yaw=c["yaw"],
                             duration_s=c["duration_s"], purpose=c["purpose"])
                hlc.go_to(gx, gy, c["z"], c["yaw"], c["duration_s"])
        sleep(protocol.duration - elapsed)
        T = land_duration(z0 - zs)
        book.command("land", height=zs, duration_s=T)
        hlc.land(zs, T)
        sleep(T + 1.0)
    except SafetyStop as e:  # motors already cut; keep the data
        print(f"\n!!! SAFETY STOP: {e}. Motors cut. The flight data are saved.\n", flush=True)
    except PreflightRefused as e:  # nothing was flown
        cf.supervisor.send_arming_request(False)
        print(f"\n!!! NOT FLOWN: {e}.\n", flush=True)
    except KeyboardInterrupt:
        T = land_duration(z0 - zs)
        book.command("land", height=zs, duration_s=T, reason="interrupted")
        hlc.land(zs, T)
        raw_sleep(T + 1.0)
    finally:
        book.command("stop")
        hlc.stop()
        raw_sleep(0.5)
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
    ap.add_argument("--video", default="", help="camera file name of this flight (stored with it)")
    ap.add_argument("--nudge-m", type=float, default=NUDGE_M, help="identify: nudge distance (m)")
    ap.add_argument("--nudge-s", type=float, default=NUDGE_S, help="identify: nudge duration (s)")
    ap.add_argument("--no-report", action="store_true", help="skip the summary figure and lab-log row")
    ap.add_argument("--reset-estimator", action="store_true",
                    help="restart the position estimator before take-off (off: fly on the running "
                         "estimate, as cfclient does)")
    g = ap.add_argument_group("real drone: what was weighed and measured (stored in meta.json)")
    g.add_argument("--scale-vehicle-g", type=float, default=None,
                   help="drone with battery, without payload")
    g.add_argument("--scale-payload-g", type=float, default=None, help="bead + string + hook")
    g.add_argument("--ruler-length-m", type=float, default=None,
                   help="string, attachment point to bead centre")
    s = ap.add_argument_group("simulator (sim:// only)")
    s.add_argument("--sim-payload", default="auto",
                   help="auto | none | config | MASS_G,LENGTH_M  (auto: the bead only for identify)")
    s.add_argument("--sim-noise", default="assumed_inflight",
                   choices=("assumed_inflight", "none", "measured_c1"))
    s.add_argument("--sim-vehicle", default="config", choices=("config", "c1"),
                   help="c1: the measured lab drone (42 g, thrust scale)")
    s.add_argument("--sim-wake", type=float, default=0.0,
                   help="rotor-wake forcing of the bead (payload_turbulence_q)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--realtime", action="store_true", help="pace to the wall clock")
    args = ap.parse_args(argv)

    static = args.protocol == "static"
    if not 0.05 <= args.nudge_m <= 0.6 or not 0.8 <= args.nudge_s <= 3.0:
        raise SystemExit("--nudge-m must be 0.05-0.6 m and --nudge-s 0.8-3.0 s (safety limits)")
    protocol = None if static else protocol_for(args.protocol, args.height, args.hover_s,
                                                args.nudge_m, args.nudge_s)
    if protocol is not None:
        protocol.validate()
    sim = args.uri.startswith("sim://")
    if args.out:
        out = Path(args.out)
    elif sim:
        out = REPO / "data" / "sim" / time.strftime(f"{args.protocol}_%Y%m%d_%H%M%S")
    else:  # one session folder per day; every flight in it, with the lab log next to them
        out = REPO / "data" / "raw" / time.strftime("session_%Y-%m-%d") / time.strftime(f"{args.protocol}_%H%M%S")
    rec = None
    meta = {"script": Path(__file__).name, "note": args.note, "video": args.video,
            "measured": {"vehicle_g": args.scale_vehicle_g, "payload_g": args.scale_payload_g,
                         "length_m": args.ruler_length_m}}
    if sim:
        scf, LogConfig, sleep, rec, sim_meta = sim_link(
            args.uri, args.protocol, args.sim_payload, args.sim_noise, args.seed, args.realtime,
            args.sim_vehicle, args.sim_wake)
        meta.update(sim_meta)
    else:
        scf, LogConfig, sleep = connect(args.uri)
    book = Logbook()
    meta["host_takeoff_local"] = time.strftime("%H:%M:%S")
    meta["host_takeoff_epoch_s"] = time.time()
    if not sim:  # for matching the camera video to the logs
        print(f"\n>>> START {args.protocol.upper()} at {meta['host_takeoff_local']} (laptop clock)"
              f"  -- camera rolling?  Ctrl-C lands the drone.\n", flush=True)
    with scf:
        if static:
            t0 = record_static(scf, LogConfig, sleep, book, args.hover_s)
        else:
            panel = None if sim else StopPanel(f"SwingTwin: {args.protocol}")
            try:
                t0 = fly(scf, LogConfig, sleep, book, protocol, args.settle_s, panel,
                         reset_estimator=args.reset_estimator)
            finally:
                if panel is not None:
                    panel.close()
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
    if not static and not args.no_report:
        try:  # the summary figure and the lab-log row; never lose a flight over a plot
            sys.path.insert(0, str(REPO / "experiments"))
            from flight_report import report
            r = report(path)
            print(f"summary figure: {r['figure']}\nlab log:        {r['log']}")
        except Exception as e:  # noqa: BLE001
            print(f"(flight saved; the summary report failed: {e})")
    return Path(path)


if __name__ == "__main__":
    main()
