"""The simulation session behind the SwingSim server.

* A runner thread steps the virtual Crazyflie, paced to the wall clock at the selected speed
  (it never tries to "catch up" more than 0.2 s: if the CPU cannot keep up, simulated time
  simply runs slower than requested and the telemetry says so).
* ``handle(command)`` validates and applies GCS commands (thread-safe: the simulator's lock puts
  every command between two 1 kHz ticks, as a radio packet would arrive).
* ``telemetry()`` builds the 50 Hz message (schema: docs/telemetry_schema.md), including every
  100 Hz log-block row produced since the previous message.
* Recording stores the session in the twin's flight format (twin_core.io_flight).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from twin_core.firmware.hl_commander import EBUSY
from twin_core.firmware.supervisor import STATE_NAMES
from twin_core.models.params import PayloadParams, load_config
from twin_core.sensors.log_schema import BLOCKS
from twin_core.sensors.models import NOISE_PRESETS
from twin_core.sim.crazyflie import CommandRejected, CrazyflieSim
from twin_core.sim.recorder import FlightRecorder
from twin_core.sim.simulator import LOG_PERIOD_MS, LOG_PHASE_MS, SimOptions

SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
SCHEMA = "swingsim.telemetry/1"
MAX_CATCH_UP_S = 0.2
TELEMETRY_HZ = 50


class CommandError(ValueError):
    pass


HISTORY_COLUMNS = ["t", "x", "y", "z", "sp_x", "sp_y", "sp_z", "theta_x_deg", "theta_y_deg",
                   "rpm1", "rpm2", "rpm3", "rpm4",
                   # M4: the live twin's estimate (null without one, or while it is inactive)
                   "twin_theta_x_deg", "twin_theta_y_deg", "twin_sigma_x_deg", "twin_sigma_y_deg"]
N_TWIN_HISTORY = 4


class History:
    """The last 30 s of chart data at 25 Hz of simulated time, sent to a client when it connects
    (so a new or reconnected ground station shows recent history at once)."""

    def __init__(self, sim, seconds: float = 30.0, every_ms: int = 40):
        self.rows: deque = deque(maxlen=int(seconds * 1000 / every_ms))
        self.every = every_ms
        self.twin = None  # callable -> the live twin's 4 history values (set by swingsim.live)
        sim.listeners.append(self)

    def __call__(self, sim):
        if sim.tick % self.every:
            return
        sp = sim.out.setpoint if sim.out is not None else None
        spp = sp.position if sp is not None and sp.mode.z != 0 else (None, None, None)
        th = [math.degrees(a) for a in sim.dyn.swing(sim.x)]             if sim.config.payload and sim.dyn.mode == "taut" else [None] * 2  # slack: undefined
        x = sim.x
        tw = self.twin() if self.twin is not None else [None] * N_TWIN_HISTORY
        self.rows.append([_r(sim.t, 3), _r(x[0]), _r(x[1]), _r(x[2]), *(_r(v) if v is not None
                          else None for v in spp), *(_r(v, 3) if v is not None else None
                                                      for v in th), *sim.rpms, *tw])

    def clear(self):
        self.rows.clear()


class LogTap:
    """Collects the 100 Hz log-block rows (same blocks, phases and values as the recorder) so
    each telemetry message can carry every row produced since the previous one."""

    def __init__(self, sim):
        self._vars = {b: [v.name for v in BLOCKS[b]] for b in BLOCKS}
        self.rows = {b: [] for b in BLOCKS}
        self.latest = {b: None for b in BLOCKS}
        self.sinks = []  # f(sim, block, row) called with each row as it is produced (live twin)
        self.attach(sim)

    def attach(self, sim):
        sim.listeners.append(self)

    def __call__(self, sim):
        phase = sim.tick % LOG_PERIOD_MS
        for b, ph in LOG_PHASE_MS.items():
            if phase == ph:
                row = [sim.tick] + [sim.log_value(n) for n in self._vars[b]]
                self.rows[b].append(row)
                self.latest[b] = row
                for sink in self.sinks:
                    sink(sim, b, row)

    def drain(self) -> dict:
        out, self.rows = self.rows, {b: [] for b in BLOCKS}
        return out


def _r(v, nd=5):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)


def _v(seq, nd=5):
    return [_r(v, nd) for v in seq]


class SimSession:
    def __init__(self, config_path: str | Path, data_dir: str | Path, speed: float = 1.0,
                 noise: str = "none", volume=(4.0, 4.0, 2.5)):
        self.config_path = Path(config_path)
        self.data_dir = Path(data_dir)
        self.noise_preset = noise
        self.volume = tuple(float(v) for v in volume)  # x, y extent (centred) and height, m
        self.speed = float(speed)
        self.paused = False
        self.notices: deque = deque(maxlen=50)  # events for the clients (firmware rejections...)
        self.recorder: FlightRecorder | None = None
        self.recording_path: Path | None = None
        self.last_flight: Path | None = None
        self.realtime_factor = 0.0
        self.lagging = False
        self._stop = threading.Event()
        self._reanchor = False
        self._thread: threading.Thread | None = None
        self._rt_window = deque(maxlen=50)
        self.sim = CrazyflieSim(load_config(self.config_path),
                                SimOptions(noise=NOISE_PRESETS[noise]))
        self.tap = LogTap(self.sim)
        self.history = History(self.sim)
        self.extra = {}  # hooks for part C (identification state) to add to the telemetry
        self.services = []  # objects with start()/stop()/on_reset() run with the session (live twin)
        self.save_hooks = []  # f(flight_dir, recorder) after a recording is saved
        # telemetry output, set by the server: publish(text) and has_clients() -> bool
        self.publish = None
        self.has_clients = lambda: False
        self.telemetry_sent = 0

    # ================================================================== runner thread
    def start(self) -> None:
        for svc in self.services:
            svc.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="swingsim-runner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        for svc in self.services:
            svc.stop()

    def _publish_telemetry(self) -> None:
        """Build and hand over one telemetry message (runs in the runner thread, between ticks:
        its sleep is high-resolution, unlike the asyncio timer on Windows, ~15.6 ms)."""
        if self.publish is None:
            return
        if not self.has_clients():
            self.tap.drain()  # nobody listening: do not accumulate rows
            return
        self.publish(json.dumps(self.telemetry(), separators=(",", ":")))
        self.telemetry_sent += 1

    def _run(self) -> None:
        sim = self.sim
        wall0, sim0, speed0 = time.perf_counter(), sim.t, self.speed
        last_wall, last_sim = wall0, sim.t
        period = 1.0 / TELEMETRY_HZ
        next_tel = wall0
        while not self._stop.is_set():
            now = time.perf_counter()
            if now >= next_tel:
                self._publish_telemetry()
                next_tel = next_tel + period if next_tel + period > now else now + period
            if self.paused or self.speed != speed0 or self._reanchor:
                speed0, self._reanchor = self.speed, False
                wall0, sim0 = now, sim.t  # re-anchor the pacing
                if self.paused:
                    self.realtime_factor = 0.0
                    time.sleep(0.002)
                    continue
            target = sim0 + (now - wall0) * self.speed
            behind = target - sim.t
            if behind > MAX_CATCH_UP_S * max(self.speed, 1.0):
                self.lagging = True  # the CPU cannot keep up: let simulated time slip
                wall0, sim0 = now, sim.t
                behind = 0.0
            n = int(behind / sim.dt)
            if n <= 0:
                time.sleep(0.001)
            else:
                done = 0
                while done < n and not self._stop.is_set() and not self._reanchor:
                    k = min(10, n - done)
                    sim.step(k)
                    done += k
                    if time.perf_counter() >= next_tel:
                        break  # keep the 50 Hz telemetry on time; pacing resumes next loop
            if now - last_wall >= 0.1:
                self._rt_window.append((now - last_wall, sim.t - last_sim))
                w = sum(a for a, _ in self._rt_window)
                s = sum(b for _, b in self._rt_window)
                self.realtime_factor = s / w if w > 0 else 0.0
                if self.realtime_factor > 0.95 * self.speed:
                    self.lagging = False
                last_wall, last_sim = now, sim.t

    # ================================================================== commands
    # commands that reach the virtual Crazyflie; their entries in the command log (and so in a
    # recorded flight's meta.json) are tagged with who sent them
    SIM_COMMANDS = frozenset({"arm", "disarm", "takeoff", "go_to", "hold", "land", "stop",
                              "emergency_stop", "crash_recovery", "set_payload", "set_noise",
                              "set_param"})
    SOURCES = ("user", "autopilot", "twin")

    def handle(self, msg: dict, source: str = "user", note: dict | None = None,
               logged: list | None = None) -> dict:
        """Apply one GCS command; returns the result (raises CommandError when refused).

        ``source``: ``user`` (the ground station), ``autopilot`` (a scripted mission such as the
        calibration hover) or ``twin`` (the live twin's swing guard). The command-log entries a
        command creates get ``source`` (and ``note``, the twin's reason) under the simulator lock,
        so commands from other threads are never mislabelled; they are appended to ``logged``."""
        cmd = msg.get("cmd")
        fn = getattr(self, f"cmd_{cmd}", None) if isinstance(cmd, str) else None
        if fn is None:
            raise CommandError(f"unknown command {cmd!r}")
        if source not in self.SOURCES:
            raise CommandError(f"source must be one of {self.SOURCES}")
        if cmd not in self.SIM_COMMANDS:
            return fn(msg) or {}
        with self.sim.lock:
            log = self.sim.command_log
            n0 = len(log)
            try:
                return fn(msg) or {}
            finally:
                for entry in log[n0:]:
                    entry["source"] = source
                    if note is not None:
                        entry["twin"] = note
                    if logged is not None:
                        logged.append(entry)

    @staticmethod
    def _num(msg, key, default=None, lo=-math.inf, hi=math.inf):
        v = msg.get(key, default)
        if v is None:
            raise CommandError(f"'{key}' is required")
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise CommandError(f"'{key}' must be a number") from None
        if not math.isfinite(v) or not lo <= v <= hi:
            raise CommandError(f"'{key}' = {v} is outside [{lo}, {hi}]")
        return v

    def _fw(self, code: int, what: str) -> dict:
        if code == 0:
            return {"code": 0}
        why = {EBUSY: "EBUSY: the supervisor blocks the commander (arm first, or the drone is "
                      "locked/crashed)",
               1: "the planner refused it (takeoff only from idle; land not while landing)"}
        text = f"{what} rejected by the firmware ({why.get(code, f'code {code}')})"
        self.notices.append({"t": self.sim.t, "level": "warning", "text": text})
        raise CommandError(text)

    def _inside(self, x, y, z):
        ax, ay, h = self.volume
        if abs(x) > ax / 2 or abs(y) > ay / 2 or not 0.05 <= z <= h:
            raise CommandError(f"target ({x:.2f}, {y:.2f}, {z:.2f}) m is outside the flight "
                               f"volume ±{ax / 2:g} × ±{ay / 2:g} × [0.05, {h:g}] m")

    def cmd_arm(self, msg):
        if not self.sim.arm(True):
            raise CommandError("arming refused: the supervisor accepts arming only in "
                               "'pre-flight checks passed' (disarmed, level, not locked)")

    def cmd_disarm(self, msg):
        self.sim.arm(False)

    def cmd_takeoff(self, msg):
        h = self._num(msg, "height", 1.0, 0.1, self.volume[2])
        T = self._num(msg, "duration", 2.5, 0.5, 30.0)
        return self._fw(self.sim.takeoff(h, T, None if msg.get("keep_yaw", True) else 0.0),
                        "take-off")

    def cmd_go_to(self, msg):
        x = self._num(msg, "x")
        y = self._num(msg, "y")
        z = self._num(msg, "z")
        yaw = math.radians(self._num(msg, "yaw_deg", 0.0, -360.0, 360.0))
        T = self._num(msg, "duration", 2.0, 0.2, 30.0)
        if not msg.get("relative", False):
            self._inside(x, y, z)
        return self._fw(self.sim.go_to(x, y, z, yaw, T, bool(msg.get("relative", False)),
                                       bool(msg.get("linear", False))), "go_to")

    def cmd_hold(self, msg):
        return self._fw(self.sim.hold(self._num(msg, "duration", 1.0, 0.2, 10.0)), "hold")

    def cmd_land(self, msg):
        """HL land. Default duration 4 s per metre (>= 3 s): the PID lags the land plan, and the
        firmware cuts the motors when the plan ends; with the bead, a 2.5 s landing from 1 m leaves
        the drone ~9 cm up at the cut, and that drop can trip the tumble detector (CRASHED).
        At 4 s/m the drop is ~1 cm (see WORKLOG Step 5B)."""
        z = float(self.sim.state.position[2])
        T = self._num(msg, "duration", max(3.0, 4.0 * z), 0.5, 30.0)
        return self._fw(self.sim.land(self._num(msg, "height", 0.0, 0.0, 2.0), T, None), "land")

    def cmd_stop(self, msg):
        """High-level-commander stop(): motors to idle thrust, the drone falls if airborne."""
        self.sim.stop()

    def cmd_emergency_stop(self, msg):
        self.sim.emergency_stop()
        self.notices.append({"t": self.sim.t, "level": "critical",
                             "text": "emergency stop: motors off, supervisor locked (reset = "
                                     "reboot)"})

    def cmd_crash_recovery(self, msg):
        if not self.sim.crash_recovery():
            raise CommandError("crash recovery refused (still tumbled)")

    def cmd_set_payload(self, msg):
        if msg.get("none"):
            payload = None
        else:
            cfg = load_config(self.config_path).payload
            mass = self._num(msg, "mass_g", 1e3 * cfg.mass, 1.0, 40.0) / 1e3
            length = self._num(msg, "length_m", cfg.cable_length, 0.05, 1.0)
            radius = self._num(msg, "radius_mm", 1e3 * cfg.radius, 1.0, 25.0) / 1e3
            payload = PayloadParams(mass=mass, cable_length=length,
                                    pivot_damping=cfg.pivot_damping,
                                    drag_coeff=cfg.drag_coeff * (radius / cfg.radius) ** 2,
                                    radius=radius)
        try:
            self.sim.set_payload(payload)
        except CommandRejected as e:
            raise CommandError(str(e)) from None
        return {"payload": None if payload is None else asdict(payload)}

    def cmd_set_noise(self, msg):
        preset = msg.get("preset")
        if preset not in NOISE_PRESETS:
            raise CommandError(f"noise preset must be one of {sorted(NOISE_PRESETS)}")
        self.noise_preset = preset
        self.sim.set_noise(NOISE_PRESETS[preset])

    def cmd_set_speed(self, msg):
        s = self._num(msg, "speed")
        if s not in SPEEDS:
            raise CommandError(f"speed must be one of {SPEEDS}")
        self.speed = s

    def cmd_pause(self, msg):
        self.paused = bool(msg.get("paused", not self.paused))
        return {"paused": self.paused}

    def cmd_set_param(self, msg):
        try:
            self.sim.set_param(str(msg.get("name")), msg.get("value"))
        except (KeyError, CommandRejected) as e:
            raise CommandError(str(e)) from None

    def cmd_reset(self, msg):
        """Reboot the virtual Crazyflie on the floor (keeps payload and noise settings)."""
        saved = self._finish_recording() if self.recorder is not None else None
        with self.sim.lock:
            self.sim.reset_on_ground()  # listeners (the log tap) stay attached
            self.tap.drain()
            self.tap.latest = {b: None for b in BLOCKS}
            self.history.clear()
            self._reanchor = True
            for svc in self.services:
                svc.on_reset()  # in order with the log rows: the Crazyflie clock restarts
        return {"saved": str(saved) if saved else None}

    def cmd_record_start(self, msg):
        if self.recorder is not None:
            raise CommandError("already recording")
        with self.sim.lock:
            self.recorder = FlightRecorder(self.sim, name=str(msg.get("name", "swingsim")))
        self.recording_path = self.data_dir / time.strftime("session_%Y%m%d_%H%M%S")
        return {"path": str(self.recording_path)}

    def cmd_record_stop(self, msg):
        if self.recorder is None:
            raise CommandError("not recording")
        return {"path": str(self._finish_recording())}

    def _finish_recording(self) -> Path:
        rec, path = self.recorder, self.recording_path
        with self.sim.lock:
            rec.stop()
        self.recorder = None
        windows = self.extra.get("windows_for")(rec) if "windows_for" in self.extra else None
        out = rec.save(path, str(self.config_path), windows)
        for hook in self.save_hooks:
            try:
                hook(out, rec)
            except Exception as e:  # an extra output must never lose the flight itself
                self.notices.append({"t": self.sim.t, "level": "warning",
                                     "text": f"flight saved, but {getattr(hook, '__name__', 'a hook')}"
                                             f" failed: {e}"})
        self.last_flight = out
        self.notices.append({"t": self.sim.t, "level": "info", "text": f"flight saved: {out}"})
        return out

    # ================================================================== telemetry
    def hello(self) -> dict:
        """Static description for the client (geometry, limits, options)."""
        cfg = self.sim.config
        veh = cfg.vehicle
        ax, ay, h = self.volume
        anchors = [[sx * ax / 2, sy * ay / 2, z] for z in (0.0, h) for sx in (-1, 1)
                   for sy in (-1, 1)]
        return {
            "type": "hello", "schema": SCHEMA,
            "drone": {"name": "Crazyflie 2.1 Brushless (simulated)",
                      "rotors_xy": [list(p) for p in veh.layout.positions],
                      "yaw_sign": list(veh.layout.yaw_sign),
                      "prop_radius": 0.0275, "guard_radius": 0.034,
                      "leg_height": cfg.ground.leg_height,
                      "attach_offset": list(veh.attach_offset), "mass": veh.mass},
            "volume": {"x": ax, "y": ay, "z": h, "anchors": anchors},
            "noise_presets": sorted(NOISE_PRESETS), "speeds": list(SPEEDS),
            "config_file": str(self.config_path), "data_dir": str(self.data_dir),
            "history": {"columns": HISTORY_COLUMNS, "rows": self._history_rows()},
        }

    def _history_rows(self) -> list:
        with self.sim.lock:
            return list(self.history.rows)

    def telemetry(self) -> dict:
        sim = self.sim
        with sim.lock:
            x = sim.x
            st = sim.state
            out = sim.out
            sup = sim.stab.supervisor
            pay = sim.config.payload
            sp = out.setpoint if out is not None else None
            null_sp = sp is None or sp.mode.z == 0
            msg = {
                "type": "telemetry", "schema": SCHEMA, "t": _r(sim.t, 3), "tick": sim.tick,
                "sim": {"speed": self.speed, "paused": self.paused,
                        "realtime_factor": _r(self.realtime_factor, 3),
                        "lagging": self.lagging, "noise": self.noise_preset},
                "phase": sim.phase(),
                "supervisor": {"state": int(sup.state), "name": STATE_NAMES[sup.state],
                               "armed": sup.is_armed(), "can_fly": sup.can_fly(),
                               "is_flying": sup.is_flying_flag, "locked": sup.is_locked(),
                               "crashed": sup.is_crashed, "tumbled": sup.is_tumbled,
                               "info": int(sup.info_bitfield)},
                "planner": {"state": int(sim.planner_state), "name": sim.planner_state.name,
                            "finished": sim.stab.hl.is_trajectory_finished(sim.t)},
                "state": {"pos": _v(x[0:3]), "vel": _v(x[3:6]), "quat": _v(x[6:10], 6),
                          "omega_dps": _v([math.degrees(w) for w in x[10:13]], 3)},
                "estimate": {"pos": _v(st.position), "vel": _v(st.velocity),
                             "rpy_deg": _v([st.roll_deg, st.pitch_deg, st.yaw_deg], 3)},
                "setpoint": {"active": not null_sp,
                             "pos": _v(sp.position) if not null_sp else None,
                             "vel": _v(sp.velocity) if not null_sp else None,
                             "yaw_deg": _r(sp.yaw_deg, 3) if not null_sp else None},
                "motors": {"rpm": list(sim.rpms), "ratio": list(sim.stab.motor_ratios),
                           "dshot": list(out.dshot) if out else [0, 0, 0, 0],
                           "thrust_n": _v(sim.aux.rotor_thrust),
                           "running": bool(out.motors_running) if out else False},
                "battery": {"vbat": _r(sim.vbat, 3)},
                "contact": {"leg_normal_n": _r(sim.aux.leg_normal, 4),
                            "on_ground": sim.aux.leg_normal > 0.0,
                            "payload_editable": sim.on_ground_and_disarmed()},
                "swing": self._swing(sim, pay),
                "logs": {b: dict(zip(["t_cf_ms"] + self.tap._vars[b], row))
                         if row is not None else None for b, row in self.tap.latest.items()},
                "log_rows": self.tap.drain(),
                "recording": {"active": self.recorder is not None,
                              "path": str(self.recording_path) if self.recorder else None,
                              "last": str(self.last_flight) if self.last_flight else None},
                "notices": self._take_notices(),
            }
        for key, fn in self.extra.items():
            if key.startswith("telemetry_"):
                msg[key[len("telemetry_"):]] = fn()
        return msg

    def _take_notices(self) -> list:
        """Pop the pending notices one by one (deque.popleft is atomic): a notice appended by
        another thread (the live twin's guard) is never lost between a copy and a clear."""
        out = []
        while True:
            try:
                out.append(self.notices.popleft())
            except IndexError:
                return out

    @staticmethod
    def _swing(sim, pay) -> dict:
        if pay is None:
            return {"present": False}
        th = sim.dyn.swing(sim.x)
        pp = sim.dyn.payload_position(sim.x)
        taut = sim.dyn.mode == "taut"
        return {"present": True, "taut": taut,
                # a swing angle exists only while the string is taut (not for a bead on the floor)
                "theta_deg": _v([math.degrees(th[0]), math.degrees(th[1])], 3) if taut
                else [None, None],
                "tension_n": _r(sim.aux.tension, 4), "payload_pos": _v(pp),
                "bead_on_floor": sim.aux.bead_normal > 0.0, "mass_kg": pay.mass,
                "length_m": pay.cable_length, "radius_m": pay.radius}
