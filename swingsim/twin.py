"""Part C: the twin inside SwingSim.

* **Calibration hover**: flies a no-payload hover with the same firmware commands a user would
  (arm, take off, hover, land), records it, finds the hover window and computes the thrust
  calibration (``identification.mass.calibrate_thrust``), stored in ``<data_dir>/calibration.json``.
  The bead is put back afterwards.
* **Identify last flight**: runs ``identify_flight`` on the last recorded session in a separate
  process (the maximum-likelihood fit would otherwise compete with the real-time simulation for
  the GIL). Windows come from ``identification.windows.detect_windows``.
* Every recorded session gets its detected windows stored in ``meta.json`` at save time.
* M4: the identification also returns the full parameter set of the swing filter
  (``live_params``); it is handed to the live twin (``swingsim.live``), which tracks the swing
  with it from the next flight on. Commands of the calibration hover are tagged
  ``source: "autopilot"``.
"""

from __future__ import annotations

import json
import threading
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from twin_core.identification.windows import NoHoverWindow, detect_windows

from .session import CommandError, SimSession

SCALE_STD_KG = 1e-5  # 0.01 g scale, as in identification.validation
CAL_HEIGHT = 1.0
CAL_HOVER_S = 18.0  # take-off overshoot (Step 5A finding) + 6 s settle + a >= 4 s window


def identify_job(flight_dir: str, config_path: str, calibration: dict) -> dict:
    """Runs in a worker process: identify one stored flight. Returns a JSON-able summary."""
    from twin_core.identification.mass import ThrustCalibration
    from twin_core.identification.pipeline import identify_flight
    from twin_core.io_flight import load_flight
    from twin_core.models.params import load_config

    logs, meta = load_flight(flight_dir)
    windows = meta.get("protocol", {}).get("windows") or {}
    if "mass" not in windows:
        windows = detect_windows(logs["kin"], meta.get("commands", [])).as_protocol_windows()
        meta.setdefault("protocol", {})["windows"] = windows
    fields = ThrustCalibration.__dataclass_fields__
    cal = ThrustCalibration(**{k: v for k, v in calibration.items() if k in fields})
    config = load_config(config_path)
    res = identify_flight(logs, meta, config, cal)
    s = res.summary()
    pay = meta.get("payload")
    return {"mass_g": s["payload_mass_g"], "mass_std_g": s["payload_mass_std_g"],
            "length_m": s["length_m"], "length_std_m": s["length_std_m"],
            "length_95_m": s["length_95_m"],
            "true_mass_g": 1e3 * pay["mass"] if pay else None,
            "true_length_m": pay["cable_length"] if pay else None,
            "windows": windows, "flight": flight_dir, "summary": s,
            "live_params": live_params_from(res, config, cal, flight_dir).to_dict()}


def live_params_from(res, config, calibration, flight: str | None = None):
    """The live filter's parameters from an ``IdentificationResult`` (same drag model as
    ``identify_flight``: body drag over the weighed vehicle mass)."""
    from twin_core.estimation import LiveParams

    m_q = calibration.vehicle_mass
    drag = {"x": config.vehicle.body_drag[0] / m_q, "y": config.vehicle.body_drag[1] / m_q}
    return LiveParams.from_swing_estimate(res.swing, drag, length_std=res.length_std_total,
                                          payload_mass_g=1e3 * res.mass.value, flight=flight)


class TwinHookup:
    def __init__(self, session: SimSession):
        self.s = session
        self.status = "no calibration yet: fly a calibration hover first"
        self.busy = False
        self.calibration: dict | None = None
        self.result: dict | None = None
        self._pool: ProcessPoolExecutor | None = None
        self._done = threading.Event()
        cal_file = self.s.data_dir / "calibration.json"
        if cal_file.exists():
            self.calibration = json.loads(cal_file.read_text(encoding="utf-8"))
            self.status = f"calibration loaded (kappa = {self.calibration['kappa']:.4f})"

    # ------------------------------------------------------------------ telemetry + save hook
    def telemetry(self) -> dict:
        return {"status": self.status, "busy": self.busy,
                "calibration": None if self.calibration is None else
                {"kappa": self.calibration["kappa"], "flight": self.calibration.get("flight")},
                "result": None if self.result is None else
                {k: self.result[k] for k in ("mass_g", "mass_std_g", "length_m", "length_std_m",
                                             "true_mass_g", "true_length_m")}}

    @staticmethod
    def windows_for(recorder) -> dict | None:
        try:
            return detect_windows(recorder.logs()["kin"], recorder.commands()).as_protocol_windows()
        except NoHoverWindow:
            return None

    # ------------------------------------------------------------------ simulated time
    def _wait(self, seconds: float, until=None) -> None:
        """Let simulated time pass: wait for the runner thread, or step the sim when no runner
        is running (tests and scripts)."""
        sim = self.s.sim
        target = sim.t + seconds
        runner = self.s._thread is not None and self.s._thread.is_alive()
        while sim.t < target:
            if until is not None and until():
                return
            if runner:
                time.sleep(0.01)
            else:
                sim.step(10)

    def _do(self, cmd: str, **args) -> dict:
        return self.s.handle({"cmd": cmd, **args}, source="autopilot")

    # ------------------------------------------------------------------ calibration hover
    def calibration_hover(self) -> None:
        if self.busy:
            raise CommandError("the twin is busy")
        sim = self.s.sim
        if not sim.on_ground_and_disarmed():
            raise CommandError("the calibration hover starts on the ground, disarmed")
        if self.s.recorder is not None:
            raise CommandError("stop the running recording first")
        self.busy = True
        self.status = "calibration hover: flying (no payload)"
        threading.Thread(target=self._calibration_flight, daemon=True).start()

    def _calibration_flight(self) -> None:
        from twin_core.identification.mass import calibrate_thrust
        from twin_core.io_flight import load_flight
        from twin_core.models.params import load_config

        sim = self.s.sim
        payload = sim.config.payload
        try:
            if payload is not None:
                self._do("set_payload", none=True)
            self._wait(0.3)
            self._do("record_start", name="calibration_hover")
            self._do("arm")
            self._wait(0.6)
            self._do("takeoff", height=CAL_HEIGHT, duration=2.5)
            self._wait(2.5 + CAL_HOVER_S)
            self._do("land")
            self._wait(30.0, until=lambda: not sim.stab.supervisor.is_armed())
            path = Path(self._do("record_stop")["path"])
            logs, meta = load_flight(path)
            win = meta["protocol"]["windows"].get("mass")
            if not win:
                raise NoHoverWindow("no steady hover found in the calibration flight")
            cfg = load_config(self.s.config_path)
            cal = calibrate_thrust(logs["mot"], tuple(win[0]), cfg.vehicle, cfg.vehicle.mass,
                                   SCALE_STD_KG)
            self.calibration = {**cal.to_dict(), "flight": str(path), "window": win[0]}
            (self.s.data_dir / "calibration.json").write_text(
                json.dumps(self.calibration, indent=2), encoding="utf-8")
            self.status = (f"calibrated: kappa = {cal.kappa:.4f} from a {win[0][1] - win[0][0]:.1f} s "
                           f"hover window")
        except Exception as e:  # report, never crash the server
            self.status = f"calibration failed: {e}"
            if self.s.recorder is not None:
                self.s.recorder.stop()
                self.s.recorder = None
        finally:
            try:
                self._wait(0.2)
                if payload is not None and sim.on_ground_and_disarmed():
                    self.s.handle({"cmd": "set_payload", "mass_g": payload.mass * 1e3,
                                   "length_m": payload.cable_length,
                                   "radius_mm": payload.radius * 1e3}, source="autopilot")
            finally:
                self.busy = False

    # ------------------------------------------------------------------ identification
    def identify(self, block: bool = False) -> dict | None:
        if self.busy:
            raise CommandError("the twin is busy")
        if self.calibration is None:
            raise CommandError("no thrust calibration: fly a calibration hover first")
        flight = self.s.last_flight
        if flight is None:
            raise CommandError("no recorded flight: record a payload flight first")
        meta = json.loads((Path(flight) / "meta.json").read_text(encoding="utf-8"))
        if not meta.get("payload"):
            raise CommandError("the last recorded flight carries no payload")
        self.busy = True
        self._done.clear()
        self.status = f"identifying {Path(flight).name} ..."
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=1)
        fut = self._pool.submit(identify_job, str(flight), str(self.s.config_path),
                                self.calibration)
        fut.add_done_callback(self._identified)  # runs in the executor's thread
        if block:
            self._done.wait()  # until the callback has stored the result and the JSON file
            return self.result
        return None

    def _identified(self, fut) -> None:
        try:
            self.result = fut.result()
            r = self.result
            self.status = (f"identified {Path(r['flight']).name}: m = {r['mass_g']:.2f} "
                           f"± {r['mass_std_g']:.2f} g, L = {r['length_m']:.4f} "
                           f"± {r['length_std_m']:.4f} m")
            out = Path(r["flight"]) / "identification.json"
            out.write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
            live = getattr(self.s, "live", None)
            if live is not None and r.get("live_params"):
                from twin_core.estimation import LiveParams

                live.set_params(LiveParams.from_dict(r["live_params"]))  # next flight on
        except Exception as e:
            self.result = None
            self.status = f"identification failed: {e}"
        finally:
            self.busy = False
            self._done.set()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


def attach(session: SimSession, live: bool = True) -> TwinHookup:
    """Add the twin commands and telemetry to a session (and the live twin, M4)."""
    if live and getattr(session, "live", None) is None:
        from .live import attach_live

        attach_live(session)
    twin = TwinHookup(session)
    session.twin = twin
    session.extra["telemetry_twin"] = twin.telemetry
    session.extra["windows_for"] = twin.windows_for
    session.cmd_calibration_hover = types.MethodType(
        lambda self, msg: twin.calibration_hover() or {"status": twin.status}, session)
    session.cmd_identify = types.MethodType(
        lambda self, msg: twin.identify() or {"status": twin.status}, session)
    return twin


__all__ = ["attach", "TwinHookup", "identify_job", "live_params_from"]
