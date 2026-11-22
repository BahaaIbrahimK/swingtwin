"""M4 inside SwingSim: the live twin and its in-flight action (the swing guard).

* **Feed.** Every 100 Hz log row the simulated firmware produces (``LogTap``: the same rows the
  telemetry carries in ``log_rows``) is stamped with the host clock and queued. A worker thread
  (``swingsim-live-twin``) feeds the rows to ``twin_core.estimation.LiveSwingEstimator`` as they
  come, so the 1 kHz runner thread only pays for a queue put. The estimator reads log rows
  only, never the simulation truth.
* **Parameters.** The estimator uses the parameters of the last identification ("Identify last
  flight"), stored in ``<data_dir>/live_params.json`` so they survive a restart. Parameters
  identified while the drone flies are used from the next flight (the next activation).
* **Swing guard (the return arrow, twin -> asset).** While FLYING, if |theta_hat| + 2 sigma on
  either axis exceeds the limit (default 15 deg), the twin sends ``hold`` (HL go_to to the current
  position estimate, never ``stop``). It acts only on an estimate that has tracked for
  ``settle_s`` (the filter starts from one noisy sample), at most once per ``cooldown_s``
  (Crazyflie clock), and only on fresh estimates. Each action is a command with
  ``source: "twin"`` and the reason in the session's command log (so in ``meta.json`` of a
  recorded flight), plus a critical notice for the operator.
* **Telemetry** block ``twin_live`` (docs/telemetry_schema.md); **recording**: the estimates of a
  recorded flight are saved next to it as ``live_twin.parquet`` (+ ``live_twin.json``).
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import types
from collections import deque
from pathlib import Path

import numpy as np

from twin_core.estimation import LiveParams, LiveSwingEstimator
from twin_core.estimation.live_swing import BLOCKS_USED

from .session import CommandError, SimSession, _r

PARAMS_FILE = "live_params.json"
SNAPSHOT_PERIOD_S = 0.01  # the telemetry view is rebuilt at most at 100 Hz (telemetry: 50 Hz)
_RESET, _PARAMS, _ROWS = object(), object(), object()
FLUSH_ROWS = 6  # queue the rows at least every 6 (normally: at each imu row, see _on_row)


MOVE_TYPES = ("go_to", "hold")  # HL commands that move the drone toward a target over a duration
GUARD_ACTIONS = ("slow", "hold")


class SwingGuard:
    """When and how the twin intervenes in flight (the in-flight return arrow).

    It acts only while a move is in progress: in a plain hover the drone is already holding, so a
    hold cannot reduce the swing and only makes the hover point wander with the position noise.
    It never acts during take-off (lifting the bead off the floor always swings it) nor during
    landing, and it stays inactive while its limit is not above the ambient swing measured in
    steady hover (the guard would otherwise fire every cooldown and stop every move). Steady hover
    starts ``takeoff_settle_s`` after a take-off and ``move_settle_s`` after a move: the residual
    swing of a move is not ambient (it decays to the hover level within ~2 s, 6 seeds).

    Actions: ``slow`` (default) re-plans the move in progress to the same target with a longer
    duration (``slow_factor`` x the remaining time, at least ``min_slow_s``), so the drone keeps
    going but stops pumping the swing; ``hold`` stops the drone at the current position estimate.
    At most ``max_per_move`` actions per move and one per ``cooldown_s``."""

    def __init__(self, enabled: bool = True, limit_deg: float = 15.0, cooldown_s: float = 3.0,
                 settle_s: float = 1.0, hold_s: float = 1.0, max_latency_s: float = 0.25,
                 action: str = "slow", slow_factor: float = 2.0, min_slow_s: float = 1.5,
                 max_per_move: int = 2, takeoff_settle_s: float = 5.0,
                 move_settle_s: float = 5.0, ambient_window_s: float = 10.0,
                 ambient_min_s: float = 5.0, ambient_update_s: float = 0.5):
        self.enabled = enabled
        self.limit_deg = limit_deg
        self.cooldown_s = cooldown_s
        self.settle_s = settle_s
        self.hold_s = hold_s
        self.max_latency_s = max_latency_s
        self.action = action
        self.slow_factor = slow_factor
        self.min_slow_s = min_slow_s
        self.max_per_move = max_per_move
        self.takeoff_settle_s = takeoff_settle_s
        self.move_settle_s = move_settle_s
        self.ambient_window_s = ambient_window_s
        self.ambient_min_s = ambient_min_s
        self.ambient_update_s = ambient_update_s
        self.holds = 0  # actions of type hold
        self.actions = 0  # every action (slow or hold)
        self.e2e_ms: list = []  # log sample -> command applied in the (simulated) firmware
        self.metric_deg: float | None = None
        self.armed = False
        self.last: dict | None = None  # the last action
        self.last_t: float | None = None  # Crazyflie clock of the last action (s)
        self.why = "off"
        self.ambient: deque = deque()  # (t, metric) in steady hover
        self.ambient_deg: float | None = None  # 95th percentile of |theta| + 2 sigma in hover
        self.ambient_t: float | None = None  # when ambient_deg was last computed
        self.move_key: int | None = None  # t_cf_ms of the operator's move being guarded
        self.move_actions = 0

    def reset(self) -> None:
        self.last_t = None
        self.ambient.clear()
        self.ambient_deg = None
        self.ambient_t = None
        self.move_key, self.move_actions = None, 0

    def note_hover(self, t: float, metric: float) -> None:
        """Track the ambient swing level over the last ``ambient_window_s`` of steady hover.

        The percentile is recomputed at most every ``ambient_update_s`` (a slow quantity): over a
        full 10 s window it costs ~130 us, more than the whole live filter's ~20 us per row."""
        a = self.ambient
        a.append((t, metric))
        while a and t - a[0][0] > self.ambient_window_s:
            a.popleft()
        if a[-1][0] - a[0][0] >= self.ambient_min_s and (
                self.ambient_t is None or not 0 <= t - self.ambient_t < self.ambient_update_s):
            self.ambient_deg = float(np.percentile([m for _, m in a], 95))
            self.ambient_t = t

    def state(self, now_t: float) -> dict:
        last = self.last
        return {"enabled": self.enabled, "limit_deg": self.limit_deg,
                "cooldown_s": self.cooldown_s, "settle_s": self.settle_s, "armed": self.armed,
                "why": self.why, "metric_deg": _r(self.metric_deg, 2), "holds": self.holds,
                "actions": self.actions, "action": self.action,
                "ambient_deg": _r(self.ambient_deg, 2),
                "e2e_ms_max": _r(max(self.e2e_ms), 2) if self.e2e_ms else None,
                "last": last,
                "alert": bool(last is not None and last.get("ok") and 0 <= now_t - last["t"] < 3.0)}


class LiveTwin:
    def __init__(self, session: SimSession, params: LiveParams | None = None):
        self.s = session
        self.guard = SwingGuard()
        self.est = LiveSwingEstimator(None)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self._batch: list = []  # rows produced since the last hand-over (runner thread)
        self.phase = None  # flight phase at the latest kin row (what the GCS knows)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._rec = None  # the recorder whose flight the rows below belong to
        self._rec_rows: list = []
        self._processed_ms = -1  # Crazyflie time of the last grid row processed
        # the worker thread's own CPU time (not wall time: that would count GIL waits while the
        # runner thread steps the simulator), sampled as (wall, cpu) for the load figure
        self._cpu_win: deque = deque()
        self._snap_wall = 0.0  # when the telemetry snapshot was last built
        self.snapshot: dict = {}
        if params is None:
            params = self._load_params()
        if params is not None:
            self.est.set_params(params, immediate=True)
        self._update_snapshot()
        session.tap.sinks.append(self._on_row)
        session.services.append(self)
        session.save_hooks.append(self._on_saved)
        session.extra["telemetry_twin_live"] = self.telemetry
        session.history.twin = self._history_values
        session.cmd_set_guard = types.MethodType(lambda _s, msg: self.cmd_set_guard(msg), session)

    # ------------------------------------------------------------------ parameters
    def _params_file(self) -> Path:
        return self.s.data_dir / PARAMS_FILE

    def _load_params(self) -> LiveParams | None:
        f = self._params_file()
        if not f.exists():
            return None
        try:
            return LiveParams.from_dict(json.loads(f.read_text(encoding="utf-8")))
        except (KeyError, TypeError, ValueError):
            return None

    def set_params(self, params: LiveParams, persist: bool = True) -> None:
        """New identified parameters (thread-safe: applied by the worker, in order with the rows).
        Used at once when the drone is not tracking, else from the next flight."""
        if persist:
            self.s.data_dir.mkdir(parents=True, exist_ok=True)
            self._params_file().write_text(json.dumps(params.to_dict(), indent=2),
                                           encoding="utf-8")
        self.q.put((_PARAMS, params))
        if not self.running:
            self.pump()

    # ------------------------------------------------------------------ feed (runner thread)
    def _on_row(self, sim, block: str, row: list) -> None:
        """Runner thread, at the tick the row is produced: stamp it and hand it over. Rows are
        handed over in batches that end with an imu row: with the firmware's block phases the
        imu row is the one that completes a grid row (kin at T, att at T-2, imu at T+4 ms), so
        this costs no latency and wakes the worker 100 times a second instead of 300."""
        if block not in BLOCKS_USED:
            return
        self._batch.append((block, row, time.perf_counter(),
                            sim.phase() if block == "kin" else None, self.s.recorder))
        if block == "imu" or len(self._batch) >= FLUSH_ROWS:
            self._flush()

    def _flush(self) -> None:
        batch, self._batch = self._batch, []
        if batch:
            self.q.put((_ROWS, batch))

    def on_reset(self) -> None:  # the Crazyflie rebooted (session reset); under the sim lock
        self._flush()
        self.q.put((_RESET,))

    # ------------------------------------------------------------------ worker
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="swingsim-live-twin", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                first = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            self._handle([first] + self._drain())

    def _drain(self) -> list:
        items = []
        while True:
            try:
                items.append(self.q.get_nowait())
            except queue.Empty:
                return items

    def pump(self) -> int:
        """Process the queued rows in the calling thread (when no worker runs: tests, scripts)."""
        self._flush()
        items = self._drain()
        if items:
            self._handle(items)
        return len(items)

    def _handle(self, items: list) -> None:
        rows = []
        for item in items:  # expand the row batches, keep markers in order
            if item[0] is _ROWS:
                rows += item[1]
            else:
                rows.append(item)
        for item in rows:
            if item[0] is _RESET:
                self.est.reset()
                self.guard.reset()
                continue
            if item[0] is _PARAMS:
                self.est.set_params(item[1])
                continue
            block, row, stamp, phase, rec = item
            if rec is not self._rec:  # the recording the row was produced in
                self._rec = rec
                if rec is not None:
                    self._rec_rows = []
            if phase is not None:
                self.phase = phase
            for e in self.est.feed(block, row, stamp):
                self._processed_ms = int(round(e.t * 1000))
                metric = self._check_guard(e)
                if rec is not None:
                    self._record(e, metric)
        now = time.perf_counter()
        if now - self._snap_wall >= SNAPSHOT_PERIOD_S or not self.running:
            self._update_snapshot()
        if threading.current_thread() is self._thread:
            w1 = time.perf_counter()
            self._cpu_win.append((w1, time.thread_time()))
            while len(self._cpu_win) > 2 and w1 - self._cpu_win[0][0] > 5.0:
                self._cpu_win.popleft()

    def load(self) -> float | None:
        """CPU share of the live-twin worker thread over the last ~5 s (None without a worker).
        Windows charges thread CPU time in clock ticks (15.6 ms): accurate over seconds."""
        w = self._cpu_win
        if len(w) < 2 or w[-1][0] - w[0][0] < 1.0:
            return None
        return (w[-1][1] - w[0][1]) / (w[-1][0] - w[0][0])

    # ------------------------------------------------------------------ swing guard
    def _check_guard(self, e) -> float | None:
        g = self.guard
        metric = None
        if e.theta is not None:
            metric = max(math.degrees(abs(e.theta[i]) + 2.0 * e.sigma[i]) for i in range(2))
        g.metric_deg = metric
        context, move = self._flight_context(e.t)
        tracked = (self.est.params is not None and self.phase == "FLYING" and metric is not None
                   and self.est.tracking_for() >= g.settle_s)
        if tracked and context == "hover":
            g.note_hover(e.t, metric)  # the ambient level is measured whether or not enabled
        if not g.enabled:
            g.armed, g.why = False, "off"
        elif self.est.params is None:
            g.armed, g.why = False, "needs an identified payload"
        elif self.phase != "FLYING":
            g.armed, g.why = False, f"waits for FLYING ({self.phase or 'no data'})"
        elif metric is None or self.est.tracking_for() < g.settle_s:
            g.armed, g.why = False, "estimate settling"
        elif e.latency_s is not None and e.latency_s > g.max_latency_s:
            g.armed, g.why = False, "estimate too old"
        elif g.ambient_deg is not None and g.limit_deg <= g.ambient_deg:
            g.armed, g.why = False, (f"inactive: limit {g.limit_deg:g}° is not above the ambient "
                                     f"swing ({g.ambient_deg:.1f}°)")
        elif context == "takeoff":
            g.armed, g.why = False, "waits for the take-off to settle"
        elif context == "settling":
            g.armed, g.why = False, "waits for the move's swing to settle"
        elif context != "move":
            g.armed, g.why = False, "armed; acts only during a move"
        else:
            g.armed, g.why = True, "armed"
        if not g.armed or metric <= g.limit_deg:
            return metric
        if g.last_t is not None and 0 <= e.t - g.last_t < g.cooldown_s:
            return metric
        key = self._operator_move_key()
        if key != g.move_key:
            g.move_key, g.move_actions = key, 0
        if g.move_actions >= g.max_per_move:
            return metric
        self._act(e, metric, move)
        return metric

    def _flight_context(self, t: float) -> tuple[str, dict | None]:
        """What the drone is doing at Crazyflie time ``t``, from the commands the ground station
        sent (so it works the same with the real drone): ``takeoff`` while the take-off plan runs
        and for ``takeoff_settle_s`` after it, ``move`` while a go_to/hold plan runs, ``settling``
        for ``move_settle_s`` after it, ``other`` after a land/stop, else ``hover``."""
        log = list(self.s.sim.command_log[-50:])  # copy: the runner thread appends
        for c in reversed(log):
            kind = c.get("type")
            if kind not in ("takeoff", "land", "stop", "emergency_stop") + MOVE_TYPES:
                continue
            if c.get("result") != 0:
                continue  # a refused command changed nothing
            t0 = c["t_cf_ms"] / 1000.0
            end = t0 + float(c.get("duration_s", 0.0) or 0.0)
            if kind == "takeoff":
                return ("takeoff", c) if t < end + self.guard.takeoff_settle_s else ("hover", None)
            if kind in MOVE_TYPES:
                if t <= end:
                    return "move", c
                return ("settling", None) if t < end + self.guard.move_settle_s else ("hover", None)
            return "other", c
        return "hover", None

    def _operator_move_key(self) -> int | None:
        """Identifies the operator's move being guarded (the twin's own re-plans continue it)."""
        for c in reversed(list(self.s.sim.command_log[-50:])):
            if c.get("type") in MOVE_TYPES and c.get("result") == 0 and c.get("source") != "twin":
                return c["t_cf_ms"]
        return None

    def _act(self, e, metric: float, move: dict | None) -> None:
        g = self.guard
        terms = [math.degrees(abs(e.theta[i]) + 2.0 * e.sigma[i]) for i in range(2)]
        ax = "xy"[terms.index(max(terms))]
        note = {"reason": "swing_guard", "metric_deg": round(metric, 3),
                "limit_deg": g.limit_deg, "axis": ax, "t_estimate": round(e.t, 3),
                "theta_deg": [round(math.degrees(v), 3) for v in e.theta],
                "sigma_deg": [round(math.degrees(v), 3) for v in e.sigma]}
        action = g.action
        if action == "slow" and (move is None or move.get("type") != "go_to" or move.get("relative")):
            action = "hold"  # only an absolute go_to can be re-planned to its own target
        if action == "slow":
            remaining = move["t_cf_ms"] / 1000.0 + float(move["duration_s"]) - e.t
            duration = max(g.slow_factor * remaining, g.min_slow_s)
            cmd = {"cmd": "go_to", "x": move["x"], "y": move["y"], "z": move["z"],
                   "yaw_deg": math.degrees(move.get("yaw", 0.0)), "duration": duration}
            note["action"] = "slow"
            note["slow_duration_s"] = round(duration, 3)
        else:
            cmd = {"cmd": "hold", "duration": g.hold_s}
            note["action"] = "hold"
        logged: list = []
        sim = self.s.sim
        try:
            with sim.lock:  # atomic with other commands: never override a land sent meanwhile
                if sim.phase() != "FLYING":
                    return
                g.last_t = e.t
                self.s.handle(cmd, source="twin", note=note, logged=logged)
        except CommandError as err:
            g.last = {"t": e.t, "ok": False, "error": str(err), **note}
            self.s.notices.append({"t": self.s.sim.t, "level": "warning",
                                   "text": f"Swing guard: {action} refused ({err})"})
            return
        e2e = 1e3 * (time.perf_counter() - e.stamp) if e.stamp is not None else None
        pos = next(([c.get("x"), c.get("y"), c.get("z")] for c in logged
                    if c.get("type") in MOVE_TYPES), [None, None, None])
        g.actions += 1
        g.move_actions += 1
        if action == "hold":
            g.holds += 1
        if e2e is not None:
            g.e2e_ms.append(e2e)
            note["e2e_ms"] = round(e2e, 3)  # the same dict is in the command log entry
        g.last = {"t": e.t, "ok": True, "pos": [_r(v, 3) for v in pos], "e2e_ms": _r(e2e, 2),
                  **note}
        where = ", ".join(f"{v:.2f}" for v in pos) if None not in pos else "?"
        what = (f"slow down to ({where}) m over {note['slow_duration_s']:.1f} s"
                if action == "slow" else f"hold at ({where}) m")
        self.s.notices.append({"t": self.s.sim.t, "level": "critical",
                               "text": f"Swing guard: |θ̂{ax}| + 2σ = {metric:.1f}° > "
                                       f"{g.limit_deg:g}° → {what}"})

    def cmd_set_guard(self, msg: dict) -> dict:
        g = self.guard
        if "limit_deg" in msg:
            limit = SimSession._num(msg, "limit_deg", None, 1.0, 60.0)
            if g.ambient_deg is not None and limit <= g.ambient_deg:
                raise CommandError(
                    f"limit {limit:g}° refused: in steady hover the bead already swings up to "
                    f"{g.ambient_deg:.1f}° (|θ̂| + 2σ, 95th percentile), so the guard would act "
                    f"all the time; choose a limit above {math.ceil(g.ambient_deg):d}°")
            g.limit_deg = limit
        if "enabled" in msg:
            g.enabled = bool(msg["enabled"])
        if "action" in msg:
            if msg["action"] not in GUARD_ACTIONS:
                raise CommandError(f"action must be one of {GUARD_ACTIONS}")
            g.action = msg["action"]
        if "cooldown_s" in msg:
            g.cooldown_s = SimSession._num(msg, "cooldown_s", None, 0.5, 30.0)
        self._update_snapshot()
        return {"guard": g.state(self.s.sim.t)}

    # ------------------------------------------------------------------ recording
    def _record(self, e, metric) -> None:
        nan = math.nan
        th = e.theta or (nan, nan)
        sg = e.sigma or (nan, nan)
        ns = tuple(nan if v is None else v for v in (e.nis or (None, None)))
        self._rec_rows.append((e.t, e.status, e.active, th[0], th[1], sg[0], sg[1], ns[0], ns[1],
                               nan if e.latency_s is None else e.latency_s,
                               nan if metric is None else metric))

    def _on_saved(self, path: Path, rec) -> None:
        """Save hook: the live estimates of the recorded flight, next to its logs."""
        import pandas as pd

        stop_ms = rec.stop_tick if rec.stop_tick is not None else self.s.sim.tick
        t_end = time.perf_counter() + 0.5
        while self.running and self._processed_ms < stop_ms - 20 and time.perf_counter() < t_end:
            time.sleep(0.005)  # let the worker catch up with the last rows
        if not self.running:
            self.pump()
        rows = [r for r in self._rec_rows if rec.start_tick / 1000 <= r[0] <= stop_ms / 1000]
        cols = ["t", "status", "active", "theta_x", "theta_y", "sigma_x", "sigma_y", "nis_x",
                "nis_y", "latency_s", "guard_metric_deg"]
        df = pd.DataFrame(rows, columns=cols)
        df.to_parquet(Path(path) / "live_twin.parquet", index=False)
        p = self.est.params
        nis = df[["nis_x", "nis_y"]].to_numpy().ravel()
        nis = nis[~pd.isna(nis)]
        lat = df.latency_s.dropna()
        flight = {"grid_rows": len(df), "tracking_rows": int((df.status == "tracking").sum()),
                  "nis_mean": float(nis.mean()) if len(nis) else None,
                  "latency_ms": {"median": 1e3 * float(lat.median()),
                                 "p95": 1e3 * float(lat.quantile(0.95)),
                                 "max": 1e3 * float(lat.max())} if len(lat) else None}
        info = {"params": p.to_dict() if p is not None else None,
                "guard": {k: getattr(self.guard, k) for k in ("enabled", "limit_deg",
                                                              "cooldown_s", "settle_s", "hold_s")},
                "guard_actions": [c for c in rec.commands() if c.get("source") == "twin"],
                "flight": flight, "stream": self.est.summary()}
        (Path(path) / "live_twin.json").write_text(json.dumps(info, indent=2, default=str),
                                                   encoding="utf-8")

    # ------------------------------------------------------------------ telemetry
    def _update_snapshot(self) -> None:
        self._snap_wall = time.perf_counter()
        est, e = self.est, self.est.last
        p = est.params
        status = "no_identification" if p is None else (e.status if e is not None else "inactive")
        theta = sigma = rate = None
        if e is not None and e.theta is not None:
            theta = [_r(math.degrees(v), 3) for v in e.theta]
            sigma = [_r(math.degrees(v), 3) for v in e.sigma]
            rate = [_r(math.degrees(v), 2) for v in e.rate]
        nis = est.nis.state()
        self.snapshot = {
            "status": status,
            "t": _r(e.t, 3) if e is not None else None,
            "active": bool(e is not None and e.active),
            "tracking_s": _r(est.tracking_for(), 2),
            "height_m": _r(e.height, 3) if e is not None else None,
            "theta_deg": theta, "sigma_deg": sigma, "rate_dps": rate,
            "nis": {"mean": _r(nis["mean"], 3), "lo": _r(nis["lo"], 3), "hi": _r(nis["hi"], 3),
                    "n": nis["n"], "window_s": est.nis.window * est.dt,
                    "consistent": nis["consistent"]},
            "latency_ms": {k: (_r(v, 2) if k != "n" else v)
                           for k, v in est.latency.summary().items()},
            "counts": {"rows": est.rows, "updates": est.updates, "late": est.aligner.late,
                       "out_of_order": est.aligner.out_of_order,
                       "missing": dict(est.aligner.missing),
                       "reboots": est.reboots},
            "params": None if p is None else {
                "length_m": _r(p.length, 4), "length_std_m": _r(p.length_std, 4),
                "mass_ratio": _r(p.mass_ratio, 4), "payload_mass_g": _r(p.payload_mass_g, 2),
                "damping_per_s": _r(p.damping, 3),
                "frequency_hz": _r(p.natural_frequency / (2 * math.pi), 4),
                "bias_mps2": [_r(b, 4) for b in p.biases],
                "accel_noise_std_g": _r(p.measurement_noise_std / 9.81, 4),
                "process_noise": _r(p.process_noise, 5), "source": p.source,
                "flight": Path(p.flight).name if p.flight else None},
            "pending_params": est.pending is not None,
        }

    def _history_values(self) -> list:
        """theta x, y and sigma x, y (deg) of the latest active estimate, for the chart history
        (runner thread: reads one reference the worker replaces atomically)."""
        e = self.est.last
        if e is None or e.theta is None or not e.active:
            return [None] * 4
        return [_r(math.degrees(v), 3) for v in (*e.theta, *e.sigma)]

    def telemetry(self) -> dict:
        if not self.running:
            self.pump()
        snap = dict(self.snapshot)
        now = self.s.sim.t
        if snap["active"] and snap["t"] is not None and now - snap["t"] > 0.25:
            snap["status"] = "stalled"  # no estimate for a while although the sim runs
        snap["age_s"] = _r(now - snap["t"], 3) if snap["t"] is not None else None
        snap["guard"] = self.guard.state(now)
        snap["load"] = _r(self.load(), 4)
        return snap


def attach_live(session: SimSession, params: LiveParams | None = None) -> LiveTwin:
    """Add the live twin (estimator, swing guard, telemetry, recording) to a session."""
    live = LiveTwin(session, params)
    session.live = live
    if session._thread is not None and session._thread.is_alive():
        live.start()
    return live


__all__ = ["LiveTwin", "SwingGuard", "attach_live", "PARAMS_FILE"]
