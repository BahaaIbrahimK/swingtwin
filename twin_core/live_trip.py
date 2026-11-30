"""The live twin of one laboratory trip (GOALS.md, step 6).

During the decided round trip the twin

1. **tracks** the unmeasured swing from the drone's own telemetry: every log row that arrives over
   the radio goes into ``LiveSwingEstimator`` (identified parameters, gate on the height above the
   take-off box);
2. **compares** what it sees with what it forecast before take-off (``ForecastBand``: the swing
   band and the drone's path of the chosen trip, from the same model that made the decision), and
   its one-step prediction of the measured body acceleration with the measurement (the filter's
   innovation): measured and predicted side by side, with the error;
3. **guards** the trip (``TripGuard``, the in-flight return arrow): if |theta_hat| + 2 sigma on
   either axis exceeds the limit during a leg, it asks the flight script to slow the rest of the
   trip down.

It is transport-independent: rows come from the cflib log callbacks (``Logbook.listeners``) on
the real drone or from the simulator's cflib facade; the flight script sends the commands. The
callbacks run on the radio thread, so ``on_row`` only filters, decides and queues; the flight
thread collects actions with ``take_action``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from twin_core.estimation import LiveParams, LiveSwingEstimator
from twin_core.estimation.live_swing import BLOCKS_USED

PHASES = ("before", "out", "hold", "back", "after")


# ====================================================================== timeline of the trip
@dataclass(frozen=True)
class TripTimeline:
    """When each part of the trip happens. ``t0`` is the trip start on the Crazyflie clock (s);
    the other times are seconds after it."""

    t0: float
    out_end: float
    back_start: float
    end: float

    @classmethod
    def of(cls, route, t0: float) -> "TripTimeline":
        legs = getattr(route, "legs", None)
        if legs is not None:
            return cls(float(t0), legs[0].total_duration, route.back_start, route.total_duration)
        T = route.total_duration
        return cls(float(t0), T, T, T)

    def phase(self, t: float) -> str:
        s = t - self.t0
        if s < 0:
            return "before"
        if s < self.out_end:
            return "out"
        if s < self.back_start:
            return "hold"
        if s < self.end:
            return "back"
        return "after"


def axis_of(route) -> tuple[np.ndarray, np.ndarray]:
    """(start xy, unit vector toward the far point) of a route (one-way or round trip)."""
    far = np.asarray(getattr(route, "via", route.goal)[:2], float)
    start = np.asarray(route.start[:2], float)
    d = far - start
    n = float(np.linalg.norm(d))
    return start, (d / n if n > 0 else np.array([1.0, 0.0]))


# ====================================================================== pre-flight forecast
@dataclass
class ForecastBand:
    """The twin's pre-flight forecast of the chosen trip, against time since the trip start:
    total swing quantiles (deg) and the drone's median position along the trip axis (m)."""

    t: list
    swing_p05: list
    swing_p50: list
    swing_p95: list
    along_p50: list
    peak_p50_deg: float
    peak_p95_deg: float
    p_exceed: float
    limit_deg: float
    n_runs: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ForecastBand":
        return cls(**d)


def _band_run(job):
    from twin_core.decision.metrics import total_swing_deg
    from twin_core.decision.simulate import simulate_outcome

    config, route, m, L, b, noise, seed, lead, settle, wake_q = job
    _, res = simulate_outcome(config, route, m, L, b, noise=noise, seed=seed, lead_s=lead,
                              settle_s=settle, return_result=True, payload_turbulence_q=wake_q)
    tr = res.truth
    t = tr.index.to_numpy() - lead
    start, u = axis_of(route)
    along = (tr[["x", "y"]].to_numpy() - start) @ u
    return t, total_swing_deg(tr), along


def forecast_band(config, route, belief, limit_deg: float, n_runs: int = 32, noise=None,
                  wake_q: float = 0.0, lead_s: float = 6.0, settle_s: float = 3.0,
                  seed: int = 7, workers: int = 4, dt: float = 0.05) -> ForecastBand:
    """Fly the chosen trip ``n_runs`` times on the twin's model (belief samples, noise, wake) and
    keep the swing quantiles and the median drone path on a ``dt`` grid from -lead_s to the end
    of the settle. This is what the dashboard shows as "predicted"."""
    from concurrent.futures import ProcessPoolExecutor

    rng = np.random.default_rng(seed)
    samples = belief.sample(n_runs, rng)
    seeds = rng.integers(0, 2**31 - 1, size=n_runs)
    jobs = [(config, route, *map(float, samples[i]), noise, int(seeds[i]), lead_s, settle_s,
             wake_q) for i in range(n_runs)]
    if workers <= 1:
        runs = [_band_run(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(_band_run, jobs))
    grid = np.arange(-lead_s, route.total_duration + settle_s + 1e-9, dt)
    sw = np.array([np.interp(grid, t, s) for t, s, _ in runs])
    al = np.array([np.interp(grid, t, a) for t, _, a in runs])
    in_trip = [(t >= 0) & (t <= route.total_duration + 2.0) for t, _, _ in runs]
    peaks = np.array([float(s[m].max()) for (_, s, _), m in zip(runs, in_trip)])
    q = np.quantile(sw, [0.05, 0.5, 0.95], axis=0)
    # the swing is a random process: with a few dozen runs the pointwise quantiles are ragged;
    # a centred 0.35 s moving average shows the band, not its sampling noise
    k = max(int(round(0.35 / dt)) | 1, 1)
    if k > 1:
        pad = k // 2
        q = np.array([np.convolve(np.pad(row, pad, mode="edge"), np.ones(k) / k, mode="valid")
                      for row in q])
    return ForecastBand(grid.round(4).tolist(), q[0].tolist(), q[1].tolist(), q[2].tolist(),
                        np.median(al, axis=0).tolist(), float(np.median(peaks)),
                        float(np.quantile(peaks, 0.95)), float(np.mean(peaks > limit_deg)),
                        float(limit_deg), int(n_runs))


# ====================================================================== the guard
@dataclass
class TripGuard:
    """The in-flight return arrow for an uploaded trip (the rules of SwingSim's ``SwingGuard``).

    Metric: max over the two axes of |theta_hat| + 2 sigma (deg). It measures the ambient level
    (95th percentile of the metric) in the hover before the trip and stays inactive when the limit
    is not above it (it would otherwise stop every trip). It acts only during a leg (never in the
    take-off, the hover, the hold at B or the landing), only on an estimate that has tracked for
    ``settle_s`` and is fresh, and at most once per trip: the flight script then flies the rest of
    the trip slowly (``slow_duration``)."""

    limit_deg: float = 15.0
    enabled: bool = True
    settle_s: float = 1.0
    max_latency_s: float = 0.25
    slow_factor: float = 2.0
    min_slow_s: float = 1.5
    ambient_min_s: float = 5.0
    ambient: list = field(default_factory=list)
    ambient_deg: float | None = None
    armed: bool = False
    why: str = "off"
    fired: dict | None = None

    def note_ambient(self, t: float, metric: float) -> None:
        self.ambient.append((t, metric))
        if self.ambient[-1][0] - self.ambient[0][0] >= self.ambient_min_s:
            self.ambient_deg = float(np.percentile([m for _, m in self.ambient], 95))

    def check(self, t: float, phase: str, metric: float | None, tracking_s: float,
              latency_s: float | None) -> dict | None:
        if not self.enabled:
            self.armed, self.why = False, "off"
        elif self.fired is not None:
            self.armed, self.why = False, "acted (rest of the trip slowed)"
        elif metric is None or tracking_s < self.settle_s:
            self.armed, self.why = False, "estimate settling"
        elif latency_s is not None and latency_s > self.max_latency_s:
            self.armed, self.why = False, "estimate too old"
        elif self.ambient_deg is not None and self.limit_deg <= self.ambient_deg:
            self.armed, self.why = False, (f"inactive: limit {self.limit_deg:g} deg not above the "
                                           f"ambient swing ({self.ambient_deg:.1f} deg)")
        elif phase not in ("out", "back"):
            self.armed, self.why = False, f"armed in the legs only ({phase})"
        else:
            self.armed, self.why = True, "armed"
        if not self.armed or metric <= self.limit_deg:
            return None
        self.fired = {"t": float(t), "phase": phase, "metric_deg": float(metric),
                      "limit_deg": self.limit_deg}
        return dict(self.fired)

    def slow_duration(self, remaining_s: float) -> float:
        return max(self.slow_factor * max(remaining_s, 0.0), self.min_slow_s)


# ====================================================================== the live twin
class TripTwin:
    """Live twin of one trip. ``route`` is the trip in the drone's (absolute) coordinates."""

    PUBLISH_EVERY = 3  # dashboard samples at ~33 Hz

    def __init__(self, params: LiveParams, route, floor_z: float = 0.0,
                 guard: TripGuard | None = None, band: ForecastBand | None = None,
                 publish=None, clock=time.perf_counter):
        self.route = route
        self.est = LiveSwingEstimator(params, floor_z=floor_z, clock=clock)
        self.guard = guard
        self.band = band
        self.publish = publish
        self.clock = clock
        self.lock = threading.Lock()
        self.timeline: TripTimeline | None = None
        self.hover_from: float | None = None
        self.records: list = []
        self.pending: dict | None = None
        self.n = 0
        self.start_xy, self.u = axis_of(route)

    # ------------------------------------------------------------------ events from the script
    def mark_hover(self, t_cf_s: float) -> None:
        """Steady hover from now on (the guard measures the ambient swing until the trip)."""
        self.hover_from = float(t_cf_s)

    def start_trip(self, t_cf_s: float) -> None:
        self.timeline = TripTimeline.of(self.route, t_cf_s)
        if self.publish:
            self.publish({"type": "trip_start", "t0": float(t_cf_s)})

    def take_action(self) -> dict | None:
        with self.lock:
            a, self.pending = self.pending, None
            return a

    # ------------------------------------------------------------------ data from the radio
    def on_row(self, block: str, row) -> None:
        if block not in BLOCKS_USED:
            return
        with self.lock:
            for e in self.est.feed(block, row, stamp=self.clock()):
                self._handle(e)

    def _handle(self, e) -> None:
        phase = self.timeline.phase(e.t) if self.timeline else "before"
        metric = (max(math.degrees(abs(e.theta[i]) + 2.0 * e.sigma[i]) for i in range(2))
                  if e.theta is not None else None)
        tracking = self.est.tracking_for()
        g = self.guard
        if g is not None:
            if (phase == "before" and self.hover_from is not None and e.t >= self.hover_from
                    and metric is not None and tracking >= g.settle_s):
                g.note_ambient(e.t, metric)
            act = g.check(e.t, phase, metric, tracking, e.latency_s)
            if act is not None:
                act["remaining_leg_s"] = self._remaining_leg(e.t, phase)
                self.pending = act
                if self.publish:
                    self.publish({"type": "guard", **act})
        swing = sig = None
        if e.theta is not None:
            swing = math.degrees(math.atan(math.hypot(math.tan(e.theta[0]), math.tan(e.theta[1]))))
            sig = math.degrees(max(e.sigma))
        along = ref = None
        if e.pos is not None:
            along = float((np.asarray(e.pos[:2]) - self.start_xy) @ self.u)
        if self.timeline is not None:
            p, _, _ = self.route.reference(e.t - self.timeline.t0)
            ref = float((np.asarray(p[:2]) - self.start_xy) @ self.u)
        y_pred = (tuple(None if (e.nu is None or e.nu[i] is None or e.y is None)
                        else e.y[i] - e.nu[i] for i in range(2)) if e.y is not None else None)
        rec = {"t": e.t, "phase": phase, "status": e.status, "swing_deg": swing,
               "sigma_deg": sig, "metric_deg": metric,
               "theta_x_deg": None if e.theta is None else math.degrees(e.theta[0]),
               "theta_y_deg": None if e.theta is None else math.degrees(e.theta[1]),
               "acc_x": None if e.y is None else e.y[0],
               "acc_x_pred": None if y_pred is None else y_pred[0],
               "acc_y": None if e.y is None else e.y[1],
               "acc_y_pred": None if y_pred is None else y_pred[1],
               "along_m": along, "along_ref_m": ref,
               "z": None if e.pos is None else e.pos[2], "latency_s": e.latency_s,
               "guard": None if g is None else g.why}
        self.records.append(rec)
        self.n += 1
        if self.publish and self.n % self.PUBLISH_EVERY == 0:
            self.publish({"type": "sample", **rec, "nis_consistent": self.est.nis.state().get(
                "consistent"), "latency_p95_ms": self.est.latency.summary().get("p95_ms"),
                "ambient_deg": None if g is None else g.ambient_deg})

    def _remaining_leg(self, t: float, phase: str) -> float:
        tl = self.timeline
        if tl is None:
            return 0.0
        s = t - tl.t0
        return (tl.out_end - s) if phase == "out" else (tl.end - s)

    # ------------------------------------------------------------------ after the flight
    def frame(self) -> pd.DataFrame:
        """The record of the flight. ``phase`` follows the trip timeline exactly; ``phase_live``
        is what the twin knew when it processed the row (the first row or two of the trip are
        processed a few ms before the script reports the start)."""
        if not self.records:
            return pd.DataFrame()
        df = pd.DataFrame(self.records).set_index("t")
        df["phase_live"] = df["phase"]
        if self.timeline is not None:
            df["phase"] = [self.timeline.phase(t) for t in df.index]
        return df

    def summary(self) -> dict:
        s = self.est.summary()
        g = self.guard
        return {"estimator": s, "timeline": None if self.timeline is None else asdict(self.timeline),
                "guard": None if g is None else {"limit_deg": g.limit_deg, "enabled": g.enabled,
                                                 "ambient_deg": g.ambient_deg, "fired": g.fired,
                                                 "why_last": g.why},
                "band": None if self.band is None else {
                    k: getattr(self.band, k) for k in ("peak_p50_deg", "peak_p95_deg",
                                                       "p_exceed", "limit_deg", "n_runs")}}
