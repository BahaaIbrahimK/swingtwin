"""Live (in-flight) swing estimation: the incremental form of ``identification.swing.kalman_filter``.

After a flight, the twin identifies the payload (``identification.pipeline.identify_flight``) and
reconstructs the swing with a Kalman filter run over the whole recorded log. During the next
flight the same filter runs *live*: one log row in, an updated swing estimate out.

Per horizontal axis the model is ``models.pendulum.SwingModel`` (small angles, taut cable):

    theta'' = -wf^2 (theta + tilt) - b theta' + (D / (m_q L)) v,      wf^2 = g (1 + mu) / L
    y       =  mu g (theta + tilt) - (D / m_q) v + bias                (y = acc.x or acc.y, m/s^2)

The measured tilt (attitude estimate) and velocity estimate are the inputs, held constant over
each 10 ms step (zero-order hold); the measured body specific force is the output. The state is
(theta, theta_dot) with its 2x2 covariance. L, mu, b, the biases and the noise levels come from
the last identification (``LiveParams``) and are held fixed during the flight.

Pieces, each usable alone:

* ``BlockAligner``: the online version of ``sensors.log_schema.merge_blocks``. Log blocks arrive
  as separate packets, each stamped with the Crazyflie clock. A grid row at time T takes, from
  each block, the sample nearest to T within 6 ms. With the firmware's block phases (imu 1 ms,
  att 5 ms, kin 7 ms in each 10 ms period) the row at a kin time T uses att from T-2 ms and imu
  from T+4 ms, so a row can only be completed when the next imu packet has arrived. Missing
  packets leave the block empty (NaN) for that row; a block that stays silent is declared
  missing after ``max_wait_ms`` of progress on the other blocks; packets that come after their
  grid row was emitted are counted as late and dropped.
* ``AxisFilter``: one axis of the Kalman filter, with the arithmetic of ``kalman_filter`` in the
  same order, so a recorded flight replayed row by row gives the offline filtered estimates
  exactly, dropped packets included (same gap semantics, see below).
* ``NisMonitor``: windowed normalised-innovation-squared test. Over a window of n scalar
  innovations the mean NIS of a consistent filter is chi^2(nu)/nu. The innovations are
  correlated (the firmware's 30 Hz accelerometer filter), so nu is the effective number of
  independent terms, n (1 - rho^2) / (1 + rho^2) for lag-1 correlation rho (AR(1)); the flag is
  ``consistent`` when the window mean lies inside the two-sided (1 - alpha) bounds.
* ``LiveSwingEstimator``: aligner + two axis filters + gating + NIS + latency.

Choices (documented in docs/live/live_twin.md):

* **No identification -> no estimate.** Without identified parameters the estimator reports the
  status ``no_identification`` and gives no angle. The 2-state filter cannot express parameter
  uncertainty: a prior L "with large uncertainty" would still give a confident, wrong angle,
  and the swing guard would act on it.
* **Gating.** The model needs a taut cable. The filter runs while the estimated height above the
  take-off surface (``floor_z``: 0 for the floor, 0.9 m for the lab's box) is above the
  identified length plus a margin (hysteresis 0.10 m on, 0.05 m off), and restarts from the
  measurement (as ``kalman_filter`` does at its first sample) each time it becomes active.
* **Uncertainty.** sigma = sqrt(P_theta), the filter's own covariance. Measured on noisy
  simulated flights, 96-99 % of the true angles lie within +/-2 sigma. The AR(1) variance
  inflation that the identification applies to its *smoothed* swing (overconfident without it)
  would push the filtered coverage to ~100 %, so it is not applied here (``inflate_sigma``).
* **Gaps** (the semantics of ``kalman_filter``): a missing measurement skips the update
  (predict only, the covariance grows); a missing input (tilt or velocity) holds its last valid
  value (zero-order hold); the first row is used whatever is missing (theta = 0 if it cannot be
  computed). Only difference: before the first valid input of a span, the offline filter uses
  the first valid value of the whole span (a look-ahead); online, the current row's value.
* **Latency** of a grid row = host time when its estimate is ready - host time stamped on the
  sample nearest to the row time (in SwingSim: when the simulated firmware produced it).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import chi2

from twin_core.models.params import GRAVITY
from twin_core.models.pendulum import SwingModel, discretize
from twin_core.sensors.log_schema import G_FIRMWARE, TIME_COL, raw_columns

AXES = ("x", "y")
BLOCKS_USED = ("imu", "att", "kin")
LOG_PERIOD_MS = 10
DEFAULT_P0 = ((0.1**2, 0.0), (0.0, 1.0**2))  # as identification.swing.kalman_filter


# ====================================================================== parameters
@dataclass(frozen=True)
class LiveParams:
    """Everything the live filter takes from the last identification (fixed during a flight)."""

    length: float  # m, effective cable length L
    damping: float  # 1/s, swing damping rate b
    mass_ratio: float  # mu = m_p / m_q
    biases: tuple[float, float]  # m/s^2, output bias of acc.x, acc.y
    process_noise: float  # q, white-acceleration intensity of theta'' ((rad/s^2)^2 s)
    measurement_noise_std: float  # m/s^2, accelerometer noise (r = std^2)
    drag_over_mass: tuple[float, float] = (0.0, 0.0)  # D / m_q per axis, 1/s
    variance_inflation: float = 1.0  # (1 + rho) / (1 - rho) of the identification
    innovation_lag1: float = 0.0  # rho, lag-1 autocorrelation of the normalised innovations
    length_std: float | None = None  # m, for display
    payload_mass_g: float | None = None  # for display
    gravity: float = GRAVITY
    source: str = "identification"
    flight: str | None = None  # the flight the parameters were identified on

    def model(self, axis: int) -> SwingModel:
        return SwingModel(self.length, self.damping, self.mass_ratio, self.drag_over_mass[axis],
                          self.gravity)

    @property
    def natural_frequency(self) -> float:
        return math.sqrt(self.gravity * (1.0 + self.mass_ratio) / self.length)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["biases"] = list(self.biases)
        d["drag_over_mass"] = list(self.drag_over_mass)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LiveParams":
        fields = cls.__dataclass_fields__
        kw = {k: v for k, v in d.items() if k in fields}
        missing = [k for k in ("length", "damping", "mass_ratio", "biases", "process_noise",
                               "measurement_noise_std") if k not in kw]
        if missing:
            raise KeyError(f"live parameters need {missing} (an identification made by "
                           f"SwingSim's 'Identify last flight' or LiveParams.from_swing_estimate)")
        for k in ("biases", "drag_over_mass"):
            if k in kw:
                kw[k] = tuple(float(v) for v in (kw[k].values() if isinstance(kw[k], dict)
                                                 else kw[k]))
        return cls(**kw)

    @classmethod
    def from_swing_estimate(cls, est, drag_over_mass: dict | tuple = (0.0, 0.0),
                            length_std: float | None = None, payload_mass_g: float | None = None,
                            flight: str | None = None) -> "LiveParams":
        """From ``identification.swing.SwingEstimate`` (the result of ``SwingIdentifier.fit``)."""
        dm = tuple(drag_over_mass[a] for a in AXES) if isinstance(drag_over_mass, dict) \
            else tuple(drag_over_mass)
        rho = float(np.mean(list(est.whiteness_lag1.values()))) if est.whiteness_lag1 else 0.0
        return cls(length=float(est.length), damping=float(est.damping),
                   mass_ratio=float(est.mass_ratio),
                   biases=(float(est.biases["x"]), float(est.biases["y"])),
                   process_noise=float(est.process_noise),
                   measurement_noise_std=float(est.measurement_noise_std),
                   drag_over_mass=(float(dm[0]), float(dm[1])),
                   variance_inflation=float(est.variance_inflation), innovation_lag1=rho,
                   length_std=float(est.length_std if length_std is None else length_std),
                   payload_mass_g=payload_mass_g, flight=flight)


# ====================================================================== one axis of the filter
class AxisFilter:
    """Scalar-measurement Kalman filter for one axis, one sample at a time.

    ``predict`` + ``update`` reproduce one iteration of ``identification.swing.kalman_filter``
    (same expressions, same order of operations)."""

    def __init__(self, model: SwingModel, bias: float, q: float, r: float, dt: float):
        A, B, C, D = model.state_space()
        Phi, Gam = discretize(A, B, dt)
        self.p00, self.p01, self.p10, self.p11 = (float(v) for v in Phi.ravel())
        self.g0t, self.g0v = float(Gam[0, 0]), float(Gam[0, 1])
        self.g1t, self.g1v = float(Gam[1, 0]), float(Gam[1, 1])
        self.c0 = float(C[0, 0])
        self.d_tilt, self.d_vel = float(D[0, 0]), float(D[0, 1])
        self.q00, self.q01, self.q11 = q * dt**3 / 3.0, q * dt**2 / 2.0, q * dt
        self.bias, self.r = float(bias), float(r)
        self.a = self.w = 0.0
        self.P_a, self.P_aw, self.P_w = DEFAULT_P0[0][0], DEFAULT_P0[0][1], DEFAULT_P0[1][1]

    def initialize(self, y: float, tilt: float, vel: float, x0=None, P0=None) -> None:
        """First sample: theta from the measurement (theta_dot = 0), the default covariance."""
        if x0 is None:
            ok = math.isfinite(y) and math.isfinite(tilt) and math.isfinite(vel)
            th0 = (y - self.bias - self.d_vel * vel) / self.c0 - tilt if ok else 0.0
            x0 = (th0, 0.0)
        self.a, self.w = float(x0[0]), float(x0[1])
        P0 = DEFAULT_P0 if P0 is None else P0
        self.P_a, self.P_aw, self.P_w = P0[0][0], P0[0][1], P0[1][1]

    def predict(self, tilt: float, vel: float) -> None:
        """One step with the input held from the previous sample (ZOH)."""
        a, w = self.a, self.w
        self.a, self.w = (self.p00 * a + self.p01 * w + self.g0t * tilt + self.g0v * vel,
                          self.p10 * a + self.p11 * w + self.g1t * tilt + self.g1v * vel)
        P_a, P_aw, P_w = self.P_a, self.P_aw, self.P_w
        p00, p01, p10, p11 = self.p00, self.p01, self.p10, self.p11
        m00 = p00 * P_a + p01 * P_aw
        m01 = p00 * P_aw + p01 * P_w
        m10 = p10 * P_a + p11 * P_aw
        m11 = p10 * P_aw + p11 * P_w
        self.P_a = m00 * p00 + m01 * p01 + self.q00
        self.P_aw = m00 * p10 + m01 * p11 + self.q01
        self.P_w = m10 * p10 + m11 * p11 + self.q11

    def update(self, y: float, tilt: float, vel: float) -> tuple[float, float]:
        """Measurement update. Returns the innovation and its variance (nu, S)."""
        c0 = self.c0
        nu = y - (c0 * self.a + self.d_tilt * tilt + self.d_vel * vel + self.bias)
        S = c0 * c0 * self.P_a + self.r
        k0, k1 = self.P_a * c0 / S, self.P_aw * c0 / S
        self.a, self.w = self.a + k0 * nu, self.w + k1 * nu
        P_a, P_aw, P_w = self.P_a, self.P_aw, self.P_w
        self.P_a, self.P_aw, self.P_w = ((1 - k0 * c0) * P_a, (1 - k0 * c0) * P_aw,
                                         P_w - k1 * c0 * P_aw)
        return nu, S


# ====================================================================== NIS monitor
class NisMonitor:
    """Windowed NIS consistency test (two-sided chi-square bounds on the window mean)."""

    def __init__(self, window: int = 200, rho: float = 0.0, alpha: float = 0.05,
                 min_fill: float = 0.5):
        self.window = int(window)
        self.alpha = float(alpha)
        self.min_fill = float(min_fill)
        self.set_correlation(rho)
        self._steps: deque = deque()  # per grid step: (sum of NIS, number of terms)
        self._sum = 0.0
        self._n = 0
        self._bounds: dict[int, tuple[float, float]] = {}

    def set_correlation(self, rho: float) -> None:
        r2 = min(max(float(rho), 0.0), 0.95) ** 2
        self.dof_factor = (1.0 - r2) / (1.0 + r2)
        self._bounds = {}

    def reset(self) -> None:
        self._steps.clear()
        self._sum = 0.0
        self._n = 0

    def add(self, values) -> None:
        """NIS values of one grid step (0, 1 or 2 axes updated)."""
        s, n = float(sum(values)), len(values)
        self._steps.append((s, n))
        self._sum += s
        self._n += n
        while len(self._steps) > self.window:
            s0, n0 = self._steps.popleft()
            self._sum -= s0
            self._n -= n0

    def bounds(self, n: int) -> tuple[float, float]:
        """(lo, hi) for the mean of n scalar NIS terms of a consistent filter."""
        b = self._bounds.get(n)
        if b is None:
            nu = max(n * self.dof_factor, 1.0)
            b = (float(chi2.ppf(self.alpha / 2, nu) / nu), float(chi2.ppf(1 - self.alpha / 2, nu) / nu))
            self._bounds[n] = b
        return b

    def state(self) -> dict:
        n = self._n
        if n == 0:
            return {"mean": None, "lo": None, "hi": None, "n": 0, "consistent": None}
        mean = self._sum / n
        lo, hi = self.bounds(n)
        ready = n >= self.min_fill * self.window * 2  # two axes per step
        return {"mean": mean, "lo": lo, "hi": hi, "n": n,
                "consistent": (lo <= mean <= hi) if ready else None}


# ====================================================================== block alignment
@dataclass
class GridRow:
    t_ms: int  # grid time, Crazyflie clock (ms)
    t_s: float  # the same grid time in seconds, exactly as merge_blocks' np.arange grid has it
    values: dict  # block -> list of raw values (without the time column) or None (missing)
    sample_ms: dict  # block -> timestamp of the sample used (or None)
    stamp: float | None  # host time stamped on the sample nearest to t_ms


class BlockAligner:
    """Online ``merge_blocks``, sample for sample.

    Offline, ``merge_blocks`` builds a grid ``np.arange(t0, t1, 0.01)`` in seconds (t0 = the
    latest of the blocks' first timestamps) and matches each block with
    ``pandas.merge_asof(direction="nearest", tolerance=0.006)``: the backward candidate is the
    last sample <= the grid time, the forward one the first sample >= it, each valid within the
    tolerance, and the backward one wins ties. Here the grid times and the comparisons are the
    same float64 operations, so even the edge cases (a sample exactly 6 ms away, decided by
    rounding) come out as offline.

    Online, a grid row is emitted as soon as no future packet can change it. Blocks are periodic
    (10 ms): a packet comes at least ``min_spacing_ms`` after the previous one of its block. A
    block is decided once a sample at or after the grid time has arrived, or no future sample
    can be within tolerance, or the backward candidate already beats any future one.
    ``max_wait_ms`` bounds the wait for a silent block (measured on the other blocks' clocks)."""

    def __init__(self, blocks=BLOCKS_USED, period_ms: int = LOG_PERIOD_MS, tolerance_ms: int = 6,
                 min_spacing_ms: int = 5, max_wait_ms: int = 40):
        self.blocks = tuple(blocks)
        self.period = int(period_ms)
        self.tol = int(tolerance_ms)
        self.tol_s = tolerance_ms / 1000.0  # 0.006, the float merge_blocks uses
        self.step_s = 1.0 / (1000.0 / self.period)  # merge_blocks: 1.0 / rate_hz
        self.spacing = int(min_spacing_ms)
        self.max_wait = int(max_wait_ms)
        self.reset()

    def reset(self) -> None:
        self.buf = {b: deque() for b in self.blocks}  # (t_ms, t_s, values, stamp)
        self.first = {b: None for b in self.blocks}
        self.last = {b: None for b in self.blocks}
        self.next_t: int | None = None  # ms of the next grid row
        self.i = 0  # its index on the grid
        self.t0_s = self.delta_s = None
        self.late = 0  # packets that arrived after their grid row was emitted (dropped)
        self.out_of_order = 0  # packets older than the previous one of their block (dropped)
        self.missing = {b: 0 for b in self.blocks}  # grid rows without a sample of the block

    def grid_s(self, i: int) -> float:
        """Grid time i in seconds, as numpy's arange fills it: start, start + step, then
        start + i * ((start + step) - start)."""
        if i == 0:
            return self.t0_s
        if i == 1:
            return self.t0_s + self.step_s
        return self.t0_s + i * self.delta_s

    def push(self, block: str, t_ms: int, values, stamp: float | None = None) -> list[GridRow]:
        if block not in self.buf:
            return []
        t_ms = int(t_ms)
        last = self.last[block]
        if last is not None and t_ms <= last:
            self.out_of_order += 1
            return []
        self.last[block] = t_ms
        if self.first[block] is None:
            self.first[block] = t_ms
        if self.next_t is not None and t_ms < self.next_t - self.tol:
            self.late += 1  # >= 7 ms before the next grid row: it can never be matched
            return []
        self.buf[block].append((t_ms, t_ms / 1000.0, values, stamp))
        if self.next_t is None:
            if any(v is None for v in self.first.values()):
                return []
            self.next_t = max(self.first.values())
            self.t0_s = self.next_t / 1000.0
            self.delta_s = (self.t0_s + self.step_s) - self.t0_s
            self.i = 0
        return self._emit()

    def _decide(self, b: str, T: int, g: float, horizon: int):
        """(decided, sample or None) for block b at grid time T ms (g s)."""
        buf = self.buf[b]
        while len(buf) >= 2 and buf[1][1] <= g:  # only the last sample <= g can be "backward"
            buf.popleft()
        back = buf[0] if buf and buf[0][1] <= g else None
        fwd = next((x for x in buf if x[1] >= g), None)
        last = self.last[b]
        nxt = last + self.spacing if last is not None else None  # earliest next packet (ms)
        decided = fwd is not None or (nxt is not None and (
            nxt > T + self.tol  # no future packet within tolerance
            or (back is not None and nxt > T and T - back[0] <= self.tol
                and nxt - T >= T - back[0] + 1)))  # a future one cannot beat the backward one
        if not decided and horizon - T < self.max_wait:
            return False, None
        bd = g - back[1] if back is not None else None
        fd = fwd[1] - g if fwd is not None else None
        bv = bd is not None and bd <= self.tol_s
        fv = fd is not None and fd <= self.tol_s
        if bv and fv:
            return True, back if bd <= fd else fwd
        return True, back if bv else (fwd if fv else None)

    def _emit(self) -> list[GridRow]:
        out = []
        while True:
            T, g = self.next_t, self.grid_s(self.i)
            horizon = max(v for v in self.last.values() if v is not None)
            picks = {}
            for b in self.blocks:
                ok, smp = self._decide(b, T, g, horizon)
                if not ok:
                    return out
                picks[b] = smp
            values, used, anchor, anchor_d = {}, {}, None, None
            for b in self.blocks:
                smp = picks[b]
                if smp is None:
                    values[b] = used[b] = None
                    self.missing[b] += 1
                    continue
                values[b], used[b] = smp[2], smp[0]
                d = abs(smp[0] - T)
                if anchor_d is None or d < anchor_d:
                    anchor, anchor_d = smp, d
            out.append(GridRow(T, g, values, used, anchor[3] if anchor is not None else None))
            self.next_t = T + self.period
            self.i += 1


# ====================================================================== the live estimator
@dataclass
class LiveEstimate:
    t: float  # s, Crazyflie clock (grid time)
    status: str  # no_identification | inactive | tracking | coasting
    active: bool
    theta: tuple | None = None  # rad, (x, y)
    rate: tuple | None = None  # rad/s
    P: tuple | None = None  # per axis (P_theta, P_theta_thetadot, P_thetadot)
    sigma: tuple | None = None  # rad, sqrt(P_theta) (times the inflation if inflate_sigma)
    nis: tuple | None = None  # per axis nu^2 / S (None where not updated)
    nu: tuple | None = None  # per axis innovation (m/s^2)
    latency_s: float | None = None  # host time: sample stamp -> estimate available
    height: float | None = None  # m, stateEstimate.z used by the gate
    stamp: float | None = None  # host time stamped on the sample nearest to t
    y: tuple | None = None  # measured body specific force (x, y), m/s^2 (prediction = y - nu)
    pos: tuple | None = None  # position estimate (x, y, z), m


@dataclass
class LatencyStats:
    """Latency of the last ``window`` estimates (s). The mean is kept running; the 95th
    percentile is recomputed every ``refresh`` samples (it is the costly part)."""

    window: int = 500
    refresh: int = 100
    values: deque = field(default_factory=deque)
    total: float = 0.0
    max_s: float = 0.0
    count: int = 0
    _p95: float | None = None

    def add(self, v: float) -> None:
        self.values.append(v)
        self.total += v
        if len(self.values) > self.window:
            self.total -= self.values.popleft()
        self.max_s = max(self.max_s, v)
        self.count += 1
        if self._p95 is None or self.count % self.refresh == 0:
            self._p95 = float(np.quantile(np.fromiter(self.values, float), 0.95))

    def summary(self) -> dict:
        if not self.values:
            return {"last_ms": None, "mean_ms": None, "p95_ms": None, "max_ms": None, "n": 0}
        return {"last_ms": 1e3 * self.values[-1], "mean_ms": 1e3 * self.total / len(self.values),
                "p95_ms": 1e3 * self._p95, "max_ms": 1e3 * self.max_s, "n": self.count}


def tilt_xy(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float]:
    """Thrust-axis tilt toward +x and +y (rad); scalar form of swing.tilt_from_quaternion."""
    tx = 2.0 * (qx * qz + qw * qy)
    ty = 2.0 * (qy * qz - qw * qx)
    tz = 1.0 - 2.0 * (qx * qx + qy * qy)
    return math.atan2(tx, tz), math.atan2(ty, tz)


class LiveSwingEstimator:
    """Feed log rows one at a time (``feed``); get the swing estimate of every completed grid row.

    Rows are lists in the order of ``log_schema.raw_columns(block)``: ``[t_cf_ms, values...]``,
    exactly what the radio bridge stores and SwingSim's telemetry carries in ``log_rows``.
    """

    def __init__(self, params: LiveParams | None = None, rate_hz: float = 100.0,
                 gate: bool = True, gate_on_m: float = 0.10, gate_off_m: float = 0.05,
                 nis_window_s: float = 2.0, nis_alpha: float = 0.05,
                 start_t: float | None = None, stop_t: float | None = None,
                 inflate_sigma: bool = False, aligner: BlockAligner | None = None,
                 clock=time.perf_counter, floor_z: float = 0.0):
        self.dt = 1.0 / rate_hz
        self.inflate_sigma = inflate_sigma
        self.gate = gate
        self.gate_on, self.gate_off = gate_on_m, gate_off_m
        self.floor_z = float(floor_z)  # height of the surface the drone takes off from (m)
        self.start_t, self.stop_t = start_t, stop_t
        self.aligner = aligner or BlockAligner(period_ms=int(round(1000 * self.dt)))
        self.clock = clock
        self.nis = NisMonitor(int(round(nis_window_s / self.dt)), 0.0, nis_alpha)
        self.latency = LatencyStats()
        self.params: LiveParams | None = None
        self.pending: LiveParams | None = None
        self.filters: list[AxisFilter] | None = None
        self.reboots = 0
        self.rows = 0  # grid rows processed
        self.updates = 0
        self.last: LiveEstimate | None = None
        self.active_since: float | None = None
        self._behind: list = []  # rows far behind the stream (stale, or the start of a reboot)
        self._reset_track()
        if params is not None:
            self.set_params(params, immediate=True)

    # ------------------------------------------------------------------ parameters
    def set_params(self, params: LiveParams, immediate: bool = False) -> bool:
        """Use new parameters. While tracking they are kept for the next activation (the next
        flight), unless ``immediate``. Returns True if they are in use now."""
        if immediate or not self.active:
            self.params, self.pending = params, None
            self.filters = [AxisFilter(params.model(i), params.biases[i], params.process_noise,
                                       params.measurement_noise_std**2, self.dt)
                            for i in range(2)]
            self.nis.set_correlation(params.innovation_lag1)
            self._reset_track()
            return True
        self.pending = params
        return False

    def reset(self) -> None:
        """Forget the stream (the Crazyflie rebooted): new grid, filter off until re-activated."""
        self.aligner.reset()
        self._reset_track()
        self.last = None

    def _reset_track(self) -> None:
        self.active = False
        self.initialized = False
        self.prev_in = None  # (tilt, vel) of the previous grid row, NaN where missing
        self.held_tilt = [None, None]  # last valid input per axis (zero-order hold over gaps)
        self.held_vel = [None, None]
        self.active_since = None
        self.nis.reset()

    # ------------------------------------------------------------------ input
    def feed(self, block: str, row, stamp: float | None = None) -> list[LiveEstimate]:
        """One log row ``[t_cf_ms, values...]`` of block ``block``. Returns the estimates of the
        grid rows this row completed (often none or one)."""
        t_ms = int(row[0])
        last = self.aligner.last.get(block) if block in self.aligner.last else None
        if last is not None and t_ms < last - 1000:
            # far behind: one stale packet, or the Crazyflie clock restarted (a reboot). A reboot
            # is declared after REBOOT_ROWS such rows in a row; until then they are held.
            self._behind.append((block, row, stamp))
            if len(self._behind) < self.REBOOT_ROWS:
                return []
            self.reboots += 1
            held, self._behind = self._behind, []
            self.reset()
            out = []
            for b, r, s in held:
                out += self._push(b, r, s)
            return out
        if self._behind:  # they were stale packets after all
            self.aligner.out_of_order += len(self._behind)
            self._behind = []
        return self._push(block, row, stamp)

    REBOOT_ROWS = 3

    def _push(self, block: str, row, stamp) -> list[LiveEstimate]:
        return [self._step(g) for g in self.aligner.push(block, int(row[0]), row[1:], stamp)]

    def feed_rows(self, log_rows: dict, stamp: float | None = None) -> list[LiveEstimate]:
        """All rows of a telemetry ``log_rows`` message, in Crazyflie-clock order."""
        items = [(r[0], i, b, r) for i, b in enumerate(BLOCKS_USED) for r in log_rows.get(b, ())]
        items.sort(key=lambda it: (it[0], it[1]))
        out = []
        for _, _, b, r in items:
            out += self.feed(b, r, stamp)
        return out

    # ------------------------------------------------------------------ one grid row
    def _step(self, g: GridRow) -> LiveEstimate:
        self.rows += 1
        t = g.t_s  # the grid time exactly as merge_blocks has it
        imu, att, kin = g.values["imu"], g.values["att"], g.values["kin"]
        nan = math.nan
        y = (float(imu[0]) * G_FIRMWARE, float(imu[1]) * G_FIRMWARE) if imu is not None else (nan, nan)
        tilt = tilt_xy(*(float(v) for v in att[:4])) if att is not None else (nan, nan)
        vel = (float(kin[3]), float(kin[4])) if kin is not None else (nan, nan)
        z = float(kin[2]) if kin is not None else None
        pos = (float(kin[0]), float(kin[1]), float(kin[2])) if kin is not None else None

        if self.params is None:
            est = LiveEstimate(t, "no_identification", False, height=z, y=y, pos=pos)
            return self._finish(est, g)
        if not self.active and self.pending is not None:  # identified during the last flight
            self.set_params(self.pending, immediate=True)
        want = self._want_active(t, z)
        if want and not self.active:
            self.active = True
            self.active_since = t
        elif not want and self.active:
            self._reset_track()
        if not self.active:
            return self._finish(LiveEstimate(t, "inactive", False, height=z, y=y, pos=pos), g)

        # the gap semantics of identification.swing.kalman_filter, step for step
        f = self.filters
        if not self.initialized:  # first active row (k = 0): start from it, whatever is missing
            for i in range(2):
                f[i].initialize(y[i], tilt[i], vel[i])
            self.initialized = True
        else:  # predict with the previous row's input; a missing input holds its last valid value
            pt, pv = self.prev_in
            for i in range(2):
                f[i].predict(self._hold(self.held_tilt, i, pt[i], tilt[i]),
                             self._hold(self.held_vel, i, pv[i], vel[i]))
        self.prev_in = (tilt, vel)
        nis, nus = [None, None], [None, None]
        for i in range(2):  # a missing measurement (or input) skips the update: predict only
            if math.isfinite(y[i]) and math.isfinite(tilt[i]) and math.isfinite(vel[i]):
                nu, S = f[i].update(y[i], tilt[i], vel[i])
                nus[i], nis[i] = nu, nu * nu / S
        updated = [v for v in nis if v is not None]
        if updated:
            self.nis.add(updated)
            self.updates += 1
        k = self.params.variance_inflation if self.inflate_sigma else 1.0
        est = LiveEstimate(
            t, "tracking" if updated else "coasting", True,
            theta=(f[0].a, f[1].a), rate=(f[0].w, f[1].w),
            P=((f[0].P_a, f[0].P_aw, f[0].P_w), (f[1].P_a, f[1].P_aw, f[1].P_w)),
            sigma=(math.sqrt(max(f[0].P_a, 0.0) * k), math.sqrt(max(f[1].P_a, 0.0) * k)),
            nis=tuple(nis), nu=tuple(nus), height=z, y=y, pos=pos)
        return self._finish(est, g)

    @staticmethod
    def _hold(held: list, i: int, prev: float, current: float) -> float:
        """The input for a prediction step: the previous row's value, or the last valid one if
        it is missing. Before any valid value, kalman_filter uses the first valid value of the
        whole span (a look-ahead); online the closest is the current row's value (equal unless the
        first two rows both lack it), else 0."""
        if math.isfinite(prev):
            held[i] = prev
            return prev
        if held[i] is not None:
            return held[i]
        return current if math.isfinite(current) else 0.0

    def _want_active(self, t: float, z: float | None) -> bool:
        if self.start_t is not None and t < self.start_t:
            return False
        if self.stop_t is not None and t >= self.stop_t:
            return False
        if not self.gate:
            return True
        if z is None or not math.isfinite(z):
            return self.active  # no height in this row: keep the current decision
        L = self.params.length
        return z - self.floor_z > L + (self.gate_off if self.active else self.gate_on)

    def _finish(self, est: LiveEstimate, g: GridRow) -> LiveEstimate:
        if g.stamp is not None:
            est.stamp = g.stamp
            est.latency_s = self.clock() - g.stamp
            self.latency.add(est.latency_s)
        self.last = est
        return est

    # ------------------------------------------------------------------ reporting
    def tracking_for(self) -> float:
        """Seconds of continuous activity (0 when inactive)."""
        if not self.active or self.active_since is None or self.last is None:
            return 0.0
        return self.last.t - self.active_since

    def summary(self) -> dict:
        a = self.aligner
        return {"rows": self.rows, "updates": self.updates, "late": a.late,
                "out_of_order": a.out_of_order, "missing": dict(a.missing),
                "reboots": self.reboots,
                "nis": self.nis.state(), "latency": self.latency.summary()}


# ====================================================================== offline helpers
def rows_in_arrival_order(logs: dict, blocks=BLOCKS_USED):
    """(block, row) pairs of a stored flight in Crazyflie-clock order: the order in which the
    radio delivers them (blocks have different phases inside each 10 ms period)."""
    items = []
    for i, b in enumerate(blocks):
        df = logs[b][raw_columns(b)]
        for r in df.itertuples(index=False, name=None):
            items.append((int(r[0]), i, b, list(r)))
    items.sort(key=lambda it: (it[0], it[1]))
    return [(b, r) for _, _, b, r in items]


def replay(logs: dict, estimator: LiveSwingEstimator, drop=None):
    """Feed a stored flight row by row; returns the list of estimates. ``drop(block, row)``
    may return True to simulate a lost packet."""
    out = []
    for b, r in rows_in_arrival_order(logs):
        if drop is not None and drop(b, r):
            continue
        out += estimator.feed(b, r)
    return out


def estimates_frame(estimates):
    """Estimates as a DataFrame indexed by Crazyflie time (s)."""
    import pandas as pd

    nan = math.nan
    rows = []
    for e in estimates:
        th = e.theta or (nan, nan)
        sg = e.sigma or (nan, nan)
        ns = tuple(nan if v is None else v for v in (e.nis or (None, None)))
        rows.append((e.t, e.status, e.active, th[0], th[1], sg[0], sg[1], ns[0], ns[1],
                     nan if e.latency_s is None else e.latency_s))
    return pd.DataFrame(rows, columns=["t", "status", "active", "theta_x", "theta_y", "sigma_x",
                                       "sigma_y", "nis_x", "nis_y", "latency_s"]).set_index("t")


__all__ = ["AXES", "BLOCKS_USED", "AxisFilter", "BlockAligner", "GridRow", "LiveEstimate",
           "LiveParams", "LiveSwingEstimator", "NisMonitor", "estimates_frame", "replay",
           "rows_in_arrival_order", "tilt_xy", "TIME_COL"]
