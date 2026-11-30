"""Routes the decision layer chooses between, and the reference the drone flies.

A route is one straight rest-to-rest move (the firmware's 7th-order go_to polynomial) from
``start`` to ``goal`` in ``duration`` seconds, optionally input-shaped. Input shaping (Singer &
Seering, 1990) convolves the move with impulses timed to the swing so the swing it excites cancels:

    ZV : A = [1, K] / (1 + K),            t = [0, Td/2]
    ZVD: A = [1, 2K, K^2] / (1 + K)^2,    t = [0, Td/2, Td]
    K = exp(-zeta pi / sqrt(1 - zeta^2)),  Td = 2 pi / (omega_n sqrt(1 - zeta^2))

``omega_n`` and ``zeta`` describe the swing mode the shaper is designed for (from the twin's
identification). The shaped reference is a sum of shifted, scaled copies of the move, i.e. a
piecewise 7th-order polynomial that the Crazyflie can fly as an uploaded trajectory
(``poly4d_pieces``, at most 31 pieces in the 4 kB trajectory memory).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial

from twin_core.models.trajectory import smoothstep7

SHAPERS = ("none", "zv", "zvd")
MAX_TRAJECTORY_PIECES = 31  # 4096 B trajectory memory / 132 B per Poly4D piece (firmware_facts)
POLY_DEGREE = 7
_S7 = Polynomial([0.0, 0.0, 0.0, 0.0, 35.0, -84.0, 70.0, -20.0])  # smoothstep7 in tau


def shaper_impulses(kind: str, omega_n: float | None = None, zeta: float = 0.0):
    """(time s, amplitude) pairs; amplitudes are positive and sum to 1."""
    if kind == "none":
        return [(0.0, 1.0)]
    if kind not in SHAPERS:
        raise ValueError(f"unknown shaper '{kind}' (choose from {SHAPERS})")
    if omega_n is None or omega_n <= 0:
        raise ValueError("a shaper needs the swing natural frequency omega_n > 0 (rad/s)")
    if not 0.0 <= zeta < 1.0:
        raise ValueError("damping ratio must be in [0, 1)")
    root = math.sqrt(1.0 - zeta * zeta)
    K = math.exp(-zeta * math.pi / root)
    half = math.pi / (omega_n * root)  # half the damped period
    if kind == "zv":
        return [(0.0, 1.0 / (1.0 + K)), (half, K / (1.0 + K))]
    d = (1.0 + K) ** 2
    return [(0.0, 1.0 / d), (half, 2.0 * K / d), (2.0 * half, K * K / d)]


@dataclass(frozen=True)
class Poly4dPiece:
    """One uploaded-trajectory piece: ascending coefficients in local time t in [0, duration]."""

    duration: float
    x: tuple[float, ...]
    y: tuple[float, ...]
    z: tuple[float, ...]
    yaw: tuple[float, ...]

    def evaluate(self, t: float) -> np.ndarray:
        return np.array([np.polynomial.polynomial.polyval(t, c) for c in (self.x, self.y, self.z)])


@dataclass(frozen=True)
class RouteSpec:
    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    duration: float  # s, duration of the underlying go_to move
    shaper: str = "none"
    omega_n: float | None = None  # rad/s, swing mode the shaper is designed for
    zeta: float = 0.0  # damping ratio of that mode
    yaw_rad: float = 0.0

    kind = "one_way"

    def __post_init__(self):
        object.__setattr__(self, "start", tuple(float(v) for v in self.start))
        object.__setattr__(self, "goal", tuple(float(v) for v in self.goal))
        if self.duration <= 0:
            raise ValueError("duration must be positive")
        shaper_impulses(self.shaper, self.omega_n, self.zeta)  # validates

    # ------------------------------------------------------------------ timing
    @property
    def impulses(self):
        return shaper_impulses(self.shaper, self.omega_n, self.zeta)

    @property
    def total_duration(self) -> float:
        """Time until the reference is at rest at the goal (move + last impulse delay)."""
        return self.duration + self.impulses[-1][0]

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(np.subtract(self.goal, self.start)))

    # ------------------------------------------------------------------ reference
    def reference(self, t: float):
        """(position, velocity, acceleration) at time t after the route starts (world frame)."""
        start, d, T = np.array(self.start), np.subtract(self.goal, self.start), self.duration
        p, v, a = start.copy(), np.zeros(3), np.zeros(3)
        for ti, amp in self.impulses:
            s, ds, dds, _ = smoothstep7((t - ti) / T)
            p += amp * d * s
            v += amp * d * ds / T
            a += amp * d * dds / T**2
        return p, v, a

    def as_reference(self, t0: float = 0.0):
        """Callable t -> (p, v, a) for the simulators, with the route starting at time t0."""
        return lambda t: self.reference(t - t0)

    def peak_acceleration(self, samples: int = 4001) -> float:
        ts = np.linspace(0.0, self.total_duration, samples)
        return float(max(np.linalg.norm(self.reference(t)[2]) for t in ts))

    # ------------------------------------------------------------------ uploaded trajectory
    def breakpoints(self) -> list[float]:
        pts = sorted({round(ti, 12) for ti, _ in self.impulses}
                     | {round(ti + self.duration, 12) for ti, _ in self.impulses})
        return pts

    def poly4d_pieces(self) -> list[Poly4dPiece]:
        """The shaped reference as piecewise 7th-order polynomials (Crazyflie Poly4D pieces)."""
        T = self.duration
        start, goal = np.array(self.start), np.array(self.goal)
        d = goal - start
        bps = self.breakpoints()
        pieces = []
        for b0, b1 in zip(bps[:-1], bps[1:]):
            if b1 - b0 < 1e-9:
                continue
            mid = 0.5 * (b0 + b1)
            coeffs = np.zeros((3, POLY_DEGREE + 1))
            for ti, amp in self.impulses:
                if mid < ti:
                    coeffs[:, 0] += amp * start
                elif mid > ti + T:
                    coeffs[:, 0] += amp * goal
                else:
                    s_local = _S7(Polynomial([(b0 - ti) / T, 1.0 / T]))  # s(u), u = t - b0
                    c = np.zeros(POLY_DEGREE + 1)
                    c[: len(s_local.coef)] = s_local.coef
                    coeffs[:, 0] += amp * start
                    coeffs += amp * np.outer(d, c)
            yaw = (self.yaw_rad,) + (0.0,) * POLY_DEGREE
            pieces.append(Poly4dPiece(b1 - b0, tuple(coeffs[0]), tuple(coeffs[1]),
                                      tuple(coeffs[2]), yaw))
        if len(pieces) > MAX_TRAJECTORY_PIECES:
            raise ValueError(f"route needs {len(pieces)} pieces > {MAX_TRAJECTORY_PIECES}")
        return pieces


@dataclass(frozen=True)
class RoundTripSpec:
    """Out to ``via``, hold ``hold_s`` there, and back to ``start`` (the laboratory task: take
    off from the box, visit point B, return to the box).

    Both legs are the same kind of move as ``RouteSpec`` (``duration``, ``shaper``, ``omega_n``,
    ``zeta``), so the shaper cancels the swing excited by each leg. The two legs never overlap:
    the back leg starts ``hold_s`` after the out leg's reference has come to rest at ``via``.
    The swing left over from the out leg may still be present when the back leg starts; the
    forecast flies the whole trip, so that interaction is part of the prediction.

    Exposes the attributes the decision layer and the simulators use (``start``, ``goal`` =
    ``start``, ``duration``, ``shaper``, ``omega_n``, ``zeta``, ``yaw_rad``, ``total_duration``,
    ``reference``, ``as_reference``, ``poly4d_pieces``) plus ``via``, ``hold_s``, ``legs`` and
    ``release_window`` (the hold at ``via``, where the bead would be released)."""

    start: tuple[float, float, float]
    via: tuple[float, float, float]
    duration: float  # s, duration of each leg's underlying go_to move
    shaper: str = "none"
    omega_n: float | None = None
    zeta: float = 0.0
    yaw_rad: float = 0.0
    hold_s: float = 2.0

    kind = "round_trip"

    def __post_init__(self):
        object.__setattr__(self, "start", tuple(float(v) for v in self.start))
        object.__setattr__(self, "via", tuple(float(v) for v in self.via))
        if self.hold_s < 0:
            raise ValueError("hold_s must be >= 0")
        self.legs  # validates duration and shaper through RouteSpec

    @property
    def legs(self) -> tuple[RouteSpec, RouteSpec]:
        args = (self.duration, self.shaper, self.omega_n, self.zeta, self.yaw_rad)
        return (RouteSpec(self.start, self.via, *args), RouteSpec(self.via, self.start, *args))

    @property
    def goal(self) -> tuple[float, float, float]:
        return self.start

    @property
    def impulses(self):
        return self.legs[0].impulses

    @property
    def back_start(self) -> float:
        """Time (s after the trip starts) at which the back leg starts."""
        return self.legs[0].total_duration + self.hold_s

    @property
    def total_duration(self) -> float:
        out, back = self.legs
        return out.total_duration + self.hold_s + back.total_duration

    @property
    def release_window(self) -> tuple[float, float]:
        """The hold at ``via`` (s after the trip starts)."""
        t = self.legs[0].total_duration
        return (t, t + self.hold_s)

    @property
    def distance(self) -> float:
        """One-way distance to ``via``."""
        return float(np.linalg.norm(np.subtract(self.via, self.start)))

    def reference(self, t: float):
        out, back = self.legs
        if t < self.back_start:
            return out.reference(t)  # out.reference holds at via after the out leg
        return back.reference(t - self.back_start)

    def as_reference(self, t0: float = 0.0):
        return lambda t: self.reference(t - t0)

    def peak_acceleration(self, samples: int = 4001) -> float:
        return max(leg.peak_acceleration(samples) for leg in self.legs)

    def poly4d_pieces(self) -> list[Poly4dPiece]:
        """Out leg, a constant piece holding at ``via`` (if ``hold_s`` > 0), back leg."""
        out, back = self.legs
        pieces = list(out.poly4d_pieces())
        if self.hold_s > 1e-9:
            hold = tuple((v,) + (0.0,) * POLY_DEGREE for v in self.via)
            pieces.append(Poly4dPiece(self.hold_s, *hold, (self.yaw_rad,) + (0.0,) * POLY_DEGREE))
        pieces += back.poly4d_pieces()
        if len(pieces) > MAX_TRAJECTORY_PIECES:
            raise ValueError(f"round trip needs {len(pieces)} pieces > {MAX_TRAJECTORY_PIECES}")
        return pieces
