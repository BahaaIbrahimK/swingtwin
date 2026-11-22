"""Reference trajectories, as generated on board by the Crazyflie high-level commander.

``go_to`` from rest plans one 7th-degree polynomial per axis with zero velocity, acceleration
and jerk at both ends (the "7th order, no jerk" plan). In normalised time tau = t / T:

    s(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7

so the position is p0 + (p1 - p0) s(tau). The peak acceleration is about 7.51 D / T^2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smoothstep7(tau):
    """Normalised position, velocity, acceleration and jerk (derivatives w.r.t. tau)."""
    tau = np.clip(tau, 0.0, 1.0)
    s = tau**4 * (35 - 84 * tau + 70 * tau**2 - 20 * tau**3)
    ds = 140 * tau**3 * (1 - tau) ** 3
    dds = 420 * tau**2 * (1 - tau) ** 2 * (1 - 2 * tau)
    ddds = 840 * tau * (1 - tau) * (1 - 5 * tau + 5 * tau**2)
    return s, ds, dds, ddds


@dataclass(frozen=True)
class RestToRest:
    """Straight-line rest-to-rest move from ``start`` to ``goal`` in ``duration`` seconds,
    starting at time ``t0``. Evaluates to position, velocity and acceleration (world frame)."""

    start: np.ndarray
    goal: np.ndarray
    duration: float
    t0: float = 0.0

    def __post_init__(self):
        if self.duration <= 0:
            raise ValueError("duration must be positive")
        object.__setattr__(self, "start", np.asarray(self.start, dtype=float))
        object.__setattr__(self, "goal", np.asarray(self.goal, dtype=float))

    def __call__(self, t: float):
        T = self.duration
        s, ds, dds, _ = smoothstep7((t - self.t0) / T)
        d = self.goal - self.start
        return self.start + d * s, d * ds / T, d * dds / T**2

    @property
    def end_time(self) -> float:
        return self.t0 + self.duration

    @property
    def peak_acceleration(self) -> float:
        """Exact peak |acceleration| along the path, m/s^2."""
        # d/dtau [tau^2 (1-tau)^2 (1-2 tau)] = 0  <=>  tau (1 - tau) = 1/5
        tau_star = 0.5 - np.sqrt(5.0) / 10.0
        _, _, dds, _ = smoothstep7(tau_star)
        return float(abs(dds) * np.linalg.norm(self.goal - self.start) / self.duration**2)


@dataclass(frozen=True)
class Hold:
    """Constant set-point (hover in place)."""

    position: np.ndarray

    def __call__(self, t: float):
        p = np.asarray(self.position, dtype=float)
        return p, np.zeros(3), np.zeros(3)
