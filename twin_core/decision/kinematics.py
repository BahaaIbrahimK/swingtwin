"""Vectorised route kinematics.

``RouteSpec.peak_acceleration()`` (shared contract) evaluates the reference 4001 times in a
Python loop (~0.3 s per call); the decision layer calls it for every candidate, so this module
computes the same samples with numpy. ``tests/test_decision_forecast.py`` checks the two agree.
"""

from __future__ import annotations

import numpy as np

from twin_core.models.trajectory import smoothstep7

from .routes import RouteSpec


def peak_acceleration(route: RouteSpec, samples: int = 4001) -> float:
    """Max |commanded acceleration| over the same grid as ``RouteSpec.peak_acceleration``."""
    legs = getattr(route, "legs", None)
    if legs is not None:  # round trip: the legs never overlap, the hold has no acceleration
        return max(peak_acceleration(leg, samples) for leg in legs)
    ts = np.linspace(0.0, route.total_duration, samples)
    d = np.subtract(route.goal, route.start)
    T = route.duration
    acc = np.zeros((samples, 3))
    for ti, amp in route.impulses:
        _, _, dds, _ = smoothstep7((ts - ti) / T)
        acc += amp * np.outer(dds, d) / T**2
    return float(np.max(np.linalg.norm(acc, axis=1)))
