"""Held-out (route, belief) scenarios for validating the surrogate forecaster against exact
simulation. None of them is part of the training design; they mimic what the decision layer asks:
a belief from identification and a candidate route whose shaper is designed from that belief.

Shapers are designed the way a decision layer would: omega_n = sqrt(g (1 + m/m_q) / L) and
zeta = b / (2 omega_n) at the belief mean, so the per-sample design error r comes from the belief.
"""

from __future__ import annotations

import math

from twin_core.decision.routes import RouteSpec

from .domain import omega_true

VEHICLE_MASS = 0.047  # kg, configs/cf21bl_swingtwin.yaml (checked by the tests)


def designed_route(distance: float, duration: float, shaper: str, belief: dict,
                   start=(0.0, 0.0, 1.0)) -> RouteSpec:
    goal = (start[0] + distance, start[1], start[2])
    if shaper == "none":
        return RouteSpec(start, goal, duration)
    w = float(omega_true(belief["mass"], belief["length"], VEHICLE_MASS))
    return RouteSpec(start, goal, duration, shaper=shaper, omega_n=w,
                     zeta=belief.get("damping", 0.0) / (2.0 * w))


# beliefs as PayloadBelief keyword arguments (SI units)
NOMINAL = dict(mass=0.012, mass_std=0.0003, length=0.25, length_std=0.007,
               damping=0.13, damping_std=0.035)
UNCERTAIN = dict(mass=0.010, mass_std=0.0015, length=0.30, length_std=0.035,
                 damping=0.20, damping_std=0.10)
LIGHT_SHORT = dict(mass=0.006, mass_std=0.0005, length=0.18, length_std=0.01,
                   damping=0.05, damping_std=0.04)
HEAVY_LONG = dict(mass=0.014, mass_std=0.0004, length=0.37, length_std=0.012,
                  damping=0.30, damping_std=0.05)
EDGE = dict(mass=0.0145, mass_std=0.0010, length=0.25, length_std=0.01,
            damping=0.10, damping_std=0.05)  # part of the mass samples fall outside [5, 15] g


def validation_scenarios() -> list[dict]:
    """name, belief, route, seed (+ optional direction_rad, noise)."""
    sc = [
        ("nominal_plain", NOMINAL, 1.0, 1.5, "none", {}),
        ("nominal_zv", NOMINAL, 1.0, 1.5, "zv", {}),
        ("nominal_zvd", NOMINAL, 1.0, 1.5, "zvd", {}),
        ("uncertain_zv", UNCERTAIN, 1.2, 2.0, "zv", {}),
        ("uncertain_plain", UNCERTAIN, 0.6, 2.6, "none", {}),
        ("light_fast_plain", LIGHT_SHORT, 0.8, 1.2, "none", {}),
        ("heavy_long_zvd", HEAVY_LONG, 1.4, 3.0, "zvd", {}),
        ("edge_zv", EDGE, 0.9, 1.8, "zv", {}),
        ("nominal_plain_y", NOMINAL, 1.0, 1.5, "none", {"direction_rad": math.pi / 2}),
        ("nominal_zv_diag", NOMINAL, 1.0, 1.5, "zv", {"direction_rad": math.pi / 4}),
        ("nominal_plain_noisy", NOMINAL, 1.0, 1.5, "none", {"noise": "assumed_inflight"}),
        ("nominal_zvd_noisy", NOMINAL, 1.0, 1.5, "zvd", {"noise": "assumed_inflight"}),
        ("uncertain_zv_noisy", UNCERTAIN, 1.2, 2.0, "zv", {"noise": "assumed_inflight"}),
    ]
    out = []
    for k, (name, belief, dist, dur, shaper, extra) in enumerate(sc):
        out.append({"name": name, "belief": belief,
                    "route": designed_route(dist, dur, shaper, belief),
                    "seed": 90_000 + 1000 * k, **extra})
    return out
