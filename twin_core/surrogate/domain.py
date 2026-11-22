"""The surrogate's input and output space, and the map between it and the decision contract.

One surrogate per shaper (``none``, ``zv``, ``zvd``). Inputs, in physical units:

=================  ==============  =====================================================
name               range           meaning
=================  ==============  =====================================================
mass_kg            [0.005, 0.015]  payload mass m_p
length_m           [0.15, 0.40]    effective cable length L (the twin identifies L_eff)
damping_per_s      [0.0, 0.5]      swing damping rate b of the twin's SwingModel
distance_m         [0.3, 1.5]      horizontal move distance D (direction not an input)
move_time_s        [1.0, 3.5]      duration T_m of the underlying go_to move
freq_ratio         [0.8, 1.2]      r = omega_design / omega_true  (shaped routes only)
design_zeta        [0.0, 0.06]     damping ratio the shaper was designed for (shaped only)
=================  ==============  =====================================================

omega_true = sqrt(g (1 + m_p/m_q) / L) is the free-support swing frequency of the payload under
a hovering drone of mass m_q (the thrust carries the payload too, hence 1 + mu). It is the
frequency a shaper designed from a perfect twin would use, so r measures the design error.

Outputs (noise-free, from ``decision.simulate.simulate_outcome``): ``peak_swing_deg`` and
``delivery_time_s``. Direction is not an input: a horizontal move of distance D in any direction
is mapped to the planar x move the data were generated with (the X-frame Crazyflie is nearly
symmetric in x and y; checked in the validation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from twin_core.decision.routes import SHAPERS, RouteSpec
from twin_core.models.params import GRAVITY

PLAIN_INPUTS = ("mass_kg", "length_m", "damping_per_s", "distance_m", "move_time_s")
SHAPED_INPUTS = PLAIN_INPUTS + ("freq_ratio", "design_zeta")
OUTPUTS = ("peak_swing_deg", "delivery_time_s")

BOUNDS = {
    "mass_kg": (0.005, 0.015),
    "length_m": (0.15, 0.40),
    "damping_per_s": (0.0, 0.5),
    "distance_m": (0.3, 1.5),
    "move_time_s": (1.0, 3.5),
    "freq_ratio": (0.8, 1.2),
    "design_zeta": (0.0, 0.06),
}
LABELS = {
    "mass_kg": "payload mass $m_p$ (kg)",
    "length_m": "cable length $L$ (m)",
    "damping_per_s": "damping rate $b$ (1/s)",
    "distance_m": "move distance $D$ (m)",
    "move_time_s": "move time $T_m$ (s)",
    "freq_ratio": r"frequency ratio $r=\omega_d/\omega$",
    "design_zeta": r"design damping $\zeta_d$",
}
START = (0.0, 0.0, 1.0)  # where the generated routes start (translation invariant in x, y)
VERTICAL_TOL_M = 0.01  # routes with a larger height change are outside the (planar) domain


def input_names(shaper: str) -> tuple[str, ...]:
    if shaper not in SHAPERS:
        raise ValueError(f"unknown shaper '{shaper}' (choose from {SHAPERS})")
    return PLAIN_INPUTS if shaper == "none" else SHAPED_INPUTS


def bounds(shaper: str) -> tuple[np.ndarray, np.ndarray]:
    names = input_names(shaper)
    lo = np.array([BOUNDS[n][0] for n in names])
    hi = np.array([BOUNDS[n][1] for n in names])
    return lo, hi


def omega_true(mass, length, vehicle_mass: float):
    """Free-support swing frequency sqrt(g (1 + m_p/m_q) / L), rad/s (array-friendly)."""
    return np.sqrt(GRAVITY * (1.0 + np.asarray(mass) / vehicle_mass) / np.asarray(length))


def route_from_inputs(shaper: str, x, vehicle_mass: float, start=START) -> RouteSpec:
    """The planar route (along +x) that one input vector describes."""
    names = input_names(shaper)
    v = dict(zip(names, np.asarray(x, dtype=float)))
    goal = (start[0] + v["distance_m"], start[1], start[2])
    if shaper == "none":
        return RouteSpec(start, goal, v["move_time_s"])
    w = float(omega_true(v["mass_kg"], v["length_m"], vehicle_mass))
    return RouteSpec(start, goal, v["move_time_s"], shaper=shaper,
                     omega_n=v["freq_ratio"] * w, zeta=v["design_zeta"])


@dataclass(frozen=True)
class RouteGeometry:
    distance: float  # horizontal, m
    vertical: float  # |dz|, m
    direction_rad: float  # heading of the move in the x-y plane


def route_geometry(route: RouteSpec) -> RouteGeometry:
    d = np.subtract(route.goal, route.start)
    return RouteGeometry(float(math.hypot(d[0], d[1])), float(abs(d[2])),
                         float(math.atan2(d[1], d[0])))


def inputs_from_route(route: RouteSpec, samples: np.ndarray, vehicle_mass: float) -> np.ndarray:
    """Input matrix (n x d) for one route and n payload samples (mass, length, damping)."""
    samples = np.atleast_2d(np.asarray(samples, dtype=float))
    m, L, b = samples[:, 0], samples[:, 1], samples[:, 2]
    geo = route_geometry(route)
    n = len(samples)
    cols = [m, L, b, np.full(n, geo.distance), np.full(n, route.duration)]
    if route.shaper != "none":
        cols += [route.omega_n / omega_true(m, L, vehicle_mass), np.full(n, route.zeta)]
    return np.column_stack(cols)


def in_domain(X: np.ndarray, shaper: str, rel_tol: float = 1e-9) -> np.ndarray:
    """Boolean mask: rows of X inside the training box (with a tiny relative tolerance)."""
    lo, hi = bounds(shaper)
    pad = rel_tol * (hi - lo)
    X = np.atleast_2d(X)
    return np.all((X >= lo - pad) & (X <= hi + pad), axis=1)


def outside_by(X: np.ndarray, shaper: str) -> np.ndarray:
    """How far each row lies outside the box, as a fraction of the box width (0 = inside)."""
    lo, hi = bounds(shaper)
    w = hi - lo
    X = np.atleast_2d(X)
    return np.max(np.maximum(np.maximum(lo - X, X - hi), 0.0) / w, axis=1)
