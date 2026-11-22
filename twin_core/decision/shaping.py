"""Which swing mode an input shaper is designed for: three ways to get (omega_n, zeta).

* ``free_support``: the twin's identified payload in the textbook formula of proposal Eq. (freq),
  omega_n = sqrt(g (1 + mu) / L) with mu = m_p / m_q, and zeta = b / (2 omega_n) from the
  identified swing damping rate b (SwingModel: theta'' + b theta' + omega^2 theta = ...).
* ``closed_loop``: the twin's *model* at its belief: the closed-loop vehicle (firmware PID
  cascade) with the identified payload hovers with an initial swing, and a damped sinusoid
  fitted to the simulated free swing gives the mode the shaper actually has to cancel. The
  controller adds damping (zeta ~ 0.05-0.2 instead of b / 2 omega ~ 0.01) and, for long
  strings, moves the frequency off the free-support value (by up to ~5 % at L = 0.4 m).
  Limitation: the free swing also contains the coupled position-loop mode, so a one-mode fit
  depends on its window (for 12 g on 0.4 m, zeta 0.16-0.29 and omega +-1.5 % over windows
  starting 0-2 s); the window is fixed at [0.5, 8] s, where the fit residual is smallest.
* ``ruler``: no twin: a ruler-measured string length in sqrt(g / L), undamped. This is the
  "ruler + textbook" design whose error the identification is meant to remove (proposal
  Sec. 2.3: the closed-loop swing is ~12 % faster for 12 g on 0.25 m).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from twin_core.models.params import GRAVITY, ModelConfig
from twin_core.sim.simulator import FlightSimulator

from .api import PayloadBelief
from .simulate import pivot_damping_from_rate

METHODS = ("free_support", "closed_loop", "ruler")
FREE_RESPONSE_S = 8.0  # s of simulated free swing used by the closed-loop fit
FIT_START_S = 0.5  # s, skip the first transient of the position loop
INITIAL_SWING_RAD = math.radians(3.0)


@dataclass(frozen=True)
class ShaperDesign:
    method: str
    omega_n: float  # rad/s
    zeta: float
    note: str = ""

    @property
    def damped_period_s(self) -> float:
        return 2.0 * math.pi / (self.omega_n * math.sqrt(1.0 - self.zeta**2))

    def as_dict(self) -> dict:
        return {"method": self.method, "omega_n_rad_s": self.omega_n, "zeta": self.zeta,
                "damped_period_s": self.damped_period_s, "note": self.note}


def free_support_design(belief: PayloadBelief, vehicle_mass: float) -> ShaperDesign:
    mu = belief.mass / vehicle_mass
    w = math.sqrt(GRAVITY * (1.0 + mu) / belief.length)
    zeta = min(max(belief.damping / (2.0 * w), 0.0), 0.99)
    return ShaperDesign("free_support", w, zeta,
                        f"sqrt(g(1+mu)/L), mu={mu:.3f}, L={belief.length:.4f} m, b={belief.damping:.3f}/s")


def ruler_design(ruler_length: float) -> ShaperDesign:
    return ShaperDesign("ruler", math.sqrt(GRAVITY / ruler_length), 0.0,
                        f"sqrt(g/L), L={ruler_length:.4f} m by ruler, undamped")


def fit_damped_mode(t: np.ndarray, theta: np.ndarray, omega_guess: float):
    """Least-squares fit of A exp(-s t) cos(w t + phi) + c to a free swing; returns
    (omega_n, zeta, rms residual) with omega_n = hypot(w, s), zeta = s / omega_n."""
    from scipy.optimize import least_squares

    t = np.asarray(t, dtype=float) - float(t[0])
    theta = np.asarray(theta, dtype=float)
    amp = float(np.max(np.abs(theta - theta.mean())))
    best = None
    for phase in (0.0, math.pi / 2, math.pi, -math.pi / 2):  # robust start for the phase
        sol = least_squares(lambda p: p[0] * np.exp(-p[1] * t) * np.cos(p[2] * t + p[3]) + p[4]
                            - theta, [amp, 0.3, omega_guess, phase, 0.0],
                            bounds=([0.0, -5.0, 0.2 * omega_guess, -10.0, -1.0],
                                    [10.0, 50.0, 5.0 * omega_guess, 10.0, 1.0]))
        if best is None or sol.cost < best.cost:
            best = sol
    _, s, w, _, _ = best.x
    wn = math.hypot(w, s)
    return wn, s / wn, float(np.sqrt(np.mean(best.fun**2)))


def closed_loop_design(config: ModelConfig, belief: PayloadBelief,
                       free_response_s: float = FREE_RESPONSE_S) -> ShaperDesign:
    """Fit the swing mode of the twin's closed-loop model at the belief mean (noise-free)."""
    payload = replace(config.payload, mass=belief.mass, cable_length=belief.length,
                      pivot_damping=pivot_damping_from_rate(belief.damping, belief.mass,
                                                            belief.length))
    sim = FlightSimulator(config.with_payload(payload))
    sim.reset(position=(0.0, 0.0, 1.0), swing=(INITIAL_SWING_RAD, 0.0))
    res = sim.run(lambda t: ((0.0, 0.0, 1.0), None, None), free_response_s)
    truth = res.truth[res.truth.index >= FIT_START_S]
    w_guess = free_support_design(belief, config.vehicle.mass).omega_n
    wn, zeta, rms = fit_damped_mode(truth.index.to_numpy(), truth["theta_x"].to_numpy(), w_guess)
    return ShaperDesign("closed_loop", wn, min(max(zeta, 0.0), 0.99),
                        f"fitted to the twin's {free_response_s:.0f} s closed-loop free swing at "
                        f"the belief mean (fit rms {math.degrees(rms):.3f} deg)")


def design_shaper(method: str, belief: PayloadBelief | None = None,
                  vehicle_mass: float | None = None, config: ModelConfig | None = None,
                  ruler_length: float | None = None) -> ShaperDesign:
    if method == "free_support":
        return free_support_design(belief, vehicle_mass if vehicle_mass is not None
                                   else config.vehicle.mass)
    if method == "closed_loop":
        return closed_loop_design(config, belief)
    if method == "ruler":
        return ruler_design(ruler_length)
    raise ValueError(f"unknown shaper design method '{method}' (choose from {METHODS})")
