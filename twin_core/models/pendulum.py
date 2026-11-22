"""Discipline 2 on its own: the cable pendulum driven by the motion of its attachment point.

Interface with discipline 1 (flight dynamics), as in the proposal:
    in:  pivot (hook) acceleration a_a(t), world frame
    out: force of the cable on the vehicle,  F = T s - F_damp

Two forms:
* ``PivotPendulum``: the full nonlinear 3-D pendulum, for partitioned (co-)simulation. With the
  pivot acceleration taken from the monolithic model, it must reproduce the same swing.
* ``SwingModel``: the small-angle, per-axis linear model used for identification. Writing
  the pivot acceleration through the vehicle's own force balance (thrust tilt + cable + drag)
  turns the measured *tilt* into the input and the measured *specific force* into the output:

      theta'' = -wf^2 * (theta + tilt) - b * theta' + (D / (m_q L)) * v,   wf^2 = g (1 + mu) / L
      y       =  mu g (theta + tilt) - (D / m_q) * v + bias          (y = acc.x or acc.y, m/s^2)

  with mu = m_p / m_q, b the swing damping rate (1/s), D the body drag (kg/s), v the velocity.
  Derivation (small angles, a_z ~ 0): the thrust carries vehicle *and* payload,
  f = (m_q + m_p) g, so the vehicle's horizontal acceleration is
  a = (1 + mu) g tilt + mu g theta - (D / m_q) v, and the moving-pivot pendulum
  L theta'' = -g theta - a - b L theta' gives the equation above. Check: a constant tilt makes the
  payload trail at theta = -tilt (cable along the thrust axis) and y = 0 apart from drag.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .params import GRAVITY

E3 = np.array([0.0, 0.0, 1.0])


class PivotPendulum:
    """Point mass on a taut cable whose top point moves with a prescribed acceleration."""

    def __init__(self, mass: float, length: float, pivot_damping: float = 0.0,
                 drag_coeff: float = 0.0, gravity: float = GRAVITY):
        self.m, self.L, self.c, self.k, self.g = mass, length, pivot_damping, drag_coeff, gravity

    def derivatives(self, state: np.ndarray, a_pivot: np.ndarray, v_pivot: np.ndarray):
        """state = [s (3), s_dot (3)]. Returns (state_dot, tension, force_on_pivot)."""
        s, sd = state[:3], state[3:]
        L, m = self.L, self.m
        v_rel = L * sd
        f_damp = -(self.c / L**2) * v_rel
        v_p = v_pivot + v_rel
        f_aero = -self.k * np.linalg.norm(v_p) * v_p
        # payload: m a_p = -m g e3 - T s + f_damp + f_aero; constraint s.(a_p - a_a) = -L|sd|^2
        tension = m * (np.dot(s, -self.g * E3 - a_pivot) + L * np.dot(sd, sd)) \
            + np.dot(s, f_damp + f_aero)
        a_p = -self.g * E3 + (-tension * s + f_damp + f_aero) / m
        sdd = (a_p - a_pivot) / L
        return np.concatenate([sd, sdd]), tension, tension * s - f_damp

    def project(self, state: np.ndarray) -> np.ndarray:
        s = state[:3] / np.linalg.norm(state[:3])
        sd = state[3:] - np.dot(s, state[3:]) * s
        return np.concatenate([s, sd])


@dataclass(frozen=True)
class SwingModel:
    length: float  # m, effective cable length
    damping: float  # 1/s, swing damping rate b
    mass_ratio: float  # mu = m_p / m_q
    drag_over_mass: float = 0.0  # D / m_q, 1/s
    gravity: float = GRAVITY

    @property
    def natural_frequency(self) -> float:
        return float(np.sqrt(self.gravity * (1.0 + self.mass_ratio) / self.length))

    def state_space(self):
        """Continuous (A, B, C, D) with state [theta, theta_dot], inputs [tilt, v, 1], output y.

        The third input is a constant 1, so the output bias can be put in D by the caller."""
        g, L, mu, dm, b = self.gravity, self.length, self.mass_ratio, self.drag_over_mass, self.damping
        wf2 = g * (1.0 + mu) / L
        A = np.array([[0.0, 1.0], [-wf2, -b]])
        B = np.array([[0.0, 0.0, 0.0], [-wf2, dm / L, 0.0]])
        C = np.array([[mu * g, 0.0]])
        D = np.array([[mu * g, -dm, 0.0]])
        return A, B, C, D


def discretize(A: np.ndarray, B: np.ndarray, dt: float):
    """Zero-order-hold discretisation via the augmented matrix exponential."""
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]
