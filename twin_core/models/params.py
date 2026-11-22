"""Physical parameters of the vehicle and the payload.

Values are never hard-coded here. They are loaded from ``configs/*.yaml`` files that cite their
source (firmware file, paper table, or our own measurement), so a calibrated drone is just
another config file. All quantities are SI.

Rotor thrust and yaw drag torque are cubic polynomials in the normalised rotor speed
x = Omega / omega_ref, the form identified for the Crazyflie 2.1 Brushless (arXiv 2603.05944,
Eqs. 9-10):  f(x) = c1 x + c2 x^2 + c3 x^3.  A pure k_f Omega^2 law is the special case
c = (0, k_f omega_ref^2, 0).

Low-speed extension (``thrust_low_speed = "quadratic_tangent"``): the paper's cubic has c1 < 0,
so it is negative below ~2,200 rpm, an artefact of fitting the flight range. Below the point x*
where a pure quadratic through the origin is tangent to the cubic (x* = sqrt(c1/c3)), thrust is
taken as f(x*) (x/x*)^2 (fixed-pitch propeller, T ~ Omega^2). The curve is C1 at x*, identical
to the cubic above it, and only matters near idle (x* is ~12,000 rpm for the Brushless; hover
is ~16,000-18,000 rpm). It makes the armed idle speed fall inside the firmware's arming RPM
window, which the unmodified cubic does not (docs/hl_commander_facts.md, section S4).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml

GRAVITY = 9.81  # m/s^2, the value the Crazyflie firmware uses (GRAVITY_MAGNITUDE)


@dataclass(frozen=True)
class RotorLayout:
    """Rotor positions in the body frame and the sign of each rotor's reaction torque.

    ``positions[i]`` is (x, y) of rotor i in metres (body x forward, y left).
    ``yaw_sign[i]`` is the sign of the body z-torque produced by rotor i's drag torque
    (-1 for a rotor spinning counter-clockwise seen from above, +1 for clockwise).
    """

    positions: tuple[tuple[float, float], ...]
    yaw_sign: tuple[int, ...]

    def __post_init__(self):
        if len(self.positions) != 4 or len(self.yaw_sign) != 4:
            raise ValueError("a quadrotor layout needs exactly 4 rotors")
        if sorted(self.yaw_sign) != [-1, -1, 1, 1]:
            raise ValueError("two rotors must spin each way")

    @classmethod
    def x_config(cls, arm_length: float, order: tuple[str, ...], yaw_sign: tuple[int, ...]):
        """X configuration with rotors on the diagonals, ``arm_length`` from the centre.

        ``order`` names the quadrant of each rotor in motor-index order, e.g.
        ("front_right", "back_right", "back_left", "front_left") for M1..M4.
        """
        a = arm_length / np.sqrt(2.0)
        quadrant = {
            "front_right": (a, -a),
            "back_right": (-a, -a),
            "back_left": (-a, a),
            "front_left": (a, a),
        }
        return cls(tuple(quadrant[name] for name in order), tuple(yaw_sign))


def _cubic(coeffs, x):
    c1, c2, c3 = coeffs
    return x * (c1 + x * (c2 + x * c3))


@dataclass(frozen=True)
class VehicleParams:
    mass: float  # kg, flying vehicle without payload (battery, decks, hook included)
    inertia: tuple[float, float, float]  # kg m^2, principal moments Ixx, Iyy, Izz
    layout: RotorLayout
    omega_ref: float  # rad/s, normalisation of the rotor-speed polynomials
    thrust_coeffs: tuple[float, float, float]  # N, per rotor, in x = Omega / omega_ref
    torque_coeffs: tuple[float, float, float]  # N m, per rotor yaw drag torque, same x
    motor_time_constant: float  # s, first-order rotor-speed lag
    max_rotor_speed: float  # rad/s
    attach_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m, body frame, from CoM
    body_drag: tuple[float, float, float] = (0.0, 0.0, 0.0)  # kg/s, linear drag in body axes
    rotor_inertia: float = 0.0  # kg m^2, motor + propeller (spin-up yaw reaction)
    thrust_low_speed: str = "cubic"  # "cubic" or "quadratic_tangent" (see module docstring)

    def __post_init__(self):
        if self.mass <= 0 or min(self.inertia) <= 0:
            raise ValueError("mass and inertia must be positive")
        if self.omega_ref <= 0 or self.motor_time_constant <= 0 or self.max_rotor_speed <= 0:
            raise ValueError("rotor parameters must be positive")
        if self.thrust_low_speed not in ("cubic", "quadratic_tangent"):
            raise ValueError("thrust_low_speed must be 'cubic' or 'quadratic_tangent'")
        if self.rotor_thrust(self.max_rotor_speed) <= 0:
            raise ValueError("thrust curve must be positive at the maximum rotor speed")

    @property
    def inertia_matrix(self) -> np.ndarray:
        return np.diag(self.inertia)

    @cached_property
    def low_speed_branch(self) -> tuple[float, float] | None:
        """(x*, f(x*)) of the quadratic low-speed branch, or None when the cubic is used as is.

        x* solves f'(x) = 2 f(x) / x (tangency of f(x*) (x/x*)^2 with the cubic): c1 = c3 x^2.
        """
        if self.thrust_low_speed == "cubic":
            return None
        c1, _, c3 = self.thrust_coeffs
        if c3 == 0.0 or c1 / c3 <= 0.0:
            return None  # e.g. a pure quadratic: already physical at low speed
        x_star = float(np.sqrt(c1 / c3))
        return x_star, float(_cubic(self.thrust_coeffs, x_star))

    def rotor_thrust(self, omega):
        """Thrust of one rotor (N) at rotor speed ``omega`` (rad/s); never negative."""
        x = np.asarray(omega) / self.omega_ref
        low = self.low_speed_branch
        if low is None:
            return np.maximum(_cubic(self.thrust_coeffs, x), 0.0)
        x_star, f_star = low
        return np.maximum(np.where(x < x_star, f_star * (x / x_star) ** 2,
                                   _cubic(self.thrust_coeffs, x)), 0.0)

    def rotor_thrust_scalar(self, omega: float) -> float:
        """``rotor_thrust`` for one float (same arithmetic, no numpy overhead)."""
        x = omega / self.omega_ref
        low = self.low_speed_branch
        if low is not None and x < low[0]:
            f = low[1] * (x / low[0]) ** 2
        else:
            c1, c2, c3 = self.thrust_coeffs
            f = x * (c1 + x * (c2 + x * c3))
        return f if f > 0.0 else 0.0

    def rotor_torque_scalar(self, omega: float) -> float:
        x = omega / self.omega_ref
        c1, c2, c3 = self.torque_coeffs
        t = x * (c1 + x * (c2 + x * c3))
        return t if t > 0.0 else 0.0

    def rotor_torque(self, omega):
        """Yaw drag torque magnitude of one rotor (N m)."""
        return np.maximum(_cubic(self.torque_coeffs, np.asarray(omega) / self.omega_ref), 0.0)

    @cached_property
    def _inverse_table(self) -> tuple[np.ndarray, np.ndarray]:
        """Monotonic (thrust, speed) table of the cubic over its usable speed range."""
        low = self.low_speed_branch
        w0 = 0.0 if low is None else low[0] * self.omega_ref
        omega = np.linspace(w0, self.max_rotor_speed, 20001)
        f = _cubic(self.thrust_coeffs, omega / self.omega_ref)
        bad = np.where((f <= 0.0) | (np.gradient(f) <= 0.0))[0]
        start = 0 if bad.size == 0 else bad[-1] + 1
        if start >= omega.size - 2:
            raise ValueError("thrust curve is not increasing anywhere below max_rotor_speed")
        return f[start:], omega[start:]

    @property
    def max_rotor_thrust(self) -> float:
        return float(self.rotor_thrust(self.max_rotor_speed))

    def rotor_speed_for_thrust(self, thrust):
        """Inverse thrust curve: rotor speed (rad/s) that produces ``thrust`` (N) per rotor.

        Thrust below the curve's usable range maps to 0 rad/s; above the maximum it saturates.
        """
        f_tab, w_tab = self._inverse_table
        thrust = np.asarray(thrust, dtype=float)
        w = np.interp(thrust, f_tab, w_tab, left=w_tab[0], right=w_tab[-1])
        # polish the table guess with Newton steps on the cubic (exact to round-off)
        c1, c2, c3 = self.thrust_coeffs
        inside = (thrust >= f_tab[0]) & (thrust <= f_tab[-1])
        for _ in range(3):
            x = w / self.omega_ref
            residual = _cubic(self.thrust_coeffs, x) - thrust
            slope = (c1 + 2.0 * c2 * x + 3.0 * c3 * x * x) / self.omega_ref
            w = np.where(inside, w - residual / slope, w)
        w = np.where(thrust < f_tab[0], 0.0, w)
        low = self.low_speed_branch
        if low is not None:  # quadratic branch below f(x*): closed-form inverse
            x_star, f_star = low
            w_low = x_star * self.omega_ref * np.sqrt(np.maximum(thrust, 0.0) / f_star)
            w = np.where(thrust < f_star, w_low, w)
        return w if w.ndim else float(w)

    @cached_property
    def _inverse_lists(self):
        f_tab, w_tab = self._inverse_table
        return f_tab.tolist(), w_tab.tolist()

    def rotor_speed_for_thrust_scalar(self, thrust: float) -> float:
        """``rotor_speed_for_thrust`` for one float: same table guess and Newton polish."""
        low = self.low_speed_branch
        if low is not None and thrust < low[1]:
            return low[0] * self.omega_ref * (max(thrust, 0.0) / low[1]) ** 0.5
        f_tab, w_tab = self._inverse_lists
        if thrust < f_tab[0]:
            return 0.0
        if thrust > f_tab[-1]:
            return w_tab[-1]
        j = min(bisect_right(f_tab, thrust), len(f_tab) - 1)
        f0, f1, w0, w1 = f_tab[j - 1], f_tab[j], w_tab[j - 1], w_tab[j]
        w = w0 + (w1 - w0) * (thrust - f0) / (f1 - f0)
        c1, c2, c3 = self.thrust_coeffs
        for _ in range(3):
            x = w / self.omega_ref
            residual = x * (c1 + x * (c2 + x * c3)) - thrust
            slope = (c1 + 2.0 * c2 * x + 3.0 * c3 * x * x) / self.omega_ref
            w = w - residual / slope
        return w

    def hover_rotor_speed(self, total_mass: float) -> float:
        """Equal rotor speed that balances the weight of ``total_mass``."""
        return float(self.rotor_speed_for_thrust(total_mass * GRAVITY / 4.0))


@dataclass(frozen=True)
class PayloadParams:
    mass: float  # kg, point mass at the end of the cable
    cable_length: float  # m, attachment point to payload centre
    pivot_damping: float = 0.0  # N m s, damping torque -c*theta_dot about the attachment point
    drag_coeff: float = 0.0  # kg/m, quadratic aerodynamic drag  F = -drag_coeff * |v| v
    radius: float = 0.0  # m, bead radius (only used for floor contact; the dynamics is a point)

    def __post_init__(self):
        if self.mass <= 0 or self.cable_length <= 0:
            raise ValueError("payload mass and cable length must be positive")
        if self.pivot_damping < 0 or self.drag_coeff < 0 or self.radius < 0:
            raise ValueError("damping, drag and radius must be non-negative")


@dataclass(frozen=True)
class GroundParams:
    """Floor contact of the vehicle legs and of the bead (penalty spring-damper + friction).

    Each leg is a contact point (x, y, -leg_height) in the body frame; by default under the four
    motors. Normal force per point N = max(k*depth - c*depth_rate_down, 0) (no pulling); friction
    is Coulomb regularised over ``friction_v_eps`` (no stick-slip discontinuity for RK4).
    """

    leg_height: float  # m, CoM above the floor when resting on the (unloaded) legs
    stiffness: float  # N/m per leg
    damping: float  # N s/m per leg
    friction: float  # Coulomb coefficient, legs on the floor
    friction_v_eps: float = 0.01  # m/s, regularisation speed of the friction law
    bead_stiffness: float = 3000.0  # N/m
    bead_damping: float = 12.0  # N s/m
    bead_friction: float = 0.4
    leg_xy: tuple[tuple[float, float], ...] | None = None  # m, body frame; None = under motors
    floor_z: float = 0.0  # m, world height of the floor

    def __post_init__(self):
        if self.leg_height <= 0 or self.stiffness <= 0 or self.damping < 0:
            raise ValueError("leg height and stiffness must be positive, damping non-negative")
        if self.friction < 0 or self.bead_friction < 0 or self.friction_v_eps <= 0:
            raise ValueError("friction coefficients must be non-negative, v_eps positive")
        if self.bead_stiffness <= 0 or self.bead_damping < 0:
            raise ValueError("bead contact stiffness must be positive, damping non-negative")


@dataclass(frozen=True)
class ModelConfig:
    vehicle: VehicleParams
    payload: PayloadParams | None
    firmware: dict = field(default_factory=dict)  # controller / power-distribution constants
    sources: dict = field(default_factory=dict)  # parameter -> where the value came from
    ground: GroundParams | None = None  # floor contact (full-flight simulation only)

    def with_payload(self, payload: PayloadParams | None) -> "ModelConfig":
        return replace(self, payload=payload)

    def with_vehicle(self, **changes) -> "ModelConfig":
        return replace(self, vehicle=replace(self.vehicle, **changes))


def load_config(path: str | Path) -> ModelConfig:
    """Load a vehicle (+ optional payload, + firmware constants) config file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    v = data["vehicle"]
    lay = v["layout"]
    layout = RotorLayout.x_config(v["arm_length"], tuple(lay["order"]), tuple(lay["yaw_sign"]))
    vehicle = VehicleParams(
        mass=v["mass"],
        inertia=tuple(v["inertia"]),
        layout=layout,
        omega_ref=v["omega_ref"],
        thrust_coeffs=tuple(v["thrust_coeffs"]),
        torque_coeffs=tuple(v["torque_coeffs"]),
        motor_time_constant=v["motor_time_constant"],
        max_rotor_speed=v["max_rotor_speed"],
        attach_offset=tuple(v.get("attach_offset", (0.0, 0.0, 0.0))),
        body_drag=tuple(v.get("body_drag", (0.0, 0.0, 0.0))),
        rotor_inertia=v.get("rotor_inertia", 0.0),
        thrust_low_speed=v.get("thrust_low_speed", "cubic"),
    )
    payload = PayloadParams(**data["payload"]) if data.get("payload") else None
    ground = None
    if data.get("ground"):
        g = dict(data["ground"])
        if g.get("leg_xy") is not None:
            g["leg_xy"] = tuple(tuple(float(c) for c in xy) for xy in g["leg_xy"])
        ground = GroundParams(**g)
    return ModelConfig(vehicle, payload, data.get("firmware", {}), data.get("sources", {}), ground)
