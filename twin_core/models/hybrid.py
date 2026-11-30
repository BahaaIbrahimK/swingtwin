"""Full-flight dynamics: the coupled vehicle + payload with floor contact and a cable that can go
slack. This is what take-off, landing and crashes need; in taut airborne flight it *is* the
Step 2 model (``CoupledDynamics``), bit for bit.

Modes (``HybridDynamics.mode``):
  * ``taut``  - the exact taut-cable model of ``dynamics.py`` (tension solved from the
                constraint), plus floor-contact forces on the legs and the bead when touching.
  * ``slack`` - vehicle and bead move independently: the bead is a free particle under gravity,
                air drag and floor contact. Used while |bead - hook| < L, e.g. while it rests on
                the floor before take-off, or after the cable loses tension.
  * ``none``  - no payload.

The state vector keeps the 23-slot layout of ``dynamics.py``. In ``slack`` mode the slots of s and
s_dot (13:16, 16:19) hold the bead's world position and velocity instead.

Transitions:
  * taut -> slack when the constraint tension becomes negative (a string cannot push);
  * slack -> taut when the bead reaches the end of the string (|bead - hook| = L, located inside
    the step by interpolation). The string snaps tight: a perfectly inelastic impulse J along the
    cable unit vector u (hook -> bead) cancels the separating relative velocity:

        J = u.(v_p - v_a) / (1/m_p + 1/m_q + c.J_b^-1 c),   c = r_a x (R^T u)
        v_p -= J u / m_p,   v_q += J u / m_q,   w += J J_b^-1 c

    J is internal, so linear and angular momentum are conserved exactly; the kinetic energy drops
    by J^2 (1/m_p + 1/m_q + c.J_b^-1 c) / 2 >= 0 (the jerk dissipates, it never adds energy).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .contact import GroundContact
from .dynamics import N_STATE, OMEGA, P, Q, S, SD, V, W, CoupledDynamics, cross, swing_angles
from .params import GRAVITY, GroundParams, PayloadParams, VehicleParams
from .rotation import quat_from_axis_angle, quat_normalize, quat_to_rotmat

TAUT, SLACK, NO_PAYLOAD = "taut", "slack", "none"
E3 = np.array([0.0, 0.0, 1.0])


class HybridAux(NamedTuple):
    tension: float  # N (0 when slack)
    accel: np.ndarray  # m/s^2, vehicle CoM acceleration, world
    specific_force_body: np.ndarray  # m/s^2, what an ideal accelerometer at the CoM reads
    rotor_thrust: np.ndarray  # N per rotor
    leg_normal: float  # N, total floor normal force on the legs
    bead_normal: float  # N, floor normal force on the bead


class HybridDynamics:
    def __init__(self, vehicle: VehicleParams, payload: PayloadParams | None,
                 ground: GroundParams | None, gravity: float = GRAVITY):
        self.vehicle, self.payload, self.ground, self.g = vehicle, payload, ground, gravity
        self.taut_model = CoupledDynamics(vehicle, payload, gravity)
        self.free_model = CoupledDynamics(vehicle, None, gravity)
        self.contact = GroundContact(ground, vehicle, payload) if ground is not None else None
        self.mode = TAUT if payload is not None else NO_PAYLOAD
        self._r_a = np.array(vehicle.attach_offset, dtype=float)
        self._Jinv = np.linalg.inv(vehicle.inertia_matrix)
        self.retension_events = 0
        self.last_impulse = 0.0  # N s, magnitude of the latest re-tension impulse
        # external force on the bead (N, world frame), held by the caller over a tick: the
        # rotor-wake forcing of SimOptions.payload_turbulence_q (None: no force)
        self.bead_force = None

    # ------------------------------------------------------------------ geometry
    def attach_point(self, x):
        """World position and velocity of the cable attachment (hook)."""
        R = quat_to_rotmat(x[Q])
        return x[P] + R @ self._r_a, x[V] + R @ cross(x[W], self._r_a)

    def payload_position(self, x, mode: str | None = None) -> np.ndarray:
        mode = mode or self.mode
        if mode == TAUT:
            return self.taut_model.payload_position(x)
        if mode == SLACK:
            return x[S].copy()
        raise ValueError("no payload")

    def payload_velocity(self, x, mode: str | None = None) -> np.ndarray:
        mode = mode or self.mode
        if mode == TAUT:
            return self.taut_model.payload_velocity(x)
        if mode == SLACK:
            return x[SD].copy()
        raise ValueError("no payload")

    def cable_vector(self, x) -> np.ndarray:
        """Unit vector hook -> bead (also defined when slack)."""
        if self.mode == TAUT:
            return x[S].copy()
        p_a, _ = self.attach_point(x)
        d = x[S] - p_a
        n = np.linalg.norm(d)
        return d / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])

    def swing(self, x) -> np.ndarray:
        """Cable angles from the downward vertical (toward +x, toward +y), rad."""
        return swing_angles(self.cable_vector(x))

    # ------------------------------------------------------------------ equations of motion
    def derivatives(self, x, rotor_cmd, mode: str | None = None):
        mode = mode or self.mode
        c = self.contact
        if mode == TAUT:
            ext = None
            leg_n = bead_n = 0.0
            if c is not None:
                pz = float(x[2])
                cv = c.vehicle_state(x)  # None unless a leg touches the floor
                qx, qy, qz, qw = x[6], x[7], x[8], x[9]  # bottom row of R, for the hook height
                rax, ray, raz = self._r_a
                p_pz = pz + 2.0 * (qx * qz - qw * qy) * rax + 2.0 * (qy * qz + qw * qx) * ray \
                    + (1.0 - 2.0 * (qx * qx + qy * qy)) * raz + self.payload.cable_length * x[15]
                cb = None
                if p_pz - c.bead_radius <= c.p.floor_z:
                    cb = c.bead(self.taut_model.payload_position(x),
                                self.taut_model.payload_velocity(x))
                bf = self.bead_force
                if bf is not None:
                    cb = tuple(bf) if cb is None else tuple(float(a) + float(b)
                                                             for a, b in zip(cb, bf))
                if cv is not None or cb is not None:
                    ext = (cv[0] if cv else None, cv[1] if cv else None, cb)
                    leg_n = cv[2] if cv else 0.0
                    bead_n = float(cb[2]) if cb is not None else 0.0
            elif self.bead_force is not None:
                ext = (None, None, tuple(self.bead_force))
            xdot, aux = self.taut_model.derivatives(x, rotor_cmd, ext)
            return xdot, HybridAux(aux.tension, aux.accel, aux.specific_force_body,
                                   aux.rotor_thrust, leg_n, bead_n)

        # vehicle without cable force (slack or no payload)
        ext = None
        leg_n = bead_n = 0.0
        if c is not None:
            cv = c.vehicle_state(x)
            if cv is not None:
                ext = (cv[0], cv[1], None)
                leg_n = cv[2]
        xdot, aux = self.free_model.derivatives(x, rotor_cmd, ext)
        if mode == SLACK:
            pay = self.payload
            bx, by, bz, ux, uy, uz = x[13:19].tolist()  # bead position, velocity
            k = -pay.drag_coeff * (ux * ux + uy * uy + uz * uz) ** 0.5
            fx, fy, fz = k * ux, k * uy, k * uz
            if self.bead_force is not None:
                fx, fy, fz = fx + self.bead_force[0], fy + self.bead_force[1], fz + self.bead_force[2]
            if c is not None and bz - c.bead_radius <= c.p.floor_z:
                cb = c.bead((bx, by, bz), (ux, uy, uz))
                if cb is not None:
                    fx, fy, fz = fx + cb[0], fy + cb[1], fz + cb[2]
                    bead_n = cb[2]
            xdot[13:19] = (ux, uy, uz, fx / pay.mass, fy / pay.mass, fz / pay.mass - self.g)
        return xdot, HybridAux(0.0, aux.accel, aux.specific_force_body, aux.rotor_thrust,
                               leg_n, bead_n)

    def _project(self, x, mode):
        return self.taut_model.project(x) if mode == TAUT else self.free_model.project(x)

    def _rk4(self, x, rotor_cmd, dt, mode, k1=None):
        if k1 is None:
            k1, _ = self.derivatives(x, rotor_cmd, mode)
        k2, _ = self.derivatives(x + 0.5 * dt * k1, rotor_cmd, mode)
        k3, _ = self.derivatives(x + 0.5 * dt * k2, rotor_cmd, mode)
        k4, _ = self.derivatives(x + dt * k3, rotor_cmd, mode)
        x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self._project(x_next, mode)

    def step(self, x, rotor_cmd, dt):
        """One RK4 step with mode switching. Returns (x_next, aux at the start of the step)."""
        k1, aux = self.derivatives(x, rotor_cmd)
        if self.mode == TAUT and aux.tension < 0.0:
            x = self.to_slack(x)
            k1, aux = self.derivatives(x, rotor_cmd)
        if self.mode != SLACK:
            return self._rk4(x, rotor_cmd, dt, self.mode, k1), aux
        x_next = self._rk4(x, rotor_cmd, dt, SLACK, k1)
        L = self.payload.cable_length
        d1 = self._distance(x_next)
        if d1 < L:
            return x_next, aux
        # the string reaches full length inside this step: locate the instant, snap, continue
        d0 = self._distance(x)
        frac = min(max((L - d0) / (d1 - d0), 0.0), 1.0) if d1 > d0 else 1.0
        x_mid = self._rk4(x, rotor_cmd, frac * dt, SLACK) if frac > 0.0 else x
        x_mid = self.to_taut(x_mid)  # stays slack if the bead is not moving away
        rest = (1.0 - frac) * dt
        return (self._rk4(x_mid, rotor_cmd, rest, self.mode) if rest > 0.0 else x_mid), aux

    def _distance(self, x) -> float:
        p_a, _ = self.attach_point(x)
        return float(np.linalg.norm(x[S] - p_a))

    # ------------------------------------------------------------------ mode transitions
    def to_slack(self, x) -> np.ndarray:
        """Switch to the free-bead representation (no change of the physical state)."""
        if self.mode != TAUT:
            return x
        out = x.copy()
        out[S] = self.taut_model.payload_position(x)
        out[SD] = self.taut_model.payload_velocity(x)
        self.mode = SLACK
        return out

    def to_taut(self, x) -> np.ndarray:
        """Bead at the end of the string: put it exactly on the sphere |bead - hook| = L, apply
        the inelastic impulse if it is moving away from the hook, switch to the taut model.

        A bead moving toward the hook is not caught by the string: the state is returned
        unchanged and the mode stays slack."""
        if self.mode != SLACK:
            return x
        L, m_p, m_q = self.payload.cable_length, self.payload.mass, self.vehicle.mass
        out = x.copy()
        R = quat_to_rotmat(out[Q])
        p_a = out[P] + R @ self._r_a
        d = out[S] - p_a
        n = np.linalg.norm(d)
        u = d / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])
        v_a = out[V] + R @ cross(out[W], self._r_a)
        v_p = out[SD].copy()
        v_sep = float(np.dot(u, v_p - v_a))
        if v_sep < 0.0:
            self.last_impulse = 0.0
            return x
        impulse = 0.0
        if v_sep > 0.0:
            c = cross(self._r_a, R.T @ u)
            jc = self._Jinv @ c
            impulse = v_sep / (1.0 / m_p + 1.0 / m_q + float(np.dot(c, jc)))
            v_p = v_p - (impulse / m_p) * u
            out[V] = out[V] + (impulse / m_q) * u
            out[W] = out[W] + impulse * jc
            v_a = out[V] + R @ cross(out[W], self._r_a)
        s_dot = (v_p - v_a) / L
        out[S] = u
        out[SD] = s_dot - np.dot(s_dot, u) * u  # zero after the impulse up to round-off
        self.mode = TAUT
        self.retension_events += 1
        self.last_impulse = impulse
        return out

    # ------------------------------------------------------------------ invariants (tests, UI)
    def energy(self, x) -> float:
        """Mechanical energy of vehicle + bead (rotors and contact springs excluded)."""
        m_q = self.vehicle.mass
        e = 0.5 * m_q * x[V] @ x[V] + 0.5 * x[W] @ self.vehicle.inertia_matrix @ x[W] \
            + m_q * self.g * x[P][2]
        if self.payload is not None:
            v_p, p_p = self.payload_velocity(x), self.payload_position(x)
            e += 0.5 * self.payload.mass * v_p @ v_p + self.payload.mass * self.g * p_p[2]
        return float(e)

    def momentum(self, x) -> np.ndarray:
        p = self.vehicle.mass * x[V]
        if self.payload is not None:
            p = p + self.payload.mass * self.payload_velocity(x)
        return p

    def angular_momentum(self, x) -> np.ndarray:
        """About the world origin."""
        R = quat_to_rotmat(x[Q])
        h = self.vehicle.mass * np.cross(x[P], x[V]) + R @ (self.vehicle.inertia_matrix @ x[W])
        if self.payload is not None:
            h = h + self.payload.mass * np.cross(self.payload_position(x),
                                                 self.payload_velocity(x))
        return h

    # ------------------------------------------------------------------ initial states
    def rest_on_ground(self, xy=(0.0, 0.0), yaw: float = 0.0,
                       bead_offset=(-0.04, 0.0)) -> np.ndarray:
        """Vehicle level and at rest on its legs, motors stopped; the bead (if any) lying on the
        floor at ``bead_offset`` (m, world x/y) from the point below the hook, string slack."""
        if self.contact is None:
            raise ValueError("resting on the ground needs ground contact parameters")
        c = self.contact
        x = np.zeros(N_STATE)
        x[Q] = quat_from_axis_angle([0.0, 0.0, 1.0], yaw)
        x[P] = (xy[0], xy[1], c.p.floor_z + self.ground.leg_height
                - c.static_sink(self.vehicle.mass, self.g))
        x[OMEGA] = 0.0
        if self.payload is None:
            self.mode = NO_PAYLOAD
            x[S] = (0.0, 0.0, -1.0)
            return x
        p_a, _ = self.attach_point(x)
        r = self.payload.radius
        z_b = c.p.floor_z + r - c.bead_static_sink(self.payload.mass, self.g)
        off = np.array(bead_offset, dtype=float)
        reach = np.sqrt(max(self.payload.cable_length**2 - (p_a[2] - z_b) ** 2, 0.0))
        if np.linalg.norm(off) > 0.95 * reach:  # keep the string slack
            off = off / np.linalg.norm(off) * 0.95 * reach
        x[S] = (p_a[0] + off[0], p_a[1] + off[1], z_b)
        x[SD] = 0.0
        self.mode = SLACK
        return x

    def hover_state(self, position=(0.0, 0.0, 1.0), swing=(0.0, 0.0),
                    swing_rate=(0.0, 0.0)) -> np.ndarray:
        """Steady hover with a taut cable (the Step 2 initial state)."""
        x = self.taut_model.initial_state(position=position, swing=swing, swing_rate=swing_rate)
        self.mode = TAUT if self.payload is not None else NO_PAYLOAD
        return x


def yaw_quaternion(yaw: float) -> np.ndarray:
    return quat_normalize(quat_from_axis_angle([0.0, 0.0, 1.0], yaw))
