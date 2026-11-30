"""Coupled dynamics of a quadrotor carrying a point-mass payload on a taut cable.

This is discipline 1 (flight dynamics) and discipline 2 (cable pendulum) of the proposal,
written as one monolithic model in 3-D. The interface between the two disciplines is the cable
tension T acting along the unit cable vector s (attachment point -> payload):

    payload:  m_p a_p = -m_p g e3 - T s + F_damp + F_aero
    vehicle:  m_q a_q =  R f e3 - m_q g e3 + T s - F_damp + F_drag
              J w_dot = tau - w x J w + r_a x R^T (T s - F_damp)
    constraint (taut cable of length L):   s . (a_p - a_a) = -L |s_dot|^2

where a_a is the acceleration of the attachment point r_a (body frame, from the centre of mass).
Every acceleration is affine in T, so the constraint gives T in closed form at every instant.
With r_a = 0 this reduces to the coordinate-free model of Sreenath, Lee & Kumar (CDC 2013).

The model is valid only while T > 0 (taut cable). ``derivatives`` reports T so that callers
can flag slack-cable episodes instead of silently trusting the result.

State vector (length 23), SI units, world frame x forward / y left / z up:
    0:3   p     vehicle centre-of-mass position          m
    3:6   v     vehicle velocity                         m/s
    6:10  q     attitude quaternion (qx, qy, qz, qw), body -> world
    10:13 w     body angular velocity                    rad/s
    13:16 s     unit cable vector, attachment -> payload  (ignored without payload)
    16:19 s_dot rate of change of s                      1/s
    19:23 omega rotor speeds                             rad/s
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .params import GRAVITY, PayloadParams, VehicleParams
from .rotation import IDENTITY_QUAT, quat_derivative, quat_normalize, quat_to_rotmat

N_STATE = 23
P, V, Q, W, S, SD, OMEGA = (
    slice(0, 3),
    slice(3, 6),
    slice(6, 10),
    slice(10, 13),
    slice(13, 16),
    slice(16, 19),
    slice(19, 23),
)
E3 = np.array([0.0, 0.0, 1.0])


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3-vector cross product (np.cross has heavy per-call overhead on tiny arrays)."""
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


class Aux(NamedTuple):
    """Quantities computed alongside the derivatives, needed by sensors and checks."""

    tension: float  # N, cable tension (negative means the taut-cable model is invalid)
    accel: np.ndarray  # m/s^2, vehicle centre-of-mass acceleration, world frame
    specific_force_body: np.ndarray  # m/s^2, what an ideal accelerometer at the CoM reads
    rotor_thrust: np.ndarray  # N, thrust of each rotor


class CoupledDynamics:
    def __init__(self, vehicle: VehicleParams, payload: PayloadParams | None = None,
                 gravity: float = GRAVITY):
        self.vehicle = vehicle
        self.payload = payload
        self.g = gravity
        self._J = vehicle.inertia_matrix
        self._Jinv = np.linalg.inv(self._J)
        pos = np.array(vehicle.layout.positions)
        self._rotor_x = pos[:, 0]
        self._rotor_y = pos[:, 1]
        self._yaw_sign = np.array(vehicle.layout.yaw_sign, dtype=float)
        self._r_a = np.array(vehicle.attach_offset, dtype=float)
        self._drag = np.array(vehicle.body_drag, dtype=float)
        # plain-float copies for the scalar derivatives
        self._rx, self._ry = [float(v) for v in pos[:, 0]], [float(v) for v in pos[:, 1]]
        self._ys = [float(v) for v in vehicle.layout.yaw_sign]
        self._ral = tuple(float(v) for v in vehicle.attach_offset)
        self._dragl = tuple(float(v) for v in vehicle.body_drag)
        self._Jl = tuple(float(v) for v in vehicle.inertia)
        self._mq = float(vehicle.mass)
        self._wmax = float(vehicle.max_rotor_speed)
        self._tau_motor = float(vehicle.motor_time_constant)
        self._jm = float(vehicle.rotor_inertia)
        self._thrust1 = vehicle.rotor_thrust_scalar
        self._torque1 = vehicle.rotor_torque_scalar
        if payload is not None:
            self._L, self._mp = float(payload.cable_length), float(payload.mass)
            self._kd = float(payload.pivot_damping) / float(payload.cable_length) ** 2
            self._cdrag = float(payload.drag_coeff)

    # ------------------------------------------------------------------ geometry helpers
    def payload_position(self, x: np.ndarray) -> np.ndarray:
        R = quat_to_rotmat(x[Q])
        return x[P] + R @ self._r_a + self.payload.cable_length * x[S]

    def payload_velocity(self, x: np.ndarray) -> np.ndarray:
        R = quat_to_rotmat(x[Q])
        return x[V] + R @ cross(x[W], self._r_a) + self.payload.cable_length * x[SD]

    def rotor_forces(self, omega: np.ndarray, omega_dot=None) -> tuple[np.ndarray, np.ndarray]:
        """Per-rotor thrust (N) and the body torque (N m) they produce.

        Yaw torque is the rotor drag torque plus the spin-up reaction J_m * omega_dot
        (arXiv 2603.05944, Eq. 7).
        """
        veh = self.vehicle
        f = veh.rotor_thrust(omega)
        yaw = veh.rotor_torque(omega)
        if omega_dot is not None and veh.rotor_inertia > 0.0:
            yaw = yaw + veh.rotor_inertia * omega_dot
        tau = np.array(
            [
                np.dot(self._rotor_y, f),
                -np.dot(self._rotor_x, f),
                np.dot(self._yaw_sign, yaw),
            ]
        )
        return f, tau

    # ------------------------------------------------------------------ equations of motion
    def derivatives(self, x: np.ndarray, rotor_cmd, ext: tuple | None = None) -> tuple[np.ndarray, Aux]:
        """State derivative and auxiliary outputs.

        ``ext`` = (F_vehicle_world, tau_vehicle_body, F_payload_world) adds external forces such
        as floor contact (any entry may be None).

        Scalar (pure-float) implementation of exactly the equations of ``derivatives_reference``;
        3-vector numpy calls cost ~1 us each, so this is several times faster, which real-time
        simulation needs. ``tests/test_dynamics_fast.py`` checks the two agree to round-off.
        """
        xl = x.tolist()
        px, py, pz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz = xl[0:13]
        # rotation matrix, as rotation.quat_to_rotmat
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        sx_, sy_, sz_ = qw * qx, qw * qy, qw * qz
        r00, r01, r02 = 1.0 - 2.0 * (yy + zz), 2.0 * (xy - sz_), 2.0 * (xz + sy_)
        r10, r11, r12 = 2.0 * (xy + sz_), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - sx_)
        r20, r21, r22 = 2.0 * (xz - sy_), 2.0 * (yz + sx_), 1.0 - 2.0 * (xx + yy)

        # rotors: speed lag, thrust, drag torque (+ spin-up reaction), body torque
        wmax, tm = self._wmax, self._tau_motor
        cmd = rotor_cmd.tolist() if hasattr(rotor_cmd, "tolist") else list(rotor_cmd)
        om = xl[19:23]
        odot = [((wmax if c > wmax else (0.0 if c < 0.0 else c)) - o) / tm
                for c, o in zip(cmd, om)]
        thrust1, torque1 = self._thrust1, self._torque1
        f = [thrust1(o) for o in om]
        yaw = [torque1(o) for o in om]
        if self._jm > 0.0:
            yaw = [t + self._jm * d for t, d in zip(yaw, odot)]
        rx, ry, ys = self._rx, self._ry, self._ys
        tau_x = ry[0] * f[0] + ry[1] * f[1] + ry[2] * f[2] + ry[3] * f[3]
        tau_y = -(rx[0] * f[0] + rx[1] * f[1] + rx[2] * f[2] + rx[3] * f[3])
        tau_z = ys[0] * yaw[0] + ys[1] * yaw[1] + ys[2] * yaw[2] + ys[3] * yaw[3]
        F = f[0] + f[1] + f[2] + f[3]
        tw_x, tw_y, tw_z = r02 * F, r12 * F, r22 * F

        # body drag, world frame: R (-D (R^T v))
        d0, d1, d2 = self._dragl
        bx = -d0 * (r00 * vx + r10 * vy + r20 * vz)
        by = -d1 * (r01 * vx + r11 * vy + r21 * vz)
        bz = -d2 * (r02 * vx + r12 * vy + r22 * vz)
        dw_x = r00 * bx + r01 * by + r02 * bz
        dw_y = r10 * bx + r11 * by + r12 * bz
        dw_z = r20 * bx + r21 * by + r22 * bz
        jx, jy, jz = self._Jl
        hx, hy, hz = jx * wx, jy * wy, jz * wz
        gx, gy, gz = wy * hz - wz * hy, wz * hx - wx * hz, wx * hy - wy * hx  # w x J w
        f_p_ext = None
        if ext is not None:
            f_q_ext, tau_ext, f_p_ext = ext
            if f_q_ext is not None:
                dw_x, dw_y, dw_z = dw_x + f_q_ext[0], dw_y + f_q_ext[1], dw_z + f_q_ext[2]
            if tau_ext is not None:
                tau_x, tau_y, tau_z = tau_x + tau_ext[0], tau_y + tau_ext[1], tau_z + tau_ext[2]
        g = self.g
        m_q = self._mq

        if self.payload is None:
            aqx = (tw_x + dw_x) / m_q
            aqy = (tw_y + dw_y) / m_q
            aqz = (tw_z + dw_z) / m_q - g
            wdx, wdy, wdz = (tau_x - gx) / jx, (tau_y - gy) / jy, (tau_z - gz) / jz
            tension = 0.0
            sdx = sdy = sdz = 0.0
            sddx = sddy = sddz = 0.0
        else:
            L, m_p = self._L, self._mp
            sx, sy, sz, sdx, sdy, sdz = xl[13:19]
            ax_, ay_, az_ = self._ral
            # v_p = v + R (w x r_a) + L s_dot
            cwx, cwy, cwz = wy * az_ - wz * ay_, wz * ax_ - wx * az_, wx * ay_ - wy * ax_
            vrx, vry, vrz = L * sdx, L * sdy, L * sdz
            vpx = vx + (r00 * cwx + r01 * cwy + r02 * cwz) + vrx
            vpy = vy + (r10 * cwx + r11 * cwy + r12 * cwz) + vry
            vpz = vz + (r20 * cwx + r21 * cwy + r22 * cwz) + vrz
            kd = self._kd
            fdx, fdy, fdz = -kd * vrx, -kd * vry, -kd * vrz  # pivot friction (internal)
            cd = self._cdrag * (vpx * vpx + vpy * vpy + vpz * vpz) ** 0.5
            fax, fay, faz = -cd * vpx, -cd * vpy, -cd * vpz  # air drag on the payload
            if f_p_ext is not None:
                fax, fay, faz = fax + f_p_ext[0], fay + f_p_ext[1], faz + f_p_ext[2]
            # every acceleration written as X0 + X1 * T
            ap0x, ap0y, ap0z = (fdx + fax) / m_p, (fdy + fay) / m_p, (fdz + faz) / m_p - g
            ap1x, ap1y, ap1z = -sx / m_p, -sy / m_p, -sz / m_p
            aq0x = (tw_x - fdx + dw_x) / m_q
            aq0y = (tw_y - fdy + dw_y) / m_q
            aq0z = (tw_z - fdz + dw_z) / m_q - g
            aq1x, aq1y, aq1z = sx / m_q, sy / m_q, sz / m_q
            ubx = r00 * sx + r10 * sy + r20 * sz  # R^T s
            uby = r01 * sx + r11 * sy + r21 * sz
            ubz = r02 * sx + r12 * sy + r22 * sz
            fbx = r00 * fdx + r10 * fdy + r20 * fdz  # R^T f_damp
            fby = r01 * fdx + r11 * fdy + r21 * fdz
            fbz = r02 * fdx + r12 * fdy + r22 * fdz
            w0x = (tau_x - gx - (ay_ * fbz - az_ * fby)) / jx
            w0y = (tau_y - gy - (az_ * fbx - ax_ * fbz)) / jy
            w0z = (tau_z - gz - (ax_ * fby - ay_ * fbx)) / jz
            w1x = (ay_ * ubz - az_ * uby) / jx
            w1y = (az_ * ubx - ax_ * ubz) / jy
            w1z = (ax_ * uby - ay_ * ubx) / jz
            # centripetal R (w x (w x r_a))
            ccx, ccy, ccz = wy * cwz - wz * cwy, wz * cwx - wx * cwz, wx * cwy - wy * cwx
            # w0 x r_a, w1 x r_a
            e0x, e0y, e0z = w0y * az_ - w0z * ay_, w0z * ax_ - w0x * az_, w0x * ay_ - w0y * ax_
            e1x, e1y, e1z = w1y * az_ - w1z * ay_, w1z * ax_ - w1x * az_, w1x * ay_ - w1y * ax_
            aa0x = aq0x + (r00 * e0x + r01 * e0y + r02 * e0z) + (r00 * ccx + r01 * ccy + r02 * ccz)
            aa0y = aq0y + (r10 * e0x + r11 * e0y + r12 * e0z) + (r10 * ccx + r11 * ccy + r12 * ccz)
            aa0z = aq0z + (r20 * e0x + r21 * e0y + r22 * e0z) + (r20 * ccx + r21 * ccy + r22 * ccz)
            aa1x = aq1x + (r00 * e1x + r01 * e1y + r02 * e1z)
            aa1y = aq1y + (r10 * e1x + r11 * e1y + r12 * e1z)
            aa1z = aq1z + (r20 * e1x + r21 * e1y + r22 * e1z)
            denom = sx * (ap1x - aa1x) + sy * (ap1y - aa1y) + sz * (ap1z - aa1z)
            tension = (-L * (sdx * sdx + sdy * sdy + sdz * sdz)
                       - (sx * (ap0x - aa0x) + sy * (ap0y - aa0y) + sz * (ap0z - aa0z))) / denom
            aqx, aqy, aqz = aq0x + aq1x * tension, aq0y + aq1y * tension, aq0z + aq1z * tension
            wdx, wdy, wdz = w0x + w1x * tension, w0y + w1y * tension, w0z + w1z * tension
            sddx = ((ap0x + ap1x * tension) - (aa0x + aa1x * tension)) / L
            sddy = ((ap0y + ap1y * tension) - (aa0y + aa1y * tension)) / L
            sddz = ((ap0z + ap1z * tension) - (aa0z + aa1z * tension)) / L

        # quaternion rate: q_dot = 1/2 q (x) (w, 0)
        qdx = 0.5 * (qw * wx + qy * wz - qz * wy)
        qdy = 0.5 * (qw * wy - qx * wz + qz * wx)
        qdz = 0.5 * (qw * wz + qx * wy - qy * wx)
        qdw = 0.5 * (-qx * wx - qy * wy - qz * wz)
        xdot = np.array([vx, vy, vz, aqx, aqy, aqz, qdx, qdy, qdz, qdw, wdx, wdy, wdz,
                         sdx, sdy, sdz, sddx, sddy, sddz, odot[0], odot[1], odot[2], odot[3]])
        fz = aqz + g
        specific = np.array([r00 * aqx + r10 * aqy + r20 * fz,
                             r01 * aqx + r11 * aqy + r21 * fz,
                             r02 * aqx + r12 * aqy + r22 * fz])
        return xdot, Aux(float(tension), np.array([aqx, aqy, aqz]), specific, np.array(f))

    def derivatives_reference(self, x: np.ndarray, rotor_cmd: np.ndarray,
                              ext: tuple | None = None) -> tuple[np.ndarray, Aux]:
        """Vectorised reference implementation (the original Step 2 code), kept to cross-check
        the fast scalar ``derivatives``."""
        veh = self.vehicle
        v, q, w = x[V], x[Q], x[W]
        R = quat_to_rotmat(q)
        omega_cmd = np.clip(rotor_cmd, 0.0, veh.max_rotor_speed)
        omega_dot = (omega_cmd - x[OMEGA]) / veh.motor_time_constant
        f_rot, tau = self.rotor_forces(x[OMEGA], omega_dot)
        thrust_world = R[:, 2] * f_rot.sum()
        drag_world = R @ (-self._drag * (R.T @ v))
        gyro = cross(w, self._J @ w)
        f_q_ext = tau_ext = f_p_ext = None
        if ext is not None:
            f_q_ext, tau_ext, f_p_ext = ext
            if f_q_ext is not None:
                drag_world = drag_world + f_q_ext  # external forces on the vehicle CoM
            if tau_ext is not None:
                tau = tau + tau_ext

        if self.payload is None:
            a_q = (thrust_world + drag_world) / veh.mass - self.g * E3
            w_dot = self._Jinv @ (tau - gyro)
            tension = 0.0
            s_dot = np.zeros(3)
            s_ddot = np.zeros(3)
        else:
            pay = self.payload
            L, m_p, m_q = pay.cable_length, pay.mass, veh.mass
            s, s_dot = x[S], x[SD]
            r_a = self._r_a
            v_rel = L * s_dot
            v_p = v + R @ cross(w, r_a) + v_rel
            f_damp = -(pay.pivot_damping / L**2) * v_rel  # internal: pivot friction
            f_aero = -pay.drag_coeff * np.linalg.norm(v_p) * v_p  # external: air on payload
            if f_p_ext is not None:
                f_aero = f_aero + f_p_ext  # other external forces on the payload

            # every acceleration written as  X0 + X1 * T
            a_p0 = -self.g * E3 + (f_damp + f_aero) / m_p
            a_p1 = -s / m_p
            a_q0 = (thrust_world - f_damp + drag_world) / m_q - self.g * E3
            a_q1 = s / m_q
            u_body = R.T @ s
            w0 = self._Jinv @ (tau - gyro - cross(r_a, R.T @ f_damp))
            w1 = self._Jinv @ cross(r_a, u_body)
            centripetal = R @ cross(w, cross(w, r_a))
            a_a0 = a_q0 + R @ cross(w0, r_a) + centripetal
            a_a1 = a_q1 + R @ cross(w1, r_a)

            denom = np.dot(s, a_p1 - a_a1)  # strictly negative (see module docstring tests)
            tension = (-L * np.dot(s_dot, s_dot) - np.dot(s, a_p0 - a_a0)) / denom

            a_q = a_q0 + a_q1 * tension
            w_dot = w0 + w1 * tension
            a_p = a_p0 + a_p1 * tension
            a_a = a_a0 + a_a1 * tension
            s_ddot = (a_p - a_a) / L

        xdot = np.empty(N_STATE)
        xdot[P] = v
        xdot[V] = a_q
        xdot[Q] = quat_derivative(q, w)
        xdot[W] = w_dot
        xdot[S] = s_dot
        xdot[SD] = s_ddot
        xdot[OMEGA] = omega_dot
        specific_force = R.T @ (a_q + self.g * E3)
        return xdot, Aux(float(tension), a_q, specific_force, f_rot)

    # ------------------------------------------------------------------ state utilities
    def project(self, x: np.ndarray) -> np.ndarray:
        """Remove numerical drift: unit quaternion, unit cable vector, s_dot orthogonal to s."""
        x = x.copy()
        x[Q] = quat_normalize(x[Q])
        if self.payload is not None:
            s = x[S] / np.linalg.norm(x[S])
            x[S] = s
            x[SD] = x[SD] - np.dot(s, x[SD]) * s
        return x

    def initial_state(self, position=(0.0, 0.0, 1.0), swing=(0.0, 0.0),
                      swing_rate=(0.0, 0.0), rotor_speed: float | None = None) -> np.ndarray:
        """Vehicle level at rest, payload hanging at the given swing angles.

        ``swing`` = (theta_x, theta_y): cable angle from the downward vertical toward +x and
        toward +y (rad). ``rotor_speed`` defaults to the hover speed for vehicle + payload.
        """
        x = np.zeros(N_STATE)
        x[P] = position
        x[Q] = IDENTITY_QUAT
        x[S] = cable_vector(*swing)
        # exact s_dot = (ds/dtheta) theta_dot, by central differences of the smooth map
        h = 1e-6
        dsx = (cable_vector(swing[0] + h, swing[1]) - cable_vector(swing[0] - h, swing[1])) / (2 * h)
        dsy = (cable_vector(swing[0], swing[1] + h) - cable_vector(swing[0], swing[1] - h)) / (2 * h)
        x[SD] = dsx * swing_rate[0] + dsy * swing_rate[1]
        x = self.project(x)
        total = self.vehicle.mass + (self.payload.mass if self.payload else 0.0)
        x[OMEGA] = self.vehicle.hover_rotor_speed(total) if rotor_speed is None else rotor_speed
        if self.payload is None:
            x[S] = (0.0, 0.0, -1.0)
            x[SD] = 0.0
        return x

    def energy(self, x: np.ndarray) -> float:
        """Mechanical energy of vehicle + payload (rotor kinetic energy excluded)."""
        m_q = self.vehicle.mass
        e = 0.5 * m_q * x[V] @ x[V] + 0.5 * x[W] @ self._J @ x[W] + m_q * self.g * x[P][2]
        if self.payload is not None:
            v_p = self.payload_velocity(x)
            p_p = self.payload_position(x)
            e += 0.5 * self.payload.mass * v_p @ v_p + self.payload.mass * self.g * p_p[2]
        return float(e)


def cable_vector(theta_x: float, theta_y: float) -> np.ndarray:
    """Unit cable vector for swing angles measured from the downward vertical.

    ``theta_x`` tilts the payload toward +x, ``theta_y`` toward +y. Inverse of ``swing_angles``.
    """
    s = np.array([np.tan(theta_x), np.tan(theta_y), -1.0])
    return s / np.linalg.norm(s)


def swing_angles(s: np.ndarray) -> np.ndarray:
    """Cable angles from the downward vertical: (toward +x, toward +y), rad."""
    return np.array([np.arctan2(s[0], -s[2]), np.arctan2(s[1], -s[2])])


def rk4_step(dyn: CoupledDynamics, x: np.ndarray, rotor_cmd: np.ndarray, dt: float,
             ext: tuple | None = None):
    """One RK4 step with the rotor command (and any external force) held constant, followed by
    drift projection."""
    k1, aux = dyn.derivatives(x, rotor_cmd, ext)
    k2, _ = dyn.derivatives(x + 0.5 * dt * k1, rotor_cmd, ext)
    k3, _ = dyn.derivatives(x + 0.5 * dt * k2, rotor_cmd, ext)
    k4, _ = dyn.derivatives(x + dt * k3, rotor_cmd, ext)
    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return dyn.project(x_next), aux
