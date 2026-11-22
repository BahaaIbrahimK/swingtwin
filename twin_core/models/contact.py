"""Floor contact: the vehicle's legs and the bead touching a horizontal floor.

Penalty (spring-damper) contact at each contact point, plus regularised Coulomb friction:

    depth d = floor_z - z_point          (> 0 means penetration)
    normal  N = max(k d - c d_z_rate, 0) where d_z_rate = vertical velocity of the point
    friction F_t = -mu N v_t / sqrt(|v_t|^2 + v_eps^2)

The clamp N >= 0 means the floor can push but never pull. With the damping ratios in the config
(~0.7 for the legs, 1.0 for the bead) the coefficient of restitution is < 0.05: no visible bounce.
Friction is smooth (no stick/slip switching) so the fixed-step RK4 integrator stays accurate;
under zero tangential load it produces zero creep.

All forces are world-frame; the vehicle torque is returned in the body frame, as the rigid-body
equations in ``dynamics.py`` expect.
"""

from __future__ import annotations

import numpy as np

from .params import GroundParams, PayloadParams, VehicleParams


class GroundContact:
    def __init__(self, ground: GroundParams, vehicle: VehicleParams,
                 payload: PayloadParams | None = None):
        self.p = ground
        xy = ground.leg_xy if ground.leg_xy is not None else vehicle.layout.positions
        self.legs = np.array([[x, y, -ground.leg_height] for x, y in xy], dtype=float)  # body
        self._legs_list = [tuple(float(c) for c in leg) for leg in self.legs]
        self.reach = float(np.max(np.linalg.norm(self.legs, axis=1)))
        self.bead_radius = payload.radius if payload is not None else 0.0

    # ------------------------------------------------------------------ vehicle legs
    def leg_positions(self, p, R) -> np.ndarray:
        """World positions of the contact points (n, 3)."""
        return p + self.legs @ R.T

    def vehicle_state(self, x):
        """Contact wrench on the vehicle for state vector ``x`` (dynamics.py layout):
        (F_world, tau_body, total normal force) as tuples, or None when no leg touches.

        Scalar implementation of ``vehicle`` (the vectorised reference); it runs at every RK4
        stage while the drone sits on the floor, so numpy overhead matters."""
        g = self.p
        pz = float(x[2])
        if pz - self.reach > g.floor_z:
            return None
        xl = x.tolist()
        vx, vy, vz, qx, qy, qz, qw, wx, wy, wz = xl[3:13]
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        sx_, sy_, sz_ = qw * qx, qw * qy, qw * qz
        r00, r01, r02 = 1.0 - 2.0 * (yy + zz), 2.0 * (xy - sz_), 2.0 * (xz + sy_)
        r10, r11, r12 = 2.0 * (xy + sz_), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - sx_)
        r20, r21, r22 = 2.0 * (xz - sy_), 2.0 * (yz + sx_), 1.0 - 2.0 * (xx + yy)
        k, c, mu, eps2 = g.stiffness, g.damping, g.friction, g.friction_v_eps ** 2
        fx = fy = fz = tx = ty = tz = 0.0
        touching = False
        for lx, ly, lz in self._legs_list:
            depth = g.floor_z - (pz + r20 * lx + r21 * ly + r22 * lz)
            if depth <= 0.0:
                continue
            touching = True
            cx, cy, cz = wy * lz - wz * ly, wz * lx - wx * lz, wx * ly - wy * lx  # w x l
            vpx = vx + r00 * cx + r01 * cy + r02 * cz
            vpy = vy + r10 * cx + r11 * cy + r12 * cz
            vpz = vz + r20 * cx + r21 * cy + r22 * cz
            n = k * depth - c * vpz
            if n <= 0.0:
                continue
            sp = (vpx * vpx + vpy * vpy + eps2) ** 0.5
            ftx, fty = -mu * n / sp * vpx, -mu * n / sp * vpy
            fx, fy, fz = fx + ftx, fy + fty, fz + n
            fbx = r00 * ftx + r10 * fty + r20 * n  # R^T f
            fby = r01 * ftx + r11 * fty + r21 * n
            fbz = r02 * ftx + r12 * fty + r22 * n
            tx, ty, tz = tx + ly * fbz - lz * fby, ty + lz * fbx - lx * fbz, tz + lx * fby - ly * fbx
        if not touching:
            return None
        return (fx, fy, fz), (tx, ty, tz), fz

    def vehicle(self, p, v, R, w):
        """Contact wrench on the vehicle: (F_world, tau_body, total normal force), or None when
        no leg touches the floor (then the airborne equations are used unchanged).
        Vectorised reference implementation of ``vehicle_state``."""
        g = self.p
        if p[2] - self.reach > g.floor_z:  # cheap rejection: no point can reach the floor
            return None
        r_w = self.legs @ R.T
        depth = g.floor_z - (p[2] + r_w[:, 2])
        touching = depth > 0.0
        if not touching.any():
            return None
        v_pts = v + np.cross(w, self.legs) @ R.T  # world velocity of each contact point
        normal = np.where(touching, np.maximum(g.stiffness * depth - g.damping * v_pts[:, 2], 0.0),
                          0.0)
        vt = v_pts[:, :2]
        speed = np.sqrt(np.einsum("ij,ij->i", vt, vt) + g.friction_v_eps**2)
        ft = -(g.friction * normal / speed)[:, None] * vt
        f_pts = np.column_stack([ft, normal])  # world force at each point
        force = f_pts.sum(axis=0)
        torque_body = np.cross(self.legs, f_pts @ R).sum(axis=0)  # r_i x (R^T F_i)
        return force, torque_body, float(normal.sum())

    # ------------------------------------------------------------------ bead
    def bead(self, p_p, v_p):
        """Floor force on the bead (world), or None when it does not touch the floor."""
        g = self.p
        depth = g.floor_z + self.bead_radius - p_p[2]
        if depth <= 0.0:
            return None
        vx, vy, vz = float(v_p[0]), float(v_p[1]), float(v_p[2])
        normal = g.bead_stiffness * depth - g.bead_damping * vz
        if normal < 0.0:
            normal = 0.0
        k = g.bead_friction * normal / (vx * vx + vy * vy + g.friction_v_eps**2) ** 0.5
        return (-k * vx, -k * vy, normal)

    # ------------------------------------------------------------------ statics
    def static_sink(self, mass: float, gravity: float) -> float:
        """Leg compression when ``mass`` rests level on all contact points (m)."""
        return mass * gravity / (len(self.legs) * self.p.stiffness)

    def bead_static_sink(self, mass: float, gravity: float) -> float:
        return mass * gravity / self.p.bead_stiffness
