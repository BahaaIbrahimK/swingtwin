"""Replica of the on-board trajectory planner (firmware 2026.08, commit 54f31e2):
``src/modules/src/pptraj.c`` + ``interface/pptraj.h`` (polynomial pieces and their evaluation)
and ``src/modules/src/planner.c`` + ``interface/planner.h`` (the planner state machine).

Line references (``Lnn``) are to those files at the pinned commit; docs/hl_commander_facts.md
lists every replicated behaviour. Differences: float64 instead of float32 arithmetic (uploaded
coefficients are stored and read as float32, as on the drone); supported are the single-piece
on-board plans (takeoff, land, go_to) and uploaded uncompressed Poly4D trajectories
(``plan_start_trajectory``: time scale, relative position/yaw, reversed). Not replicated:
compressed trajectories and spirals.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

PP_DEGREE = 7  # pptraj.h L43
PP_SIZE = PP_DEGREE + 1  # pptraj.h L44
GRAV = 9.81  # pptraj.c L42


class TrajectoryState(IntEnum):
    """planner.h L47-57."""

    IDLE = 0  # motors off
    FLYING = 1  # follow a trajectory, then hover at its endpoint
    LANDING = 3  # follow a trajectory, but cut motors when it ends
    DISABLED = 4  # not producing setpoints but also not wanting motors off


class TrajectoryType(IntEnum):
    """planner.h L59-63."""

    PIECEWISE = 0
    PIECEWISE_COMPRESSED = 1  # not replicated


# ------------------------------------------------------------------ math3d.h helpers
def normalize_radians(angle: float) -> float:
    """math3d.h L51-58: wrap to [-pi, pi] with a C (truncated) fmod."""
    signed_pi = math.copysign(math.pi, angle)
    return math.fmod(angle + signed_pi, 2.0 * math.pi) - signed_pi


def fmodf_floored(x: float, n: float) -> float:
    """math3d.h L62-66."""
    return x - math.floor(x / n) * n


def shortest_signed_angle_radians(start: float, goal: float) -> float:
    """math3d.h L70-75."""
    diff = goal - start
    return fmodf_floored(diff + math.pi, 2.0 * math.pi) - math.pi


# ------------------------------------------------------------------ 1-D polynomials (pptraj.c)
def poly7_nojerk(T: float, x0: float, dx0: float, ddx0: float,
                 xf: float, dxf: float, ddxf: float) -> list[float]:
    """pptraj.c L148-178: 7th-degree polynomial matching p, v, a at both ends, zero jerk at both
    ends. Coefficients in ascending degree."""
    if T <= 0.0:
        return [xf, dxf, ddxf / 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T
    T6 = T5 * T
    T7 = T6 * T
    return [
        x0,
        dx0,
        ddx0 / 2.0,
        0.0,
        -(5 * (14 * x0 - 14 * xf + 8 * T * dx0 + 6 * T * dxf + 2 * T2 * ddx0 - T2 * ddxf)) / (2 * T4),
        (84 * x0 - 84 * xf + 45 * T * dx0 + 39 * T * dxf + 10 * T2 * ddx0 - 7 * T2 * ddxf) / T5,
        -(140 * x0 - 140 * xf + 72 * T * dx0 + 68 * T * dxf + 15 * T2 * ddx0 - 13 * T2 * ddxf)
        / (2 * T6),
        (2 * (10 * x0 - 10 * xf + 5 * T * dx0 + 5 * T * dxf + T2 * ddx0 - T2 * ddxf)) / T7,
    ]


def polyval(p, t: float) -> float:
    """pptraj.c L111-118 (Horner)."""
    x = 0.0
    for i in range(PP_DEGREE, -1, -1):
        x = x * t + p[i]
    return x


def polyder(p) -> list[float]:
    """pptraj.c L121-127 (returns a new list instead of working in place)."""
    return [i * p[i] for i in range(1, PP_SIZE)] + [0.0]


def polystretchtime(p, s: float) -> list[float]:
    """pptraj.c L93-101."""
    out = list(p)
    recip = 1.0 / s
    scale = recip
    for i in range(1, PP_SIZE):
        out[i] *= scale
        scale *= recip
    return out


def polyreflect(p) -> list[float]:
    """pptraj.c L103-108: p_after(-t) == p_before(t) (odd coefficients negated)."""
    return [-c if i % 2 else c for i, c in enumerate(p)]


def mrotz_apply(v, angle: float) -> np.ndarray:
    """math3d.h L531-551 + L465-470: mvmul(mrotz(angle), v), mrotz built with Rodrigues' formula
    I + sin(a) K + (1 - cos(a)) K^2 for the z axis (same operation order, in float64)."""
    s, omc = math.sin(angle), 1.0 - math.cos(angle)
    r00 = 1.0 - omc  # 1 + (1 - cos) * (K^2)[0][0], (K^2)[0][0] = -1
    return np.array([r00 * v[0] - s * v[1], s * v[0] + r00 * v[1], v[2]])


# ------------------------------------------------------------------ 4-D pieces
@dataclass
class TrajEval:
    """pptraj.h L118-126. pos/vel/acc/jerk in m.., omega in rad/s (body), yaw in rad."""

    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    jerk: np.ndarray
    omega: np.ndarray
    yaw: float

    def is_valid(self) -> bool:
        """pptraj.c L287-290: invalid evals carry NaN positions."""
        return not bool(np.isnan(self.pos).any())

    @staticmethod
    def invalid() -> "TrajEval":
        """pptraj.c L280-285."""
        nan = np.full(3, np.nan)
        return TrajEval(nan, nan.copy(), nan.copy(), nan.copy(), nan.copy(), float("nan"))


@dataclass
class Poly4d:
    """pptraj.h L84-88: x, y, z, yaw polynomials and the piece duration."""

    p: list  # 4 lists of PP_SIZE coefficients
    duration: float


def _vnormalize(v):
    return v / np.linalg.norm(v)


def poly4d_eval(piece: Poly4d, t: float) -> TrajEval:
    """pptraj.c L292-330: flat outputs and the body rates implied by differential flatness."""
    pos = np.array([polyval(piece.p[i], t) for i in range(3)])
    yaw = polyval(piece.p[3], t)
    d1 = [polyder(c) for c in piece.p]
    vel = np.array([polyval(d1[i], t) for i in range(3)])
    dyaw = polyval(d1[3], t)
    d2 = [polyder(c) for c in d1]
    acc = np.array([polyval(d2[i], t) for i in range(3)])
    d3 = [polyder(c) for c in d2]
    jerk = np.array([polyval(d3[i], t) for i in range(3)])

    thrust = acc + np.array([0.0, 0.0, GRAV])
    z_body = _vnormalize(thrust)
    x_world = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y_body = _vnormalize(np.cross(z_body, x_world))
    x_body = np.cross(y_body, z_body)
    jerk_orth_zbody = jerk - np.dot(jerk, z_body) * z_body  # vorthunit (math3d.h L209-211)
    h_w = jerk_orth_zbody / np.linalg.norm(thrust)
    omega = np.array([-np.dot(h_w, y_body), np.dot(h_w, x_body), z_body[2] * dyaw])
    return TrajEval(pos, vel, acc, jerk, omega, yaw)


def traj_eval_transform(ev: TrajEval, shift, rotation: float) -> None:
    """pptraj.c L332-344, in place: rotate pos, vel and acc about the world z axis (through the
    origin) by normalize_radians(rotation), add it to the yaw, then add ``shift`` to the position.
    Jerk and body rates are not rotated (as in the firmware)."""
    rot = normalize_radians(rotation)
    ev.pos = mrotz_apply(ev.pos, rot)
    ev.vel = mrotz_apply(ev.vel, rot)
    ev.acc = mrotz_apply(ev.acc, rot)
    ev.yaw += rot
    ev.pos = ev.pos + shift


def poly4d_shift(piece: Poly4d, x: float, y: float, z: float, yaw: float) -> Poly4d:
    """pptraj.c L214-220 (returns a shifted copy)."""
    p = [list(c) for c in piece.p]
    for i, d in enumerate((x, y, z, yaw)):
        p[i][0] += d
    return Poly4d(p, piece.duration)


# ------------------------------------------------------------------ uploaded pieces (memory)
POLY4D_FORMAT = "<33f"  # struct poly4d: float p[4][8]; float duration (pptraj.h L84-88)
POLY4D_SIZE = struct.calcsize(POLY4D_FORMAT)  # 132 bytes


def unpack_poly4d(buffer, offset: int = 0) -> Poly4d:
    """One ``struct poly4d`` read from trajectory memory (little-endian float32, as written by
    cflib's ``Poly4D.pack``)."""
    v = struct.unpack_from(POLY4D_FORMAT, buffer, offset)
    return Poly4d([list(v[0:8]), list(v[8:16]), list(v[16:24]), list(v[24:32])], v[32])


class MemoryPieces:
    """``trajectory.pieces = (struct poly4d*)&trajectories_memory[offset]`` with ``n_pieces``
    (crtp_commander_high_level.c L785-788): a *view* of the trajectory memory, not a copy, so a
    piece is decoded from the bytes each time it is read, as the firmware dereferences the
    pointer. Reading outside the memory is undefined behaviour on the drone; here it raises."""

    def __init__(self, memory, offset: int, n_pieces: int):
        self.memory, self.offset, self.n_pieces = memory, int(offset), int(n_pieces)

    def __len__(self) -> int:
        return self.n_pieces

    def __getitem__(self, i: int) -> Poly4d:
        if i < 0:
            i += self.n_pieces
        if not 0 <= i < self.n_pieces:
            raise IndexError("trajectory piece index out of range")
        start = self.offset + i * POLY4D_SIZE
        if start < 0 or start + POLY4D_SIZE > len(self.memory):
            raise IndexError("trajectory piece outside the trajectory memory")
        return unpack_poly4d(self.memory, start)

    def __iter__(self):
        return (self[i] for i in range(self.n_pieces))


@dataclass
class PiecewiseTraj:
    """pptraj.h L147-155. The on-board planner uses one piece (planner.h L77); an uploaded
    trajectory uses ``MemoryPieces``."""

    pieces: object = field(default_factory=list)  # list of Poly4d or MemoryPieces
    t_begin: float = 0.0
    timescale: float = 1.0
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    shift_yaw: float = 0.0

    def duration(self) -> float:
        """pptraj.h L157-164."""
        return sum(p.duration for p in self.pieces) * self.timescale

    def is_finished(self, t: float) -> bool:
        """pptraj.h L181-184."""
        return (t - self.t_begin) >= self.duration()

    def eval(self, t: float) -> TrajEval:
        """piecewise_eval, pptraj.c L351-383. For on-board plans shift = 0 and shift_yaw = 0, so
        the transform is the identity."""
        t = t - self.t_begin
        for piece in self.pieces:
            if t <= piece.duration * self.timescale:
                stretched = Poly4d([polystretchtime(c, self.timescale) for c in piece.p],
                                   piece.duration * self.timescale)
                ev = poly4d_eval(stretched, t)
                traj_eval_transform(ev, self.shift, self.shift_yaw)
                return ev
            t -= piece.duration * self.timescale
        end = self.pieces[len(self.pieces) - 1]
        ev = poly4d_eval(end, end.duration)  # trajectory has ended: hold the end point (L373-382)
        traj_eval_transform(ev, self.shift, self.shift_yaw)
        ev.vel = np.zeros(3)
        ev.acc = np.zeros(3)
        ev.jerk = np.zeros(3)
        ev.omega = np.zeros(3)
        return ev

    def eval_reversed(self, t: float) -> TrajEval:
        """piecewise_eval_reversed, pptraj.c L385-414: the pieces are walked from the last one,
        each shifted by ``shift`` (no rotation: ``shift_yaw`` is ignored), time-stretched and
        reflected, then evaluated at (local time - stretched duration), i.e. p(D - t)."""
        t = t - self.t_begin
        for i in range(len(self.pieces) - 1, -1, -1):
            piece = self.pieces[i]
            if t <= piece.duration * self.timescale:
                tmp = poly4d_shift(piece, self.shift[0], self.shift[1], self.shift[2], 0.0)
                tmp = Poly4d([polyreflect(polystretchtime(c, self.timescale)) for c in tmp.p],
                             piece.duration * self.timescale)
                t = t - piece.duration * self.timescale
                return poly4d_eval(tmp, t)
            t -= piece.duration * self.timescale
        first = self.pieces[0]
        ev = poly4d_eval(first, 0.0)  # trajectory has ended (reversed): hold its start point
        ev.pos = ev.pos + self.shift
        ev.vel = np.zeros(3)
        ev.acc = np.zeros(3)
        ev.jerk = np.zeros(3)
        ev.omega = np.zeros(3)
        return ev


def piecewise_plan_7th_order_no_jerk(duration, p0, y0, v0, dy0, a0, p1, y1, v1, dy1, a1):
    """pptraj.c L434-447 (sets timescale 1 and shift 0; shift_yaw is left untouched)."""
    polys = [poly7_nojerk(duration, p0[i], v0[i], a0[i], p1[i], v1[i], a1[i]) for i in range(3)]
    polys.append(poly7_nojerk(duration, y0, dy0, 0.0, y1, dy1, 0.0))
    return Poly4d(polys, duration)


# ------------------------------------------------------------------ planner.c
ZERO3 = np.zeros(3)


class Planner:
    def __init__(self):
        """plan_init, planner.c L64-72."""
        self.state = TrajectoryState.IDLE
        self.type = TrajectoryType.PIECEWISE
        self.reversed = False
        self.trajectory: PiecewiseTraj | None = None
        self.planned_trajectory = PiecewiseTraj()

    def stop(self) -> None:
        """planner.c L74-77."""
        self.state = TrajectoryState.IDLE

    def is_stopped(self) -> bool:
        """planner.c L96-99."""
        return self.state == TrajectoryState.IDLE

    def disable(self) -> None:
        """planner.c L101-104."""
        self.state = TrajectoryState.DISABLED

    def is_disabled(self) -> bool:
        return self.state == TrajectoryState.DISABLED

    def is_finished(self, t: float) -> bool:
        """planner.c L79-94."""
        if self.trajectory is None:
            return True
        return self.trajectory.is_finished(t)

    def current_goal(self, t: float) -> TrajEval:
        """planner.c L111-125: a finished landing switches the planner to IDLE (but still returns
        the final evaluation this one time)."""
        if self.state == TrajectoryState.LANDING:
            if self.is_finished(t):
                self.state = TrajectoryState.IDLE
            return self.eval(t)
        if self.state == TrajectoryState.FLYING:
            return self.eval(t)
        return TrajEval.invalid()

    def eval(self, t: float) -> TrajEval:
        """plan_eval, planner.c L127-152 (piecewise trajectories only)."""
        if self.reversed:
            return self.trajectory.eval_reversed(t)
        return self.trajectory.eval(t)

    def start_trajectory(self, trajectory: PiecewiseTraj, reversed: bool, relative_position: bool,
                         relative_yaw: bool, start_from, start_yaw: float) -> int:
        """plan_start_trajectory, planner.c L328-363. Accepted in any planner state (there is no
        state check), so it also starts from IDLE. With ``relative_position`` the trajectory is
        shifted so that its first point (its *last* point when reversed) lands on ``start_from``;
        the shift is computed before any rotation, and with ``relative_yaw`` the rotation
        (about the world origin, applied by the forward evaluation only) aligns the trajectory's
        start yaw with ``start_yaw`` the shortest way."""
        self.reversed = bool(reversed)
        self.state = TrajectoryState.FLYING
        self.type = TrajectoryType.PIECEWISE
        self.trajectory = trajectory
        if relative_position:
            trajectory.shift = np.zeros(3)
            trajectory.shift_yaw = 0.0
            if reversed:
                init = trajectory.eval_reversed(trajectory.t_begin)
            else:
                init = trajectory.eval(trajectory.t_begin)
            trajectory.shift = np.asarray(start_from, dtype=float) - init.pos
            if relative_yaw:
                traj_yaw = normalize_radians(init.yaw)
                start_yaw = normalize_radians(start_yaw)
                trajectory.shift_yaw = shortest_signed_angle_radians(traj_yaw, start_yaw)
        else:
            trajectory.shift = np.zeros(3)
            trajectory.shift_yaw = 0.0
        return 0

    def _takeoff_or_landing(self, curr_pos, curr_yaw, hover_height, hover_yaw, duration):
        """planner.c L45-58: vertical move, rest to rest, shortest yaw rotation."""
        hover_pos = np.array(curr_pos, dtype=float)
        hover_pos[2] = hover_height
        hover_yaw = normalize_radians(hover_yaw)
        curr_yaw = normalize_radians(curr_yaw)
        goal_yaw = curr_yaw + shortest_signed_angle_radians(curr_yaw, hover_yaw)
        self.planned_trajectory.pieces = [piecewise_plan_7th_order_no_jerk(
            duration, curr_pos, curr_yaw, ZERO3, 0.0, ZERO3,
            hover_pos, goal_yaw, ZERO3, 0.0, ZERO3)]
        self.planned_trajectory.timescale = 1.0
        self.planned_trajectory.shift = np.zeros(3)

    def takeoff(self, curr_pos, curr_yaw, hover_height, hover_yaw, duration, t) -> int:
        """planner.c L154-167: only accepted from IDLE (returns 1 otherwise)."""
        if self.state != TrajectoryState.IDLE:
            return 1
        self._takeoff_or_landing(curr_pos, curr_yaw, hover_height, hover_yaw, duration)
        self._start(TrajectoryState.FLYING, t)
        return 0

    def land(self, curr_pos, curr_yaw, hover_height, hover_yaw, duration, t) -> int:
        """planner.c L169-182: accepted in any state except LANDING."""
        if self.state == TrajectoryState.LANDING:
            return 1
        self._takeoff_or_landing(curr_pos, curr_yaw, hover_height, hover_yaw, duration)
        self._start(TrajectoryState.LANDING, t)
        return 0

    def go_to_from(self, curr: TrajEval, relative: bool, linear: bool, hover_pos, hover_yaw,
                   duration, t) -> int:
        """planner.c L184-217: plan from the given evaluation (pos, vel, omega_z, acc)."""
        hover_pos = np.array(hover_pos, dtype=float)
        if relative:
            hover_pos = hover_pos + curr.pos
            hover_yaw += curr.yaw
        curr_yaw = normalize_radians(curr.yaw)
        hover_yaw = normalize_radians(hover_yaw)
        delta_yaw = shortest_signed_angle_radians(curr_yaw, hover_yaw)
        goal_yaw = curr_yaw + delta_yaw
        if linear:
            vel = (hover_pos - curr.pos) / duration
            omz = delta_yaw / duration
            piece = piecewise_plan_7th_order_no_jerk(duration, curr.pos, curr_yaw, vel, omz, ZERO3,
                                                     hover_pos, goal_yaw, vel, omz, ZERO3)
        else:
            piece = piecewise_plan_7th_order_no_jerk(duration, curr.pos, curr_yaw, curr.vel,
                                                     curr.omega[2], curr.acc,
                                                     hover_pos, goal_yaw, ZERO3, 0.0, ZERO3)
        self.planned_trajectory.pieces = [piece]
        self.planned_trajectory.timescale = 1.0
        self.planned_trajectory.shift = np.zeros(3)
        self._start(TrajectoryState.FLYING, t)
        return 0

    def go_to(self, relative, linear, hover_pos, hover_yaw, duration, t) -> int:
        """planner.c L219-223: plan from the current goal of the planner."""
        setpoint = self.current_goal(t)
        return self.go_to_from(setpoint, relative, linear, hover_pos, hover_yaw, duration, t)

    def _start(self, state: TrajectoryState, t: float) -> None:
        self.reversed = False
        self.type = TrajectoryType.PIECEWISE
        self.state = state
        self.planned_trajectory.t_begin = t
        self.trajectory = self.planned_trajectory
