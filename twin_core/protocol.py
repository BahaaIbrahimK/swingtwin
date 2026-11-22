"""Flight protocols: one definition for the simulator and for the real drone.

A protocol is a timeline of high-level-commander actions starting from a steady hover:
``GoTo`` (a cflib ``high_level_commander.go_to`` with its duration) and ``HoldFor`` (wait).
Each step can carry a *purpose* label (e.g. "settle", "mass", "free_swing") so the analysis
code knows which time windows to use, for simulated and real flights alike.

``reference(t)`` gives the setpoint the on-board planner produces (7th-order rest-to-rest
polynomial per go_to), and ``cflib_commands()`` gives the exact commands the flight script sends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from twin_core.models.trajectory import RestToRest

SETTLE_AFTER_LOAD_CHANGE_S = 6.0  # Step 2 finding: the z integrator needs ~6 s to settle


@dataclass(frozen=True)
class GoTo:
    target: tuple[float, float, float]  # m, world
    duration: float  # s
    purpose: str = "move"


@dataclass(frozen=True)
class HoldFor:
    duration: float  # s
    purpose: str = "hold"


@dataclass(frozen=True)
class Segment:
    t0: float
    t1: float
    step: GoTo | HoldFor
    start: tuple[float, float, float]
    end: tuple[float, float, float]


class FlightProtocol:
    def __init__(self, name: str, start: tuple[float, float, float], steps):
        self.name = name
        self.start = tuple(float(v) for v in start)
        self.steps = tuple(steps)
        self.segments: list[Segment] = []
        t, pos = 0.0, self.start
        for step in self.steps:
            if step.duration <= 0:
                raise ValueError("every step needs a positive duration")
            end = tuple(float(v) for v in step.target) if isinstance(step, GoTo) else pos
            self.segments.append(Segment(t, t + step.duration, step, pos, end))
            t += step.duration
            pos = end
        self._moves = [RestToRest(s.start, s.end, s.step.duration, s.t0)
                       for s in self.segments if isinstance(s.step, GoTo)]

    @property
    def duration(self) -> float:
        return self.segments[-1].t1 if self.segments else 0.0

    def reference(self, t: float):
        """Setpoint (position, velocity, acceleration) of the on-board planner at time t."""
        pos = np.array(self.start)
        for move in self._moves:
            if t < move.t0:
                break
            p, v, a = move(t)
            if t <= move.end_time:
                return p, v, a
            pos = move.goal
        return pos, np.zeros(3), np.zeros(3)

    __call__ = reference

    def windows(self, purpose: str) -> list[tuple[float, float]]:
        return [(s.t0, s.t1) for s in self.segments if s.step.purpose == purpose]

    @property
    def max_acceleration(self) -> float:
        return max((m.peak_acceleration for m in self._moves), default=0.0)

    def validate(self, a_max: float = 2.0, settle_s: float = SETTLE_AFTER_LOAD_CHANGE_S) -> None:
        """Safety and data-quality rules; raises ValueError with the reason."""
        if self.max_acceleration > a_max + 1e-9:
            raise ValueError(f"peak commanded acceleration {self.max_acceleration:.2f} m/s^2 "
                             f"exceeds {a_max} m/s^2")
        first = self.segments[0] if self.segments else None
        if first is None or first.step.purpose != "settle" or first.step.duration < settle_s:
            raise ValueError(f"protocol must start with a 'settle' hold of >= {settle_s} s")

    def cflib_commands(self, yaw: float = 0.0) -> list[dict]:
        """The command list a flight script executes, in order, with start times."""
        cmds = []
        for s in self.segments:
            if isinstance(s.step, GoTo):
                x, y, z = s.end
                cmds.append({"t": s.t0, "type": "go_to", "x": x, "y": y, "z": z, "yaw": yaw,
                             "duration_s": s.step.duration, "purpose": s.step.purpose})
            else:
                cmds.append({"t": s.t0, "type": "wait", "duration_s": s.step.duration,
                             "purpose": s.step.purpose})
        return cmds


def calibration_protocol(height: float = 1.0, hover_s: float = 6.0) -> FlightProtocol:
    """Per-drone thrust calibration: hover WITHOUT payload at a weighed mass."""
    return FlightProtocol("calibration_hover", [0.0, 0.0, height],
                          [HoldFor(SETTLE_AFTER_LOAD_CHANGE_S, "settle"), HoldFor(hover_s, "mass")])


def nudge_protocol(distance: float, move_time: float, height: float = 1.0,
                   axis: int = 0, swing_window: float = 6.0) -> FlightProtocol:
    """Identification flight: settle, mass window, nudge out, free swing, nudge back, free swing."""
    start = [0.0, 0.0, height]
    out = list(start)
    out[axis] += distance
    return FlightProtocol(
        f"nudge_{'xyz'[axis]}_{distance:.2f}m_{move_time:.2f}s",
        start,
        [
            HoldFor(SETTLE_AFTER_LOAD_CHANGE_S, "settle"),
            HoldFor(4.0, "mass"),
            GoTo(tuple(out), move_time, "nudge"),
            HoldFor(swing_window, "free_swing"),
            GoTo(tuple(start), move_time, "nudge"),
            HoldFor(swing_window, "free_swing"),
        ],
    )
