"""Replica of the high-level commander (firmware 2026.08, commit 54f31e2):
``src/modules/src/crtp_commander_high_level.c``. Line references ``Lnn`` are to that file.

What it reproduces (docs/hl_commander_facts.md has the full list):
  * the "last known setpoint" (pos, vel, yaw) that every plan starts from: while the planner is
    stopped or disabled it tracks the state estimate (L356-373), while a plan runs it is the
    plan's own output (L400-404);
  * takeoff2 / land2 / go_to (legacy, always smooth) / go_to2 (smooth or linear) / stop, their
    rejection while blocked by the supervisor (EBUSY), takeoff only from IDLE, land from any
    state but LANDING;
  * crtpCommanderHighLevelGetSetpoint at 100 Hz: the null setpoint (motors off) while IDLE,
    nothing while DISABLED, otherwise position/velocity/acceleration/jerk/yaw/body rates with
    modes x/y/z/yaw = abs, roll/pitch/quat = disable (L345-412);
  * crtpCommanderBlock (L929-949): blocking stops a running plan;
  * uploaded trajectories: the 4096-byte trajectory memory and its memory-subsystem write/read
    (L84-89, L1042-1067), define_trajectory (L813-820) and start_trajectory2 (L771-811) with
    time scale, relative position/yaw and reversed, played by the planner from the memory.
Group masks are accepted and ignored (one drone, group mask 0 = all).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

from .controller_pid import SetpointMode, Setpoint, STAB_ABS, STAB_DISABLE
from .planner import (
    POLY4D_SIZE,
    MemoryPieces,
    PiecewiseTraj,
    Planner,
    TrajectoryState,
    TrajEval,
)

EBUSY = 16  # errno.h on the STM32 newlib build (UNVERIFIED, see hl_commander_facts.md)
ENOEXEC = 8  # errno.h on the STM32 newlib build (UNVERIFIED, same header)
RATE_MAIN_LOOP = 1000
RATE_HL_COMMANDER = 100  # stabilizer_types.h

TRAJECTORY_MEMORY_SIZE = 4096  # L81-84: "4k allows us to store 31 poly4d pieces"
NUM_TRAJECTORY_DEFINITIONS = 31  # crtp_commander_high_level.h L49
TRAJECTORY_LOCATION_INVALID, TRAJECTORY_LOCATION_MEM = 0, 1  # L62-66
TRAJECTORY_TYPE_POLY4D, TRAJECTORY_TYPE_POLY4D_COMPRESSED = 0, 1  # header L51-55
MAX_POLY4D_PIECES = TRAJECTORY_MEMORY_SIZE // POLY4D_SIZE  # 31 (4092 of 4096 bytes)


def pack_poly4d(duration: float, x, y, z, yaw) -> bytes:
    """One piece in the trajectory-memory format: cflib ``Poly4D.pack`` (trajectory_memory.py
    L44-53) = ``struct poly4d`` (pptraj.h L84-88): x, y, z, yaw (8 float32 each, ascending
    powers) then the duration (float32), little-endian, 132 bytes."""
    data = bytearray()
    for coeffs in (x, y, z, yaw):
        if len(coeffs) != 8:
            raise ValueError("each Poly4D axis needs exactly 8 coefficients")
        data += struct.pack("<ffffffff", *coeffs)
    data += struct.pack("<f", duration)
    return bytes(data)


@dataclass
class TrajectoryDescription:
    """struct trajectoryDescription (L68-79); zero-initialised = location INVALID."""

    location: int = TRAJECTORY_LOCATION_INVALID
    type: int = TRAJECTORY_TYPE_POLY4D
    offset: int = 0
    n_pieces: int = 0


class TrajectoryUndefinedBehaviour(ValueError):
    """The firmware would read outside ``trajectories_memory`` (no bounds check in
    start_trajectory2); the replica refuses instead of inventing the result."""

HL_SETPOINT_MODE = SetpointMode(x=STAB_ABS, y=STAB_ABS, z=STAB_ABS, roll=STAB_DISABLE,
                                pitch=STAB_DISABLE, yaw=STAB_ABS, quat=STAB_DISABLE)


class HighLevelCommander:
    def __init__(self):
        """crtpCommanderHighLevelInit, L302-323."""
        self.planner = Planner()
        self.pos = np.zeros(3)  # last known setpoint position (m)
        self.vel = np.zeros(3)  # last known setpoint velocity (m/s)
        self.yaw = 0.0  # last known setpoint yaw (rad)
        self.is_blocked = False
        self.default_takeoff_velocity = 0.5  # param hlCommander.vtoff, L112
        self.default_landing_velocity = 0.5  # param hlCommander.vland, L113
        self.trajectory_memory = bytearray(TRAJECTORY_MEMORY_SIZE)  # L89, zero-initialised
        self.trajectory_descriptions = [TrajectoryDescription()
                                        for _ in range(NUM_TRAJECTORY_DEFINITIONS)]  # L90
        self.uploaded_trajectory = PiecewiseTraj()  # the static `trajectory` (L104)

    # ------------------------------------------------------------------ setpoint generation
    def get_setpoint(self, state_pos, state_vel, state_yaw_deg: float, tick: int,
                     t: float) -> Setpoint | None:
        """crtpCommanderHighLevelGetSetpoint (L345-412). Returns the new setpoint, or None when
        the commander does not update it this tick (not a 100 Hz tick, or disabled)."""
        if tick % (RATE_MAIN_LOOP // RATE_HL_COMMANDER) != 0:
            return None
        ev = self.planner.current_goal(t)
        if self.planner.is_disabled() or self.planner.is_stopped():
            self.pos = np.array(state_pos, dtype=float)
            self.vel = np.array(state_vel, dtype=float)
            self.yaw = math.radians(state_yaw_deg)
            if self.planner.is_stopped():
                return Setpoint.null()  # stopped: wants the motors off
            return None
        if ev.is_valid():
            sp = Setpoint(
                position=tuple(ev.pos), yaw_deg=math.degrees(ev.yaw),
                velocity=tuple(ev.vel), acceleration=tuple(ev.acc), jerk=tuple(ev.jerk),
                attitude_rate=tuple(math.degrees(w) for w in ev.omega),
                mode=HL_SETPOINT_MODE)
            self.pos, self.vel, self.yaw = ev.pos.copy(), ev.vel.copy(), ev.yaw
            return sp
        self.planner.disable()  # invalid eval while active: programming error, L407-411
        return None

    # ------------------------------------------------------------------ commands
    def takeoff(self, height: float, duration: float, t: float, yaw: float = 0.0,
                use_current_yaw: bool = False) -> int:
        """takeoff2 (L511-531). cflib's takeoff(h, T, yaw=None) sets use_current_yaw."""
        if self.is_blocked:
            return EBUSY
        hover_yaw = self.yaw if use_current_yaw else yaw
        return self.planner.takeoff(self.pos, self.yaw, height, hover_yaw, duration, t)

    def takeoff_with_velocity(self, height: float, velocity: float, relative: bool, t: float,
                              yaw: float = 0.0, use_current_yaw: bool = True) -> int:
        """takeoff_with_velocity (L533-560)."""
        if self.is_blocked:
            return EBUSY
        hover_yaw = self.yaw if use_current_yaw else yaw
        if relative:
            height += self.pos[2]
        v = velocity if velocity > 0 else self.default_takeoff_velocity
        duration = abs(height - self.pos[2]) / v
        return self.planner.takeoff(self.pos, self.yaw, height, hover_yaw, duration, t)

    def land(self, height: float, duration: float, t: float, yaw: float = 0.0,
             use_current_yaw: bool = False) -> int:
        """land2 (L579-599)."""
        if self.is_blocked:
            return EBUSY
        hover_yaw = self.yaw if use_current_yaw else yaw
        return self.planner.land(self.pos, self.yaw, height, hover_yaw, duration, t)

    def land_with_velocity(self, height: float, velocity: float, relative: bool, t: float,
                           yaw: float = 0.0, use_current_yaw: bool = True) -> int:
        """land_with_velocity (L601-628)."""
        if self.is_blocked:
            return EBUSY
        hover_yaw = self.yaw if use_current_yaw else yaw
        if relative:
            height = self.pos[2] - height
        v = velocity if velocity > 0 else self.default_landing_velocity
        duration = abs(height - self.pos[2]) / v
        return self.planner.land(self.pos, self.yaw, height, hover_yaw, duration, t)

    def stop(self) -> int:
        """stop (L630-639): planner to IDLE, i.e. null setpoint, motors off. Never blocked."""
        self.planner.stop()
        return 0

    def go_to(self, x: float, y: float, z: float, yaw: float, duration: float, t: float,
              relative: bool = False, linear: bool = False) -> int:
        """go_to2 (L672-701); the legacy go_to (L641-670) is the same with linear = False.

        From IDLE/DISABLED the plan starts at the last known setpoint with zero acceleration and
        body rate (the static ``ev``); otherwise from the planner's current evaluation."""
        if self.is_blocked:
            return EBUSY
        hover_pos = np.array([x, y, z], dtype=float)
        if self.planner.is_disabled() or self.planner.is_stopped():
            ev = TrajEval(self.pos.copy(), self.vel.copy(), np.zeros(3), np.zeros(3),
                          np.zeros(3), self.yaw)
            return self.planner.go_to_from(ev, relative, linear, hover_pos, yaw, duration, t)
        return self.planner.go_to(relative, linear, hover_pos, yaw, duration, t)

    # ------------------------------------------------------------------ uploaded trajectories
    def trajectory_mem_size(self) -> int:
        """crtpCommanderHighLevelTrajectoryMemSize (L1042-1045)."""
        return len(self.trajectory_memory)

    def write_trajectory(self, offset: int, data: bytes) -> bool:
        """crtpCommanderHighLevelWriteTrajectory (L1047-1057), the MEM_TYPE_TRAJ write handler:
        all or nothing, refused (False) when offset + length exceeds the 4096-byte memory. The
        memory module replies EIO for a refused write (crtp_mem.c L237)."""
        offset, length = int(offset), len(data)
        if offset < 0 or offset + length > len(self.trajectory_memory):
            return False
        self.trajectory_memory[offset:offset + length] = data
        return True

    def read_trajectory(self, offset: int, length: int) -> bytes | None:
        """crtpCommanderHighLevelReadTrajectory (L1059-1068)."""
        offset, length = int(offset), int(length)
        if offset < 0 or offset + length > len(self.trajectory_memory):
            return None
        return bytes(self.trajectory_memory[offset:offset + length])

    def define_trajectory(self, trajectory_id: int, offset: int, n_pieces: int,
                          trajectory_type: int = TRAJECTORY_TYPE_POLY4D) -> int:
        """define_trajectory (L813-820): stores the description; no blocked check, no check of
        the memory bounds. ENOEXEC for an id >= 31."""
        _check_uint(trajectory_id, 8, "trajectory_id")
        _check_uint(offset, 32, "offset")
        _check_uint(n_pieces, 8, "n_pieces")
        if trajectory_id >= NUM_TRAJECTORY_DEFINITIONS:
            return ENOEXEC
        self.trajectory_descriptions[trajectory_id] = TrajectoryDescription(
            TRAJECTORY_LOCATION_MEM, int(trajectory_type), int(offset), int(n_pieces))
        return 0

    def is_trajectory_defined(self, trajectory_id: int) -> bool:
        """crtpCommanderHighLevelIsTrajectoryDefined (L1005-1011)."""
        return (trajectory_id < NUM_TRAJECTORY_DEFINITIONS and
                self.trajectory_descriptions[trajectory_id].location
                != TRAJECTORY_LOCATION_INVALID)

    def start_trajectory(self, trajectory_id: int, time_scale: float, relative_position: bool,
                         relative_yaw: bool, reversed: bool, t: float) -> int:
        """start_trajectory2 (L771-811), COMMAND_START_TRAJECTORY_2 as cflib >= protocol 10 sends.

        EBUSY while blocked. For a defined POLY4D trajectory: t_begin = now, the given time scale,
        the pieces read in place from the trajectory memory, then plan_start_trajectory from the
        last known setpoint position and yaw. An id that is undefined (or >= 31) is silently
        ignored and returns 0. Compressed trajectories are not replicated."""
        if self.is_blocked:
            return EBUSY
        _check_uint(trajectory_id, 8, "trajectory_id")
        if trajectory_id >= NUM_TRAJECTORY_DEFINITIONS:
            return 0
        desc = self.trajectory_descriptions[trajectory_id]
        if desc.location != TRAJECTORY_LOCATION_MEM:
            return 0
        if desc.type == TRAJECTORY_TYPE_POLY4D_COMPRESSED:
            if time_scale != 1 or reversed:
                return ENOEXEC  # L794-795
            raise NotImplementedError("compressed trajectories are not replicated")
        if desc.type != TRAJECTORY_TYPE_POLY4D:
            return 0
        end = desc.offset + desc.n_pieces * POLY4D_SIZE
        if desc.n_pieces == 0 or end > len(self.trajectory_memory):
            raise TrajectoryUndefinedBehaviour(
                f"trajectory {trajectory_id}: {desc.n_pieces} pieces at offset {desc.offset} "
                f"end at byte {end} (memory {len(self.trajectory_memory)} B); the firmware "
                "would read outside the trajectory memory")
        traj = self.uploaded_trajectory
        traj.t_begin = t
        traj.timescale = float(time_scale)
        traj.pieces = MemoryPieces(self.trajectory_memory, desc.offset, desc.n_pieces)
        return self.planner.start_trajectory(traj, reversed, relative_position, relative_yaw,
                                             self.pos.copy(), self.yaw)

    def block(self, do_block: bool) -> None:
        """crtpCommanderBlock (L929-949): a newly blocked commander stops a running plan."""
        if do_block and not self.is_blocked:
            if not self.planner.is_disabled() and not self.planner.is_stopped():
                self.planner.stop()
        self.is_blocked = do_block

    # ------------------------------------------------------------------ status
    @property
    def state(self) -> TrajectoryState:
        return self.planner.state

    def is_trajectory_finished(self, t: float) -> bool:
        """crtpCommanderHighLevelIsTrajectoryFinished (L1075-1078)."""
        return self.planner.is_finished(t)


def _check_uint(value, bits: int, name: str) -> None:
    """The CRTP packet carries these fields as uint8/uint32 (cflib packs them with struct, which
    raises for out-of-range values); reject what could not be sent."""
    if int(value) != value or not 0 <= int(value) < (1 << bits):
        raise ValueError(f"{name}={value} does not fit a uint{bits}_t packet field")
