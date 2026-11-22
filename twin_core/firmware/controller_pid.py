"""Replica of the Crazyflie PID controller (firmware 2026.08):
controller_pid.c (controllerPid), position_controller_pid.c (positionController,
velocityController) and attitude_pid_controller.c.

Units and signs are the firmware's, because this code *is* the firmware path:
  * state attitude in degrees, pitch in the legacy sign (positive = nose up),
  * gyro in deg/s (body, right-handed); the rate loop negates gyro.y,
  * thrust in PWM-like units (0..65535), roll/pitch/yaw commands as int16.

Setpoint modes follow stabilizer_types.h (stab_mode_t: disable / abs / velocity). The high-level
commander uses x/y/z/yaw = abs; its "null setpoint" (all modes disable, thrust 0) cuts the motors;
the supervisor's level-out override uses x/y = disable, roll/pitch = abs, yaw = velocity. A change
of the setpoint mode resets every PID (controller_pid.c L66-83), e.g. at take-off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from .constants import ControllerPidConstants, PidGains
from .pid import Pid

INT16_MAX = 32767
UINT16_MAX = 65535


def saturate_signed_int16(x: float) -> int:
    """attitude_pid_controller.c saturateSignedInt16 (then the implicit int16 conversion)."""
    if x > INT16_MAX:
        return INT16_MAX
    if x < -INT16_MAX:
        return -INT16_MAX
    return int(math.trunc(x))


def cap_angle(angle: float) -> float:
    """controller_pid.c capAngle: wrap to [-180, 180]."""
    result = angle
    while result > 180.0:
        result -= 360.0
    while result < -180.0:
        result += 360.0
    return result


def _constrain(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# stab_mode_t, stabilizer_types.h L245-259
STAB_DISABLE, STAB_ABS, STAB_VELOCITY = 0, 1, 2


class SetpointMode(NamedTuple):
    """setpoint_mode_t (stabilizer_types.h): one stab_mode_t per axis."""

    x: int = STAB_DISABLE
    y: int = STAB_DISABLE
    z: int = STAB_DISABLE
    roll: int = STAB_DISABLE
    pitch: int = STAB_DISABLE
    yaw: int = STAB_DISABLE
    quat: int = STAB_DISABLE


# the modes set by the high-level commander (crtp_commander_high_level.c L385-391)
ABS_POSITION_MODE = SetpointMode(STAB_ABS, STAB_ABS, STAB_ABS, STAB_DISABLE, STAB_DISABLE,
                                 STAB_ABS, STAB_DISABLE)


@dataclass
class Setpoint:
    """setpoint_t (stabilizer_types.h L261-275), the fields the PID controller can read.

    ``Setpoint(position, yaw_deg)`` is an absolute-position setpoint, as the high-level
    commander sends; ``Setpoint.null()`` is the zero setpoint that cuts the motors."""

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m, world
    yaw_deg: float = 0.0  # attitude.yaw
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s
    acceleration: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s^2 (unused by the PID)
    jerk: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s^3 (unused by the PID)
    roll_deg: float = 0.0  # attitude.roll
    pitch_deg: float = 0.0  # attitude.pitch (legacy sign)
    attitude_rate: tuple[float, float, float] = (0.0, 0.0, 0.0)  # deg/s
    thrust: float = 0.0
    velocity_body: bool = False
    mode: SetpointMode = field(default_factory=lambda: ABS_POSITION_MODE)
    timestamp: int = 0  # ms, stamped by the commander when the setpoint is set

    @staticmethod
    def null() -> "Setpoint":
        """The zero-initialised setpoint: every mode disable, thrust 0 (commander.c L41-44)."""
        return Setpoint(mode=SetpointMode())


@dataclass
class EstimatedState:
    """What the controller reads from the on-board estimator (state_t)."""

    position: tuple[float, float, float]  # m, world
    velocity: tuple[float, float, float]  # m/s, world
    roll_deg: float
    pitch_deg: float  # legacy sign: positive = nose up
    yaw_deg: float


@dataclass
class Control:
    thrust: float = 0.0  # PWM-like units
    roll: int = 0
    pitch: int = 0
    yaw: int = 0  # already negated, ready for the mixer


class ControllerPid:
    def __init__(self, consts: ControllerPidConstants | None = None):
        self.c = c = consts or ControllerPidConstants()
        att_dt = 1.0 / c.attitude_rate_hz
        pos_dt = 1.0 / c.position_rate_hz

        def att_pid(g: PidGains, filt: bool, cutoff: float) -> Pid:
            p = Pid(g.kp, g.ki, g.kd, g.kff, att_dt, c.attitude_rate_hz, cutoff, filt)
            if g.i_limit is not None:
                p.i_limit = g.i_limit
            return p

        def pos_pid(g: PidGains, cutoff: float) -> Pid:
            return Pid(g.kp, g.ki, g.kd, g.kff, pos_dt, c.position_rate_hz, cutoff, True)

        self.pid_roll_rate = att_pid(c.roll_rate, c.rate_d_filter, 30.0)
        self.pid_pitch_rate = att_pid(c.pitch_rate, c.rate_d_filter, 30.0)
        self.pid_yaw_rate = att_pid(c.yaw_rate, c.rate_d_filter, 30.0)
        self.pid_roll = att_pid(c.roll, c.attitude_d_filter, 15.0)
        self.pid_pitch = att_pid(c.pitch, c.attitude_d_filter, 15.0)
        self.pid_yaw = att_pid(c.yaw, c.attitude_d_filter, 15.0)
        self.pid_x = pos_pid(c.pos_x, c.pos_filter_cutoff_hz)
        self.pid_y = pos_pid(c.pos_y, c.pos_filter_cutoff_hz)
        self.pid_z = pos_pid(c.pos_z, c.pos_filter_cutoff_hz)
        self.pid_vx = pos_pid(c.vel_x, c.vel_filter_cutoff_hz)
        self.pid_vy = pos_pid(c.vel_y, c.vel_filter_cutoff_hz)
        self.pid_vz = pos_pid(c.vel_z, c.vel_filter_cutoff_hz)

        self.att_desired = [0.0, 0.0, 0.0]  # roll, pitch (legacy), yaw; deg
        self.rate_desired = [0.0, 0.0, 0.0]  # deg/s
        self.actuator_thrust = 0.0
        self.control = Control()
        self._pos_dt = pos_dt
        self._previous_mode = SetpointMode()  # zero-initialised static, controller_pid.c L68

    # ------------------------------------------------------------------ resets
    def reinitialize(self, state: EstimatedState) -> None:
        """controllerPidReinitialize (controller_pid.c L43-50): reset every PID and D-filter to
        the current state; the desired roll/pitch become the current attitude."""
        for pid, actual in ((self.pid_x, state.position[0]), (self.pid_y, state.position[1]),
                            (self.pid_z, state.position[2]), (self.pid_vx, 0.0),
                            (self.pid_vy, 0.0), (self.pid_vz, 0.0)):
            pid.reset(actual)
            pid.filter_reset()  # positionControllerResetAllfilters
        for pid, actual in ((self.pid_roll, state.roll_deg), (self.pid_pitch, state.pitch_deg),
                            (self.pid_yaw, state.yaw_deg), (self.pid_roll_rate, 0.0),
                            (self.pid_pitch_rate, 0.0), (self.pid_yaw_rate, 0.0)):
            pid.reset(actual)
        self.att_desired[0] = state.roll_deg
        self.att_desired[1] = state.pitch_deg

    def initialize_hover(self, state: EstimatedState, hover_thrust: float,
                         mode: SetpointMode = ABS_POSITION_MODE) -> None:
        """Start as if the drone had been hovering steadily under the high-level commander: PIDs
        reset at the current state, the z-velocity integrator holding ``hover_thrust`` (what it
        converges to in flight), and the previous setpoint mode already absolute-position."""
        self.reinitialize(state)
        c = self.c
        self.pid_vz.integ = (hover_thrust - c.thrust_base) / c.thrust_scale / c.vel_z.ki
        self.att_desired = [0.0, 0.0, state.yaw_deg]
        self.actuator_thrust = hover_thrust
        self.control = Control(thrust=hover_thrust)
        self._previous_mode = mode

    def _setpoint_mode_changed(self, setpoint: Setpoint) -> bool:
        """setpointModeChanged, controller_pid.c L66-72."""
        changed = setpoint.mode != self._previous_mode
        self._previous_mode = setpoint.mode
        return changed

    # ------------------------------------------------------------------ one stabilizer tick
    def step(self, tick: int, setpoint: Setpoint, state: EstimatedState,
             gyro_deg: tuple[float, float, float]) -> Control:
        """controllerPid for stabilizer tick ``tick`` (the firmware counter starts at 1)."""
        c = self.c
        att_every = c.main_rate_hz // c.attitude_rate_hz
        pos_every = c.main_rate_hz // c.position_rate_hz
        mode = setpoint.mode

        if self._setpoint_mode_changed(setpoint):
            self.reinitialize(state)  # "To prevent control bump", L81-83

        if tick % att_every == 0:  # yaw setpoint, L85-113 (quaternion mode not supported)
            if mode.yaw == STAB_VELOCITY:
                self.att_desired[2] = cap_angle(self.att_desired[2]
                                                + setpoint.attitude_rate[2] / c.attitude_rate_hz)
            elif mode.yaw == STAB_ABS:
                self.att_desired[2] = setpoint.yaw_deg
            self.att_desired[2] = cap_angle(self.att_desired[2])

        if tick % pos_every == 0:
            self._position_controller(setpoint, state)

        if tick % att_every == 0:
            if mode.z == STAB_DISABLE:  # manual thrust, L121-123
                self.actuator_thrust = setpoint.thrust
            if mode.x == STAB_DISABLE or mode.y == STAB_DISABLE:  # manual roll/pitch, L124-127
                self.att_desired[0] = setpoint.roll_deg
                self.att_desired[1] = setpoint.pitch_deg
            r_des, p_des, y_des = self.att_desired
            self.pid_roll.desired = r_des
            self.rate_desired[0] = self.pid_roll.update(state.roll_deg)
            self.pid_pitch.desired = p_des
            self.rate_desired[1] = self.pid_pitch.update(state.pitch_deg)
            self.pid_yaw.desired = y_des
            self.rate_desired[2] = self.pid_yaw.update(state.yaw_deg, is_yaw_angle=True)
            if mode.roll == STAB_VELOCITY:  # rate override, L133-139
                self.rate_desired[0] = setpoint.attitude_rate[0]
            if mode.pitch == STAB_VELOCITY:
                self.rate_desired[1] = setpoint.attitude_rate[1]

            gx, gy, gz = gyro_deg
            self.pid_roll_rate.desired = self.rate_desired[0]
            roll_out = saturate_signed_int16(self.pid_roll_rate.update(gx))
            self.pid_pitch_rate.desired = self.rate_desired[1]
            pitch_out = saturate_signed_int16(self.pid_pitch_rate.update(-gy))
            self.pid_yaw_rate.desired = self.rate_desired[2]
            yaw_out = saturate_signed_int16(self.pid_yaw_rate.update(gz))
            self.control.roll, self.control.pitch, self.control.yaw = roll_out, pitch_out, -yaw_out

        self.control.thrust = self.actuator_thrust
        if self.control.thrust == 0:
            self.control = Control()
            self.reinitialize(state)
            self.att_desired[2] = state.yaw_deg
        return self.control

    # ------------------------------------------------------------------ position_controller_pid.c
    def _position_controller(self, setpoint: Setpoint, state: EstimatedState) -> None:
        c = self.c
        self.pid_x.output_limit = c.x_vel_max * c.vel_max_overhead
        self.pid_y.output_limit = c.y_vel_max * c.vel_max_overhead
        self.pid_z.output_limit = max(c.z_vel_max, 0.5) * c.vel_max_overhead

        yaw = math.radians(state.yaw_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        sp = setpoint.position
        setp_body_x = sp[0] * cy + sp[1] * sy
        setp_body_y = -sp[0] * sy + sp[1] * cy
        st_body_x = state.position[0] * cy + state.position[1] * sy
        st_body_y = -state.position[0] * sy + state.position[1] * cy

        mode = setpoint.mode
        gvx, gvy, gvz = setpoint.velocity
        vx_sp, vy_sp, vz_sp = gvx, gvy, gvz  # position_controller_pid.c L211-231
        if mode.x == STAB_ABS:
            self.pid_x.desired = setp_body_x
            vx_sp = self.pid_x.update(st_body_x)
        elif not setpoint.velocity_body:
            vx_sp = gvx * cy + gvy * sy
        if mode.y == STAB_ABS:
            self.pid_y.desired = setp_body_y
            vy_sp = self.pid_y.update(st_body_y)
        elif not setpoint.velocity_body:
            vy_sp = gvy * cy - gvx * sy
        if mode.z == STAB_ABS:
            self.pid_z.desired = sp[2]
            vz_sp = self.pid_z.update(state.position[2])
        self._velocity_controller(vx_sp, vy_sp, vz_sp, state, cy, sy)

    def _velocity_controller(self, vx_sp, vy_sp, vz_sp, state, cy, sy) -> None:
        c = self.c
        self.pid_vx.output_limit = c.p_limit_deg * c.rp_limit_overhead
        self.pid_vy.output_limit = c.r_limit_deg * c.rp_limit_overhead
        self.pid_vz.output_limit = (UINT16_MAX // 2) / c.thrust_scale

        vel = state.velocity
        st_body_vx = vel[0] * cy + vel[1] * sy
        st_body_vy = -vel[0] * sy + vel[1] * cy

        self.pid_vx.desired = vx_sp
        pitch = -self.pid_vx.update(st_body_vx)
        self.pid_vy.desired = vy_sp
        roll = -self.pid_vy.update(st_body_vy)
        self.att_desired[0] = _constrain(roll, -c.r_limit_deg, c.r_limit_deg)
        self.att_desired[1] = _constrain(pitch, -c.p_limit_deg, c.p_limit_deg)

        self.pid_vz.desired = vz_sp
        thrust_raw = self.pid_vz.update(vel[2])
        thrust = thrust_raw * c.thrust_scale + c.thrust_base
        if thrust < c.thrust_min:
            thrust = c.thrust_min
        self.actuator_thrust = _constrain(thrust, 0.0, float(UINT16_MAX))
