"""Default firmware constants of the Crazyflie 2.1 Brushless, release 2026.08 (commit 54f31e2).

Every value is copied from the C source; the comment gives the file and line. ``docs/
firmware_facts.md`` has permalinks. Many are run-time parameters on the real drone (e.g.
``posCtlPid.xVelMax``); the twin may change them, so they are fields, not module constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class PidGains:
    kp: float
    ki: float
    kd: float
    kff: float = 0.0
    i_limit: float | None = None  # None: keep pidInit's DEFAULT_PID_INTEGRATION_LIMIT (5000)


@dataclass(frozen=True)
class ControllerPidConstants:
    # loop rates, stabilizer_types.h L364-377
    main_rate_hz: int = 1000
    attitude_rate_hz: int = 500
    position_rate_hz: int = 100
    # attitude + rate PIDs, platform_defaults_cf21bl.h L77-111; integral limits applied in
    # attitude_pid_controller.c L118-131
    roll_rate: PidGains = PidGains(200.0, 400.0, 2.5, 0.0, 33.3)
    pitch_rate: PidGains = PidGains(200.0, 400.0, 2.5, 0.0, 33.3)
    yaw_rate: PidGains = PidGains(120.0, 16.7, 0.0, 0.0, 166.7)
    roll: PidGains = PidGains(6.0, 3.0, 0.0, 0.0, 20.0)
    pitch: PidGains = PidGains(6.0, 3.0, 0.0, 0.0, 20.0)
    yaw: PidGains = PidGains(6.0, 1.0, 0.35, 0.0, 360.0)
    attitude_d_filter: bool = False  # ATTITUDE_LPF_ENABLE, platform_defaults.h
    rate_d_filter: bool = False  # ATTITUDE_RATE_LPF_ENABLE
    # position + velocity PIDs, platform_defaults_cf21bl.h L113-156 (no integral limits set)
    pos_x: PidGains = PidGains(2.0, 0.0, 0.0)
    pos_y: PidGains = PidGains(2.0, 0.0, 0.0)
    pos_z: PidGains = PidGains(2.0, 0.5, 0.0)
    vel_x: PidGains = PidGains(25.0, 1.0, 0.0)
    vel_y: PidGains = PidGains(25.0, 1.0, 0.0)
    vel_z: PidGains = PidGains(25.0, 15.0, 0.0)
    # D-filters on pos/vel PIDs, platform_defaults.h L122-145 (no effect while kd = 0)
    pos_filter_cutoff_hz: float = 20.0
    vel_filter_cutoff_hz: float = 20.0
    # limits and thrust mapping, position_controller_pid.c L61-70, cf21bl.h L133-156
    r_limit_deg: float = 20.0
    p_limit_deg: float = 20.0
    rp_limit_overhead: float = 1.10
    x_vel_max: float = 1.0
    y_vel_max: float = 1.0
    z_vel_max: float = 1.0
    vel_max_overhead: float = 1.10
    thrust_base: float = 30000.0  # PID_VEL_THRUST_BASE (Brushless; CF2 uses 36000)
    thrust_min: float = 20000.0  # PID_VEL_THRUST_MIN
    thrust_scale: float = 1000.0


@dataclass(frozen=True)
class PowerDistributionConstants:
    thrust_max: float = 0.2  # N per motor, THRUST_MAX (Kconfig 200 mN), cf21bl.h L62-63
    thrust_min: float = 0.02136263065537499  # N per motor, THRUST_MIN, cf21bl.h L61
    # thrust [N] = c0 + c1 Vm + c2 Vm^2 + c3 Vm^3, Vm motor voltage, cf21bl.h L68-71
    vmotor2thrust: tuple[float, float, float, float] = (
        -0.014058926705279723,
        0.04265273261724981,
        0.0018327760144017432,
        0.0020576974784587178,
    )
    battery_compensation: bool = True  # CONFIG_ENABLE_THRUST_BAT_COMPENSATED (default y)
    battery_filter_gain: float = 0.01  # stabilizer.c batteryCompensation, b = 0.01 per 1 kHz tick
    battery_initial_voltage: float = 4.2  # stabilizer.c: static float supplyVoltage = 4.2
    idle_thrust: int = 7000  # CONFIG_MOTORS_DEFAULT_IDLE_THRUST (arming required)
    dshot_min_throttle: int = 48  # motors.h DSHOT_MIN_THROTTLE


@dataclass(frozen=True)
class FirmwareConstants:
    controller: ControllerPidConstants = field(default_factory=ControllerPidConstants)
    power: PowerDistributionConstants = field(default_factory=PowerDistributionConstants)

    def with_params(self, **controller_changes) -> "FirmwareConstants":
        """Return a copy with run-time controller parameters changed (e.g. x_vel_max=0.5)."""
        return replace(self, controller=replace(self.controller, **controller_changes))
