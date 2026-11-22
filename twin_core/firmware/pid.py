"""Replica of the firmware's generic PID (``src/utils/src/pid.c``: pidInit, pidUpdate, pidReset).

Derivative on the measurement (no derivative kick), explicit-Euler integral clamped to
+/-iLimit, feed-forward on the desired value, output clamped to +/-outputLimit. A limit of 0
means "no limit", exactly as in the C code. Float64 instead of the firmware's float32.
"""

from __future__ import annotations

import math

from .filters import Lpf2p

DEFAULT_PID_INTEGRATION_LIMIT = 5000.0  # pid.h
DEFAULT_PID_OUTPUT_LIMIT = 0.0  # pid.h: 0 = no output limit


def _constrain(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


class Pid:
    def __init__(self, kp: float, ki: float, kd: float, kff: float, dt: float,
                 sampling_rate: float | None = None, cutoff_freq: float | None = None,
                 enable_d_filter: bool = False, desired: float = 0.0):
        self.kp, self.ki, self.kd, self.kff = kp, ki, kd, kff
        self.dt = dt
        self.desired = desired
        self.error = 0.0
        self.prev_measured = 0.0
        self.integ = 0.0
        self.deriv = 0.0
        self.out_p = self.out_i = self.out_d = self.out_ff = 0.0
        self.i_limit = DEFAULT_PID_INTEGRATION_LIMIT
        self.output_limit = DEFAULT_PID_OUTPUT_LIMIT
        self.enable_d_filter = enable_d_filter
        self.d_filter = Lpf2p(sampling_rate, cutoff_freq) if enable_d_filter else None

    def update(self, measured: float, is_yaw_angle: bool = False) -> float:
        output = 0.0
        self.error = self.desired - measured
        if is_yaw_angle:
            if self.error > 180.0:
                self.error -= 360.0
            elif self.error < -180.0:
                self.error += 360.0
        self.out_p = self.kp * self.error
        output += self.out_p

        delta = -(measured - self.prev_measured)
        if is_yaw_angle:
            if delta > 180.0:
                delta -= 360.0
            elif delta < -180.0:
                delta += 360.0
        if self.enable_d_filter:
            self.deriv = self.d_filter.apply(delta / self.dt)
        else:
            self.deriv = delta / self.dt
        if math.isnan(self.deriv):
            self.deriv = 0.0
        self.out_d = self.kd * self.deriv
        output += self.out_d

        self.integ += self.error * self.dt
        if self.i_limit != 0:
            self.integ = _constrain(self.integ, -self.i_limit, self.i_limit)
        self.out_i = self.ki * self.integ
        output += self.out_i

        self.out_ff = self.kff * self.desired
        output += self.out_ff

        if self.output_limit != 0:
            output = _constrain(output, -self.output_limit, self.output_limit)
        self.prev_measured = measured
        return output

    def filter_reset(self) -> None:
        """Re-initialise the D-term low-pass filter: filterReset (pid.c L205-211) calls
        lpf2pInit, which zeroes the delay elements. Called from
        positionControllerResetAllfilters (position_controller_pid.c L279-286)."""
        if self.enable_d_filter:
            self.d_filter.d1 = 0.0
            self.d_filter.d2 = 0.0

    def reset(self, actual: float) -> None:
        """pidReset: clear error, integral and derivative; remember the current measurement."""
        self.error = 0.0
        self.prev_measured = actual
        self.integ = 0.0
        self.deriv = 0.0
