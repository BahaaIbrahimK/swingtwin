"""Sensor models that produce the values the real Crazyflie logs, with the same processing.

* IMU: specific force (g) and body rate (deg/s) sampled at 1 kHz, optional white noise, then the
  firmware's lpf2p filters (30 Hz acc, 80 Hz gyro). The filtered values feed both the log and
  the rate controller, as on the drone.
* RPM: bidirectional-DShot telemetry. The ESC reports the electrical period in a 9-bit mantissa
  / 3-bit exponent format; the firmware computes rpm = 1e7 / period_us (12 poles). This model
  reproduces that quantisation.
* State estimate: true state plus optional noise (a stand-in for the on-board Kalman filter
  fusing Loco ranging; its real error statistics are measured in P0).

Noise defaults are zero; experiments set them explicitly and record the values used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from twin_core.firmware.controller_pid import EstimatedState
from twin_core.firmware.filters import Lpf2p, Lpf2pVec
from twin_core.models.rotation import quat_to_euler_rpy

from .log_schema import G_FIRMWARE


def lpf_white_noise_gain(sample_freq: float, cutoff_freq: float, n: int = 4000) -> float:
    """Std of the lpf2p output for unit-std white input: sqrt(sum h[k]^2) of its impulse response."""
    f = Lpf2p(sample_freq, cutoff_freq)
    h = [f.apply(1.0)] + [f.apply(0.0) for _ in range(n - 1)]
    return float(np.sqrt(np.sum(np.square(h))))


@dataclass(frozen=True)
class SensorNoise:
    acc_g: float = 0.0  # std of white noise per 1 kHz sample, before the 30 Hz filter (g)
    gyro_dps: float = 0.0  # std per 1 kHz sample, before the 80 Hz filter (deg/s)
    rpm_fraction: float = 0.0  # relative std of the rotor speed seen by the ESC
    position_m: float = 0.0  # std of the slowly varying position-estimate error (m)
    position_tau_s: float = 1.0  # correlation time of that error (s)
    velocity_mps: float = 0.0  # std of white velocity-estimate noise (m/s)
    vbat_v: float = 0.0  # std of the battery-voltage reading (V)

    @classmethod
    def from_logged(cls, acc_g: float = 0.0, gyro_dps: float = 0.0, **others) -> "SensorNoise":
        """Specify noise as the std you measure in the *logged* (filtered) data of a hover.

        The pre-filter 1 kHz noise is scaled so the firmware's lpf2p output has exactly that std.
        """
        return cls(acc_g=acc_g / lpf_white_noise_gain(1000.0, 30.0),
                   gyro_dps=gyro_dps / lpf_white_noise_gain(1000.0, 80.0), **others)


# ASSUMED in-flight noise until P0 measures the real values in a hover (logged std):
#   acc 0.03 g (0.3 m/s^2, the proposal's conservative figure), gyro 1.0 deg/s,
#   ESC rpm jitter 0.3 %, Loco/EKF position error 3 cm with 0.5 s correlation,
#   velocity 2 cm/s, battery reading 10 mV.
ASSUMED_INFLIGHT_NOISE = SensorNoise.from_logged(
    acc_g=0.03, gyro_dps=1.0, rpm_fraction=0.003, position_m=0.03, position_tau_s=0.5,
    velocity_mps=0.02, vbat_v=0.01)

# Measured on the Crazyflie 2.1 Brushless "C1" in the laboratory on 2026-11-29
# (experiments/lab_noise_analysis.py: static recording static_172506 on the take-off box, motors off,
# and hover hover_162215 without payload; data/raw/session_2026-11-29). Hover IMU and rotor values
# are upper bounds (they keep any real motion above 10 Hz).
MEASURED_C1_NOISE = SensorNoise.from_logged(
    acc_g=0.005243, gyro_dps=1.446, rpm_fraction=0.006384, position_m=0.03211,
    position_tau_s=0.7574, velocity_mps=0.02801, vbat_v=0.001622)

NOISE_PRESETS = {"none": SensorNoise(), "assumed_inflight": ASSUMED_INFLIGHT_NOISE,
                 "measured_c1": MEASURED_C1_NOISE}


class ImuModel:
    def __init__(self, noise: SensorNoise, rng: np.random.Generator, rate_hz: float = 1000.0,
                 acc_cutoff_hz: float = 30.0, gyro_cutoff_hz: float = 80.0):
        self.noise = noise
        self.rng = rng
        self.acc_filter = Lpf2pVec(rate_hz, acc_cutoff_hz)
        self.gyro_filter = Lpf2pVec(rate_hz, gyro_cutoff_hz)
        self.acc_g = [0.0, 0.0, 1.0]
        self.gyro_dps = [0.0, 0.0, 0.0]

    def settle(self, specific_force_body, omega_body) -> None:
        self.acc_g = self.acc_filter.reset(np.asarray(specific_force_body) / G_FIRMWARE)
        self.gyro_dps = self.gyro_filter.reset(np.degrees(omega_body))

    def update(self, specific_force_body, omega_body):
        acc = np.asarray(specific_force_body) / G_FIRMWARE
        gyro = np.degrees(omega_body)
        if self.noise.acc_g > 0:
            acc = acc + self.rng.normal(0.0, self.noise.acc_g, 3)
        if self.noise.gyro_dps > 0:
            gyro = gyro + self.rng.normal(0.0, self.noise.gyro_dps, 3)
        self.acc_g = self.acc_filter.apply(acc)
        self.gyro_dps = self.gyro_filter.apply(gyro)
        return self.acc_g, self.gyro_dps


def dshot_rpm(omega_rad_s: float) -> int:
    """Mechanical rpm as the firmware decodes it from a bidirectional-DShot telemetry frame."""
    rpm_true = omega_rad_s * 60.0 / (2.0 * np.pi)
    if rpm_true < 100.0:  # period too long to encode: the ESC reports "stopped"
        return 0
    period = int(1e7 / rpm_true)  # electrical period in microseconds (12-pole motor)
    exponent = 0
    while period >= 512:  # 9-bit mantissa
        period >>= 1
        exponent += 1
    period_q = period << exponent
    return min(int(1e7 // period_q), 65534)  # uint16, 65535 is reserved for "invalid"


class RpmSensor:
    def __init__(self, noise: SensorNoise, rng: np.random.Generator):
        self.noise, self.rng = noise, rng

    def read(self, omega) -> list[int]:
        omega = np.asarray(omega, dtype=float)
        if self.noise.rpm_fraction > 0:
            omega = omega * (1.0 + self.rng.normal(0.0, self.noise.rpm_fraction, omega.shape))
        return [dshot_rpm(w) for w in omega]


class StateEstimatorModel:
    def __init__(self, noise: SensorNoise, rng: np.random.Generator, dt: float):
        self.noise, self.rng, self.dt = noise, rng, dt
        self.pos_error = np.zeros(3)

    def update(self, position, velocity, quat) -> EstimatedState:
        n = self.noise
        if n.position_m > 0:  # first-order Gauss-Markov error with stationary std position_m
            a = np.exp(-self.dt / n.position_tau_s)
            self.pos_error = a * self.pos_error + n.position_m * np.sqrt(1 - a * a) * \
                self.rng.normal(size=3)
        vel = np.asarray(velocity)
        if n.velocity_mps > 0:
            vel = vel + self.rng.normal(0.0, n.velocity_mps, 3)
        roll, pitch, yaw = np.degrees(quat_to_euler_rpy(quat))
        return EstimatedState(position=tuple(np.asarray(position) + self.pos_error),
                              velocity=tuple(vel), roll_deg=float(roll),
                              pitch_deg=float(-pitch),  # legacy sign: positive = nose up
                              yaw_deg=float(yaw))
