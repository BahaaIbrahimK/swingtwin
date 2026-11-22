"""Replica of the motor command path, run every 1 kHz stabilizer tick (stabilizer.c controlMotors):

    legacy mixer (power_distribution_quadrotor.c powerDistributionLegacy)
 -> battery compensation (stabilizer.c batteryCompensation + motors.c motorsCompensateBatteryVoltage)
 -> cap: equal reduction of all motors + idle floor (powerDistributionCap, capMinThrust)
 -> DShot throttle = ratio >> 5, values below 47 sent as 0 (motors.c)

C integer conversions (float -> int16/int32 truncation toward zero) are reproduced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import PowerDistributionConstants

UINT16_MAX = 65535


def _trunc(x: float) -> int:
    """C float -> integer conversion: truncation toward zero."""
    return int(math.trunc(x))


def legacy_mixer(thrust: float, roll: int, pitch: int, yaw: int) -> list[int]:
    """powerDistributionLegacy. ``roll/pitch/yaw`` are the int16 control outputs, ``yaw`` already
    negated by the controller; pitch uses the legacy sign (positive = nose up)."""
    r = _trunc(roll / 2.0)  # int16_t r = control->roll / 2.0f;
    p = _trunc(pitch / 2.0)
    return [
        _trunc(thrust - r + p + yaw),
        _trunc(thrust - r - p - yaw),
        _trunc(thrust + r - p + yaw),
        _trunc(thrust + r + p - yaw),
    ]


def vmotor_to_thrust(vm, coeffs) -> np.ndarray:
    c0, c1, c2, c3 = coeffs
    vm = np.asarray(vm, dtype=float)
    return c0 + vm * (c1 + vm * (c2 + vm * c3))


def thrust_to_vmotor(thrust: float, coeffs) -> float:
    """Real root of the cubic thrust(Vm) = thrust, exactly as motors.c computes it."""
    c0, c1, c2, c3 = coeffs
    p = -c2 / (3.0 * c3)
    q = p**3 + (c2 * c1 - 3.0 * c3 * (c0 - thrust)) / (6.0 * c3 * c3)
    r = c1 / (3.0 * c3)
    qrp = math.sqrt(q * q + (r - p * p) ** 3)
    return float(np.cbrt(q + qrp) + np.cbrt(q - qrp) + p)


@dataclass
class MotorOutput:
    mixed: list[int]  # pre-compensation, PWM-like units (the "thrust command" per motor)
    compensated: list[int]  # motor.m*req: post-compensation, pre-cap
    ratio: list[int]  # motor.m1..m4: final uint16 ratios
    dshot: list[int]  # 11-bit DShot throttle actually sent to the ESCs
    capped: bool


class PowerDistribution:
    def __init__(self, consts: PowerDistributionConstants | None = None):
        self.c = consts or PowerDistributionConstants()
        self.supply_voltage = self.c.battery_initial_voltage

    def settle_battery_filter(self, vbat: float) -> None:
        """Start with the battery filter converged (the drone has been powered for a while)."""
        self.supply_voltage = vbat

    def compensate(self, i_thrust: float, supply_voltage: float) -> float:
        """motorsCompensateBatteryVoltage for one motor."""
        c = self.c
        if not c.battery_compensation:
            return i_thrust
        if supply_voltage < 2.0:
            return 0.0
        thrust = (i_thrust / 65535.0) * c.thrust_max
        if thrust < c.thrust_min:
            return 0.0
        vm = thrust_to_vmotor(thrust, c.vmotor2thrust)
        return UINT16_MAX * (vm / supply_voltage)

    def step(self, thrust: float, roll: int, pitch: int, yaw: int, vbat: float) -> MotorOutput:
        c = self.c
        mixed = legacy_mixer(thrust, roll, pitch, yaw)
        # battery compensation with the firmware's first-order voltage filter
        self.supply_voltage += c.battery_filter_gain * (vbat - self.supply_voltage)
        comp = [_trunc(self.compensate(m, self.supply_voltage)) for m in mixed]
        # cap: reduce all motors equally if any exceeds UINT16_MAX, then the idle floor
        highest = max(0, max(comp))
        reduction = highest - UINT16_MAX if highest > UINT16_MAX else 0
        ratio = []
        for v in comp:
            capped_upper = v - reduction
            ratio.append(c.idle_thrust if capped_upper < c.idle_thrust else int(capped_upper))
        dshot = []
        for rt in ratio:
            d = rt >> 5
            dshot.append(0 if d < c.dshot_min_throttle - 1 else d)
        return MotorOutput(mixed, comp, ratio, dshot, reduction > 0)
