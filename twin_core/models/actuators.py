"""ESC + motor model: the physical side of the motor command path (simulation truth).

DShot throttle d (0..2047) -> duty d/2047 -> motor voltage Vm = duty * Vbat
 -> steady-state thrust  f_ss = thrust_scale * thrust(Vm)   (firmware VMOTOR2THRUST cubic)
 -> steady-state rotor speed from the identified thrust curve (VehicleParams)
The first-order rotor lag towards that speed is part of the rigid-body dynamics.

Assumptions (see docs/firmware_facts.md, UNVERIFIED items 3-4): the ESC applies Vm in
proportion to the throttle, which is what the firmware's battery compensation assumes.
``thrust_scale`` = 1 makes the firmware's thrust model exact; calibration on hardware tells us
the real value (any gap shows up as a hover-thrust offset that the z integrator absorbs).
"""

from __future__ import annotations

import numpy as np

from twin_core.firmware.power_distribution import vmotor_to_thrust

from .params import VehicleParams

DSHOT_MAX_THROTTLE = 2047


class EscMotorModel:
    def __init__(self, vehicle: VehicleParams, vmotor2thrust, thrust_scale: float = 1.0):
        self.vehicle = vehicle
        self.coeffs = tuple(vmotor2thrust)
        self.thrust_scale = thrust_scale

    def steady_thrust(self, dshot, vbat: float) -> np.ndarray:
        vm = np.asarray(dshot, dtype=float) / DSHOT_MAX_THROTTLE * vbat
        return self.thrust_scale * np.maximum(vmotor_to_thrust(vm, self.coeffs), 0.0)

    def target_rotor_speed(self, dshot, vbat: float) -> np.ndarray:
        """Rotor speed (rad/s) each motor settles to for the given DShot throttles."""
        c0, c1, c2, c3 = self.coeffs
        inv = self.vehicle.rotor_speed_for_thrust_scalar
        out = []
        for d in dshot:  # scalar path of steady_thrust + rotor_speed_for_thrust (4 motors)
            vm = d / DSHOT_MAX_THROTTLE * vbat
            f = c0 + vm * (c1 + vm * (c2 + vm * c3))
            out.append(inv(self.thrust_scale * (f if f > 0.0 else 0.0)))
        return np.array(out)
