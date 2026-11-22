"""Shared test fixtures.

The physics tests use a generic Crazyflie-sized vehicle so they check the equations, not any
particular parameter set. Tests of the real Crazyflie 2.1 Brushless values live with the
config file that holds them.
"""

import numpy as np
import pytest

from twin_core.models.params import PayloadParams, RotorLayout, VehicleParams


K_THRUST = 2.0e-8  # N/(rad/s)^2 of the generic test vehicle (pure quadratic thrust)
K_TORQUE = 0.006  # m, yaw torque per newton of thrust
OMEGA_REF = 4000.0


def make_vehicle(attach_offset=(0.0, 0.0, 0.0), body_drag=(0.0, 0.0, 0.0),
                 rotor_inertia=0.0) -> VehicleParams:
    layout = RotorLayout.x_config(
        0.05, ("front_right", "back_right", "back_left", "front_left"), (-1, 1, -1, 1)
    )
    c2 = K_THRUST * OMEGA_REF**2
    return VehicleParams(
        mass=0.040,
        inertia=(2.5e-5, 2.8e-5, 4.9e-5),
        layout=layout,
        omega_ref=OMEGA_REF,
        thrust_coeffs=(0.0, c2, 0.0),
        torque_coeffs=(0.0, K_TORQUE * c2, 0.0),
        motor_time_constant=0.02,
        max_rotor_speed=4000.0,
        attach_offset=attach_offset,
        body_drag=body_drag,
        rotor_inertia=rotor_inertia,
    )


def make_payload(pivot_damping=0.0, drag_coeff=0.0) -> PayloadParams:
    return PayloadParams(mass=0.012, cable_length=0.25, pivot_damping=pivot_damping,
                         drag_coeff=drag_coeff)


@pytest.fixture
def vehicle():
    return make_vehicle()


@pytest.fixture
def payload():
    return make_payload()


@pytest.fixture
def rng():
    return np.random.default_rng(20261017)
