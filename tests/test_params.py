import numpy as np
import pytest

from tests.conftest import K_THRUST, make_vehicle
from twin_core.models.params import GRAVITY, PayloadParams, RotorLayout, VehicleParams

# Crazyflie 2.1 Brushless thrust curve, arXiv 2603.05944 Eq. 9 (authors' unrounded coefficients)
BL_THRUST = (-0.0433191, 0.56176458, -0.23009526)


def brushless_like():
    layout = RotorLayout.x_config(0.05, ("front_right", "back_right", "back_left", "front_left"),
                                  (-1, 1, -1, 1))
    return VehicleParams(mass=0.044, inertia=(3.3e-5, 3.6e-5, 5.9e-5), layout=layout,
                         omega_ref=2900.0, thrust_coeffs=BL_THRUST,
                         torque_coeffs=(2.896e-4, 8.7032e-4, -3.396e-4),
                         motor_time_constant=0.05, max_rotor_speed=2900.0)


def test_quadratic_special_case_matches_kf_omega_squared():
    veh = make_vehicle()
    omega = np.array([500.0, 1500.0, 3000.0])
    np.testing.assert_allclose(veh.rotor_thrust(omega), K_THRUST * omega**2, rtol=1e-12)


def test_paper_thrust_curve_values():
    """Spot values derived in docs/firmware_facts.md: 0.289 N at full speed, 0.2 N at 21,661 rpm."""
    veh = brushless_like()
    assert veh.max_rotor_thrust == pytest.approx(0.2884, abs=5e-4)
    assert float(veh.rotor_thrust(21661 * 2 * np.pi / 60)) == pytest.approx(0.2001, abs=1e-3)


@pytest.mark.parametrize("make", [make_vehicle, brushless_like])
def test_thrust_inversion_round_trip(make):
    veh = make()
    f = np.linspace(0.01, 0.95 * veh.max_rotor_thrust, 50)
    np.testing.assert_allclose(veh.rotor_thrust(veh.rotor_speed_for_thrust(f)), f, rtol=1e-6)


def test_inversion_saturates_and_floors():
    veh = brushless_like()
    assert float(veh.rotor_speed_for_thrust(10.0)) == pytest.approx(veh.max_rotor_speed)
    assert float(veh.rotor_speed_for_thrust(-1.0)) == 0.0


def test_hover_speed_balances_weight():
    veh = brushless_like()
    w = veh.hover_rotor_speed(0.056)
    assert 4 * float(veh.rotor_thrust(w)) == pytest.approx(0.056 * GRAVITY, rel=1e-6)


def test_layout_rejects_wrong_spin_pattern():
    with pytest.raises(ValueError):
        RotorLayout.x_config(0.05, ("front_right", "back_right", "back_left", "front_left"),
                             (1, 1, 1, -1))


def test_payload_validation():
    with pytest.raises(ValueError):
        PayloadParams(mass=0.0, cable_length=0.25)
    with pytest.raises(ValueError):
        PayloadParams(mass=0.01, cable_length=0.25, pivot_damping=-1.0)
