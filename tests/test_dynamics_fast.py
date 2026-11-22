"""The fast scalar code paths must compute exactly the tested equations.

``CoupledDynamics.derivatives`` (scalar), ``GroundContact.vehicle_state`` (scalar),
``VehicleParams.rotor_speed_for_thrust_scalar`` and ``EscMotorModel.target_rotor_speed`` are
checked against the vectorised reference implementations at random states. The low-speed thrust
branch is checked for continuity, for leaving the flight range untouched, and against the
firmware's arming RPM window.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import make_payload, make_vehicle
from twin_core.firmware.constants import FirmwareConstants
from twin_core.models.actuators import EscMotorModel
from twin_core.models.contact import GroundContact
from twin_core.models.dynamics import OMEGA, P, Q, S, SD, V, W, CoupledDynamics
from twin_core.models.params import load_config
from twin_core.models.rotation import quat_to_rotmat
from twin_core.sensors.models import dshot_rpm

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


def random_state(rng, z_mean=0.0):
    x = np.zeros(23)
    x[P] = rng.normal(size=3) + [0, 0, z_mean]
    x[V] = rng.normal(scale=0.5, size=3)
    q = rng.normal(size=4)
    x[Q] = q / np.linalg.norm(q)
    x[W] = rng.normal(scale=3.0, size=3)
    s = rng.normal(size=3)
    s[2] = -abs(s[2]) - 0.5
    s /= np.linalg.norm(s)
    sd = rng.normal(scale=2.0, size=3)
    x[S] = s
    x[SD] = sd - np.dot(sd, s) * s
    x[OMEGA] = rng.uniform(0, 3000, size=4)
    return x


@pytest.mark.parametrize("case", ["generic+offset+drag", "no payload", "brushless config"])
def test_scalar_derivatives_match_reference(rng, cfg, case):
    if case == "generic+offset+drag":
        dyn = CoupledDynamics(make_vehicle((0.004, -0.003, -0.02), (0.01, 0.012, 0.02), 5e-8),
                              make_payload(2e-4, 5e-4))
    elif case == "no payload":
        dyn = CoupledDynamics(make_vehicle(rotor_inertia=5e-8))
    else:
        dyn = CoupledDynamics(cfg.vehicle, cfg.payload)
    for i in range(100):
        x = random_state(rng)
        cmd = rng.uniform(-200, 4000, size=4)  # includes commands outside [0, max]
        ext = None if i % 2 else (rng.normal(size=3), rng.normal(size=3) * 1e-3,
                                  rng.normal(size=3) * 0.1)
        a, aux_a = dyn.derivatives(x, cmd, ext)
        b, aux_b = dyn.derivatives_reference(x, cmd, ext)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        assert aux_a.tension == pytest.approx(aux_b.tension, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(aux_a.specific_force_body, aux_b.specific_force_body,
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(aux_a.rotor_thrust, aux_b.rotor_thrust, rtol=1e-15)


def test_scalar_leg_contact_matches_reference(rng, cfg):
    c = GroundContact(cfg.ground, cfg.vehicle)
    hits = 0
    for _ in range(300):
        x = random_state(rng)
        x[P] = (rng.normal(), rng.normal(), rng.uniform(-0.01, 0.06))
        ref = c.vehicle(x[P], x[V], quat_to_rotmat(x[Q]), x[W])
        fast = c.vehicle_state(x)
        assert (ref is None) == (fast is None)
        if ref is not None:
            hits += 1
            np.testing.assert_allclose(fast[0], ref[0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(fast[1], ref[1], rtol=1e-12, atol=1e-14)
            assert fast[2] == pytest.approx(ref[2], rel=1e-12, abs=1e-12)
    assert hits > 50


@pytest.mark.parametrize("which", ["config", "generic"])
def test_scalar_thrust_inversion_matches_vectorised(cfg, which):
    veh = cfg.vehicle if which == "config" else make_vehicle()
    f = np.concatenate([[-0.1, 0.0, 1e-6], np.linspace(1e-4, 1.2 * veh.max_rotor_thrust, 400)])
    vec = veh.rotor_speed_for_thrust(f)
    sca = np.array([veh.rotor_speed_for_thrust_scalar(v) for v in f])
    np.testing.assert_allclose(sca, vec, rtol=1e-12, atol=1e-9)


def test_esc_scalar_path_matches_vectorised(cfg):
    esc = EscMotorModel(cfg.vehicle, FirmwareConstants().power.vmotor2thrust, 0.97)
    for vbat in (3.0, 3.7, 4.2):
        d = np.arange(0, 2048, 7)
        ref = cfg.vehicle.rotor_speed_for_thrust(esc.steady_thrust(d, vbat))
        np.testing.assert_allclose(esc.target_rotor_speed(d, vbat), ref, rtol=1e-12, atol=1e-9)


# ---------------------------------------------------------------- low-speed thrust branch
def test_low_speed_branch_is_c1_and_leaves_the_flight_range_unchanged(cfg):
    veh = cfg.vehicle
    cubic = replace(veh, thrust_low_speed="cubic")
    x_star, f_star = veh.low_speed_branch
    w_star = x_star * veh.omega_ref
    h = 1e-3
    # continuous value and slope at the junction (the quadratic is tangent to the cubic)
    assert float(veh.rotor_thrust(w_star - h)) == pytest.approx(float(cubic.rotor_thrust(w_star - h)),
                                                                abs=1e-9)
    left = (float(veh.rotor_thrust(w_star)) - float(veh.rotor_thrust(w_star - h))) / h
    right = (float(veh.rotor_thrust(w_star + h)) - float(veh.rotor_thrust(w_star))) / h
    assert left == pytest.approx(right, rel=1e-5)
    # thrust ~ Omega^2 below, positive, through the origin
    w = np.linspace(1.0, w_star, 50)
    np.testing.assert_allclose(veh.rotor_thrust(w), f_star * (w / w_star) ** 2, rtol=1e-12)
    assert float(veh.rotor_thrust(0.0)) == 0.0
    # identical to the paper's cubic from ~12,000 rpm up (hover is ~16,000-18,000 rpm)
    w = np.linspace(w_star, veh.max_rotor_speed, 200)
    np.testing.assert_array_equal(veh.rotor_thrust(w), cubic.rotor_thrust(w))
    hover = veh.hover_rotor_speed(veh.mass)
    assert hover > 1.2 * w_star
    assert hover == pytest.approx(cubic.hover_rotor_speed(veh.mass), rel=1e-14)  # table start


@pytest.mark.parametrize("vbat", [3.7, 3.9, 4.2])
def test_armed_idle_speed_is_inside_the_firmware_arming_window(cfg, vbat):
    """Idle thrust 7000 (DShot 218) must spin each motor at 1000-3500 rpm (Kconfig
    MOTORS_ARMING_RPM_MIN/MAX), or the Brushless refuses to arm. The unmodified cubic gives
    3540-4205 rpm here; the quadratic low-speed branch gives a plausible idle."""
    esc = EscMotorModel(cfg.vehicle, FirmwareConstants().power.vmotor2thrust)
    omega = esc.target_rotor_speed([7000 >> 5] * 4, vbat)
    rpm = dshot_rpm(float(omega[0]))
    assert 1000 <= rpm <= 3500
