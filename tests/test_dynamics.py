"""Physics verification of the coupled vehicle + cable-payload model.

Each test checks a law of mechanics or a closed-form result, so a sign error or a wrong term in
the equations cannot pass unnoticed:
  * equilibrium and free fall (statics and the zero-tension case),
  * Newton's second law for the whole system, at random states (no internal force leaks),
  * the cable constraint at the acceleration level, at random states (the tension formula),
  * conservation of horizontal momentum and of energy in long simulations,
  * the closed-form swing frequency and damping of the free-support pendulum,
  * torque directions for rotors and for the attachment offset.
"""

import numpy as np
import pytest

from tests.conftest import make_payload, make_vehicle
from twin_core.models.dynamics import (
    OMEGA,
    P,
    Q,
    S,
    SD,
    V,
    W,
    CoupledDynamics,
    rk4_step,
    swing_angles,
)
from twin_core.models.params import GRAVITY
from twin_core.models.rotation import quat_to_rotmat

DT = 1e-3


def simulate(dyn, x0, rotor_cmd, t_end, dt=DT, record=None):
    x = x0.copy()
    n = int(round(t_end / dt))
    out = []
    for _ in range(n):
        x, aux = rk4_step(dyn, x, rotor_cmd, dt)
        if record is not None:
            out.append(record(x, aux))
    return x, np.array(out)


def random_state(dyn, rng):
    x = np.zeros(23)
    x[P] = rng.normal(size=3)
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
    x[OMEGA] = rng.uniform(1000, 3500, size=4)
    return x


def payload_acceleration(dyn, x, xdot):
    R = quat_to_rotmat(x[Q])
    r_a = np.array(dyn.vehicle.attach_offset)
    w, w_dot = x[W], xdot[W]
    a_a = xdot[V] + R @ np.cross(w_dot, r_a) + R @ np.cross(w, np.cross(w, r_a))
    return a_a + dyn.payload.cable_length * xdot[SD]


# ---------------------------------------------------------------- statics and free fall
def test_hover_is_an_equilibrium(vehicle, payload):
    dyn = CoupledDynamics(vehicle, payload)
    x0 = dyn.initial_state()
    xdot, aux = dyn.derivatives(x0, x0[OMEGA])
    np.testing.assert_allclose(xdot, 0.0, atol=1e-10)
    assert aux.tension == pytest.approx(payload.mass * GRAVITY, rel=1e-12)


def test_hover_is_an_equilibrium_with_attachment_offset(payload):
    dyn = CoupledDynamics(make_vehicle(attach_offset=(0.0, 0.0, -0.02)), payload)
    x0 = dyn.initial_state()
    xdot, aux = dyn.derivatives(x0, x0[OMEGA])
    np.testing.assert_allclose(xdot, 0.0, atol=1e-10)
    assert aux.tension == pytest.approx(payload.mass * GRAVITY, rel=1e-12)


def test_free_fall_has_no_tension_and_no_relative_motion(vehicle, payload):
    dyn = CoupledDynamics(vehicle, payload)
    x0 = dyn.initial_state(rotor_speed=0.0)
    xdot, aux = dyn.derivatives(x0, np.zeros(4))
    assert aux.tension == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(xdot[V], [0, 0, -GRAVITY], atol=1e-12)
    np.testing.assert_allclose(xdot[SD], 0.0, atol=1e-12)
    np.testing.assert_allclose(aux.specific_force_body, 0.0, atol=1e-12)  # an IMU reads 0 g


def test_spinning_cable_in_free_fall_has_centripetal_tension(vehicle, payload):
    """Zero thrust, cable rotating at rate Ω: T = m_r L Ω² with m_r the reduced mass."""
    dyn = CoupledDynamics(vehicle, payload)
    omega_c = 3.0
    x0 = dyn.initial_state(swing_rate=(omega_c, 0.0), rotor_speed=0.0)
    _, aux = dyn.derivatives(x0, np.zeros(4))
    m_r = vehicle.mass * payload.mass / (vehicle.mass + payload.mass)
    assert aux.tension == pytest.approx(m_r * payload.cable_length * omega_c**2, rel=1e-9)


def test_compressed_cable_is_flagged_by_negative_tension(vehicle, payload):
    """Payload resting above the vehicle cannot be held by a cable: the model must say so."""
    dyn = CoupledDynamics(vehicle, payload)
    x0 = dyn.initial_state()
    x0[S] = (0.0, 0.0, 1.0)
    _, aux = dyn.derivatives(x0, x0[OMEGA])
    assert aux.tension < 0.0


# ---------------------------------------------------------------- laws at random states
@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (0.004, -0.003, -0.02)])
def test_newtons_second_law_for_whole_system(rng, offset):
    """m_q a_q + m_p a_p equals the external forces only: tension and pivot friction cancel."""
    veh = make_vehicle(attach_offset=offset, body_drag=(0.01, 0.012, 0.02))
    pay = make_payload(pivot_damping=2e-4, drag_coeff=5e-4)
    dyn = CoupledDynamics(veh, pay)
    for _ in range(25):
        x = random_state(dyn, rng)
        xdot, aux = dyn.derivatives(x, x[OMEGA])
        R = quat_to_rotmat(x[Q])
        a_p = payload_acceleration(dyn, x, xdot)
        v_p = dyn.payload_velocity(x)
        external = (
            R[:, 2] * aux.rotor_thrust.sum()
            + R @ (-np.array(veh.body_drag) * (R.T @ x[V]))
            - pay.drag_coeff * np.linalg.norm(v_p) * v_p
            - (veh.mass + pay.mass) * GRAVITY * np.array([0, 0, 1.0])
        )
        np.testing.assert_allclose(veh.mass * xdot[V] + pay.mass * a_p, external, atol=1e-10)


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (0.004, -0.003, -0.02)])
def test_cable_length_is_constant_to_second_order(rng, offset):
    """The tension must make d²/dt² |x_p - x_a|² = 0, i.e. s·s̈ = -|ṡ|², at any state."""
    dyn = CoupledDynamics(make_vehicle(attach_offset=offset), make_payload(2e-4, 5e-4))
    for _ in range(25):
        x = random_state(dyn, rng)
        xdot, _ = dyn.derivatives(x, x[OMEGA])
        assert np.dot(x[S], xdot[SD]) == pytest.approx(-np.dot(x[SD], x[SD]), abs=1e-9)


# ---------------------------------------------------------------- conservation in simulation
def test_horizontal_momentum_is_conserved_with_level_thrust(vehicle, payload):
    """Level vehicle, equal rotors: no horizontal external force, so momentum stays zero
    while the vehicle and payload swing against each other."""
    dyn = CoupledDynamics(vehicle, payload)
    x0 = dyn.initial_state(swing=(np.deg2rad(15), np.deg2rad(-8)))

    def momentum(x, aux):
        v_p = dyn.payload_velocity(x)
        return np.concatenate([vehicle.mass * x[V][:2] + payload.mass * v_p[:2], x[V][:2]])

    _, rec = simulate(dyn, x0, x0[OMEGA], 3.0, record=momentum)
    assert np.max(np.abs(rec[:, :2])) < 1e-10  # total horizontal momentum
    assert np.max(np.abs(rec[:, 2:])) > 0.05  # ...while the vehicle itself really moves


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (0.004, -0.003, -0.02)])
def test_energy_is_conserved_without_thrust_or_damping(vehicle, payload, offset):
    """In free fall the system is conservative: energy must not drift, even with the
    attachment offset coupling the cable to the body rotation."""
    dyn = CoupledDynamics(make_vehicle(attach_offset=offset), payload)
    x0 = dyn.initial_state(swing=(0.4, -0.2), swing_rate=(2.0, 1.0), rotor_speed=0.0)
    x0[W] = (1.5, -2.0, 0.7)
    e0 = dyn.energy(x0)
    x_end, tens = simulate(dyn, x0, np.zeros(4), 2.0, record=lambda x, a: a.tension)
    assert tens.min() > 0.0  # the cable stayed taut, so the model was valid throughout
    assert dyn.energy(x_end) == pytest.approx(e0, rel=1e-8)


# ---------------------------------------------------------------- closed-form swing results
def _crossing_period(t, theta):
    idx = np.where(np.diff(np.sign(theta)) != 0)[0]
    tc = t[idx] - theta[idx] * (t[idx + 1] - t[idx]) / (theta[idx + 1] - theta[idx])
    return 2.0 * np.mean(np.diff(tc))


def test_free_support_swing_frequency(vehicle, payload):
    """Constant level thrust f = (m_q+m_p)g:  ω² = f / (m_q L) = (g/L)(1 + m_p/m_q)."""
    dyn = CoupledDynamics(vehicle, payload)
    x0 = dyn.initial_state(swing=(np.deg2rad(2.0), 0.0))
    _, th = simulate(dyn, x0, x0[OMEGA], 6.0, record=lambda x, a: swing_angles(x[S])[0])
    t = np.arange(1, len(th) + 1) * DT
    omega_expected = np.sqrt(GRAVITY / payload.cable_length * (1 + payload.mass / vehicle.mass))
    assert 2 * np.pi / _crossing_period(t, th) == pytest.approx(omega_expected, rel=2e-3)


def test_pivot_damping_gives_predicted_damping_ratio(vehicle):
    """Pivot friction c on the relative motion:  2ζω = c / (m_r L²)."""
    zeta_target = 0.03
    L, m_p = 0.25, 0.012
    m_r = vehicle.mass * m_p / (vehicle.mass + m_p)
    omega = np.sqrt(GRAVITY / L * (1 + m_p / vehicle.mass))
    c = 2 * zeta_target * omega * m_r * L**2
    dyn = CoupledDynamics(vehicle, make_payload(pivot_damping=c))
    x0 = dyn.initial_state(swing=(np.deg2rad(3.0), 0.0))
    _, th = simulate(dyn, x0, x0[OMEGA], 8.0, record=lambda x, a: swing_angles(x[S])[0])
    peaks = th[1:-1][(th[1:-1] > th[:-2]) & (th[1:-1] > th[2:])]
    delta = np.mean(np.log(peaks[:-1] / peaks[1:]))
    zeta = delta / np.sqrt(4 * np.pi**2 + delta**2)
    assert zeta == pytest.approx(zeta_target, rel=0.02)


# ---------------------------------------------------------------- directions and actuators
def test_rotor_torque_directions(vehicle):
    dyn = CoupledDynamics(vehicle)
    base = np.full(4, 2000.0)
    names = ("front_right", "back_right", "back_left", "front_left")
    rear = np.array([n.startswith("back") for n in names])
    left = np.array([n.endswith("left") for n in names])
    _, tau = dyn.rotor_forces(np.where(rear, 2100.0, base))
    assert tau[1] > 0  # rear pushes up -> rotation about +y -> nose down
    _, tau = dyn.rotor_forces(np.where(left, 2100.0, base))
    assert tau[0] > 0  # left side pushes up -> rotation about +x
    _, tau = dyn.rotor_forces(base)
    np.testing.assert_allclose(tau, 0.0, atol=1e-15)  # balanced rotors: no torque


def test_spin_up_reaction_torque_direction():
    """Spinning up the clockwise rotors (M2, M4) pushes the body counter-clockwise (+z)."""
    dyn = CoupledDynamics(make_vehicle(rotor_inertia=5e-8))
    x0 = dyn.initial_state()
    cmd = x0[OMEGA] + np.array([0.0, 300.0, 0.0, 300.0])
    xdot, _ = dyn.derivatives(x0, cmd)
    assert xdot[W][2] > 0
    # the drag-torque part alone is also +z (faster CW rotors), so isolate the spin-up term:
    no_inertia = CoupledDynamics(make_vehicle(rotor_inertia=0.0)).derivatives(x0, cmd)[0]
    assert xdot[W][2] > no_inertia[W][2]


def test_attachment_below_cg_pitches_vehicle_toward_swing(payload):
    """Payload swung toward +x pulls a hook below the CoM toward +x: the body rotates about -y
    (thrust tilts toward -x)."""
    dyn = CoupledDynamics(make_vehicle(attach_offset=(0.0, 0.0, -0.02)), payload)
    x0 = dyn.initial_state(swing=(np.deg2rad(10), 0.0))
    xdot, _ = dyn.derivatives(x0, x0[OMEGA])
    assert xdot[W][1] < 0


def test_motor_first_order_lag(vehicle):
    dyn = CoupledDynamics(vehicle)
    x0 = dyn.initial_state(rotor_speed=0.0)
    tau = vehicle.motor_time_constant
    x_end, _ = simulate(dyn, x0, np.full(4, 1000.0), tau, dt=1e-4)
    np.testing.assert_allclose(x_end[OMEGA], 1000.0 * (1 - np.exp(-1.0)), rtol=1e-6)


def test_rotor_command_is_saturated(vehicle):
    dyn = CoupledDynamics(vehicle)
    x0 = dyn.initial_state()
    xdot, _ = dyn.derivatives(x0, np.full(4, 1e6))
    expected = (vehicle.max_rotor_speed - x0[OMEGA]) / vehicle.motor_time_constant
    np.testing.assert_allclose(xdot[OMEGA], expected)
