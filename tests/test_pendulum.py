"""Discipline 2 (cable pendulum) on its own: linear identification model and the partitioned
nonlinear pendulum, both checked against physics and against the monolithic Step 2 model."""

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from tests.conftest import make_payload, make_vehicle
from twin_core.identification.swing import prepare_swing_data
from twin_core.models.dynamics import OMEGA, Q, S, SD, V, W, CoupledDynamics, rk4_step, swing_angles
from twin_core.models.params import GRAVITY, load_config
from twin_core.models.pendulum import PivotPendulum, SwingModel, discretize
from twin_core.models.rotation import quat_to_rotmat
from twin_core.protocol import nudge_protocol
from twin_core.virtual_lab import run_protocol

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


def test_natural_frequency_is_the_free_support_value():
    m = SwingModel(length=0.25, damping=0.0, mass_ratio=0.3)
    A, *_ = m.state_space()
    eig = np.linalg.eigvals(A)
    assert np.abs(eig).max() == pytest.approx(np.sqrt(GRAVITY * 1.3 / 0.25), rel=1e-12)
    assert m.natural_frequency == pytest.approx(np.sqrt(GRAVITY * 1.3 / 0.25))


def test_constant_tilt_payload_trails_along_the_thrust_axis():
    """Steady acceleration under a constant tilt: theta = -tilt, and the cable force has no
    body-x component (it lies along the thrust axis), so y = 0 without drag."""
    m = SwingModel(length=0.25, damping=0.5, mass_ratio=0.25)
    A, B, C, D = m.state_space()
    u = np.array([0.1, 0.0, 0.0])  # 0.1 rad tilt, no velocity
    x_ss = -np.linalg.solve(A, B @ u)
    assert x_ss[0] == pytest.approx(-0.1)
    assert (C @ x_ss + D @ u)[0] == pytest.approx(0.0, abs=1e-12)


def test_zoh_discretisation_matches_scipy():
    A, B, C, D = SwingModel(0.3, 0.2, 0.25, 0.4).state_space()
    Phi, Gam = discretize(A, B, 0.01)
    Ad, Bd, *_ = signal.cont2discrete((A, B, C, D), 0.01, method="zoh")
    np.testing.assert_allclose(Phi, Ad, atol=1e-12)
    np.testing.assert_allclose(Gam, Bd, atol=1e-12)


def _cosim_error(dt):
    """Drive the stand-alone pendulum with the hook acceleration of the monolithic model,
    exchanged once per step of length dt. Returns (max angle between the two cables in deg,
    max swing in deg, min tension)."""
    # Level vehicle with balanced rotors and the hook at the CoM: no torque, so (without a
    # controller) it stays level while the cable force pushes it around. The hook-offset
    # rotation coupling is verified separately (energy test in test_dynamics.py).
    veh = make_vehicle()
    pay = make_payload(pivot_damping=1e-4, drag_coeff=5e-5)
    dyn = CoupledDynamics(veh, pay)
    x = dyn.initial_state(swing=(np.deg2rad(15), np.deg2rad(-8)))
    x[V] = (0.2, -0.1, 0.0)
    pend = PivotPendulum(pay.mass, pay.cable_length, pay.pivot_damping, pay.drag_coeff)
    ps = np.concatenate([x[S], x[SD]])
    cmd = x[OMEGA].copy()
    worst, max_swing, min_tension = 0.0, 0.0, np.inf
    r_a = np.array(veh.attach_offset)
    for _ in range(int(round(2.0 / dt))):
        xdot, aux = dyn.derivatives(x, cmd)
        R = quat_to_rotmat(x[Q])
        a_hook = xdot[V] + R @ np.cross(xdot[W], r_a) + R @ np.cross(x[W], np.cross(x[W], r_a))
        v_hook = x[V] + R @ np.cross(x[W], r_a)

        def f(state):
            return pend.derivatives(state, a_hook, v_hook)[0]

        k1 = f(ps)
        k2 = f(ps + 0.5 * dt * k1)
        k3 = f(ps + 0.5 * dt * k2)
        k4 = f(ps + dt * k3)
        ps = pend.project(ps + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        x, _ = rk4_step(dyn, x, cmd, dt)
        min_tension = min(min_tension, aux.tension)
        # angle between the two cable directions (no wrap-around issues)
        worst = max(worst, np.degrees(np.arccos(np.clip(np.dot(ps[:3], x[S]), -1.0, 1.0))))
        max_swing = max(max_swing, np.degrees(np.arccos(np.clip(-x[S][2], -1.0, 1.0))))
    return worst, max_swing, min_tension


def test_partitioned_pendulum_converges_to_the_monolithic_model():
    """Co-simulation check (proposal: two coupled disciplines with an explicit interface):
    exchanging the interface every step gives a first-order coupling error, small relative to
    the swing, that halves when the exchange interval halves."""
    err_1ms, swing, tension = _cosim_error(1e-3)
    err_half, _, _ = _cosim_error(5e-4)
    assert tension > 0.0  # the taut-cable model stayed valid throughout
    assert swing > 5.0  # the payload really swung
    assert err_1ms < 0.01 * swing  # within 1 % of the peak swing
    assert err_1ms / err_half == pytest.approx(2.0, rel=0.15)  # first-order convergence


def test_linear_model_driven_by_measured_tilt_reproduces_the_closed_loop_swing():
    """Noise-free closed-loop flight: the small-angle model fed with the logged tilt and
    velocity (true parameters) must reproduce the hidden swing angle."""
    config = load_config(CONFIG)
    protocol = nudge_protocol(0.25, 1.2)
    res = run_protocol(config, protocol)
    data = prepare_swing_data(res.logs, (6.0, protocol.duration))
    veh, pay = config.vehicle, config.payload
    model = SwingModel(pay.cable_length, 0.0, pay.mass / veh.mass, veh.body_drag[0] / veh.mass)
    A, B, *_ = model.state_space()
    Phi, Gam = discretize(A, B, data.dt)
    truth = np.interp(data.t, res.truth.index, res.truth.theta_x)
    xk = np.array([truth[0], 0.0])
    pred = []
    for k in range(len(data.t)):
        pred.append(xk[0])
        xk = Phi @ xk + Gam @ np.array([data.tilt["x"][k], data.vel["x"][k], 1.0])
    err = np.degrees(np.array(pred) - truth)
    assert np.sqrt(np.mean(err**2)) < 1.0  # degrees, open-loop simulation over 18 s
