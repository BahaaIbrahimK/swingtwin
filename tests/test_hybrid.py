"""Full-flight physics: floor contact and the slack/taut cable (``models/contact.py``, ``hybrid.py``).

Each test checks a law or a closed-form result:
  * statics on the legs (normal force = weight, sink = mg/4k, accelerometer reads 1 g, no creep),
  * Coulomb sliding (stopping distance v^2 / 2 mu g), restitution of a drop,
  * the re-tension jerk: linear and angular momentum conserved, energy lost = J^2 m_eff^-1 / 2,
    zero separating velocity afterwards, no impulse when the bead is approaching,
  * energy never increases through slack/taut cycles of a conservative system,
  * the bead leaves the floor when the hook is exactly L + radius above it,
  * in taut airborne flight the hybrid model is bit-identical to the Step 2 model.
"""

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import make_payload, make_vehicle
from twin_core.models.dynamics import OMEGA, P, Q, S, SD, V, W, CoupledDynamics, rk4_step
from twin_core.models.hybrid import SLACK, TAUT, HybridDynamics
from twin_core.models.params import GRAVITY, PayloadParams, load_config
from twin_core.models.rotation import quat_to_rotmat

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"
DT = 1e-3


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


def run(h, x, n, cmd=None, record=None):
    cmd = np.zeros(4) if cmd is None else cmd
    out = []
    aux = None
    for _ in range(n):
        x, aux = h.step(x, cmd, DT)
        if record is not None:
            out.append(record(x, aux))
    return x, aux, np.array(out)


# ---------------------------------------------------------------- contact: statics and friction
@pytest.mark.parametrize("with_payload", [False, True])
def test_rests_on_its_legs_without_sinking_or_creeping(cfg, with_payload):
    h = HybridDynamics(cfg.vehicle, cfg.payload if with_payload else None, cfg.ground)
    x0 = h.rest_on_ground()
    x, aux, _ = run(h, x0, 3000)
    sink = cfg.vehicle.mass * GRAVITY / (4 * cfg.ground.stiffness)
    assert sink < 1e-4  # the legs compress by less than 0.1 mm
    assert x[P][2] == pytest.approx(cfg.ground.leg_height - sink, abs=1e-9)
    np.testing.assert_allclose(x[P][:2], x0[P][:2], atol=1e-12)  # no creep
    assert np.abs(x[V]).max() < 1e-9 and np.abs(x[W]).max() < 1e-9
    assert aux.leg_normal == pytest.approx(cfg.vehicle.mass * GRAVITY, rel=1e-9)
    np.testing.assert_allclose(aux.specific_force_body / GRAVITY, [0, 0, 1], atol=1e-9)
    if with_payload:
        assert h.mode == SLACK
        assert aux.bead_normal == pytest.approx(cfg.payload.mass * GRAVITY, rel=1e-9)
        np.testing.assert_allclose(x[S], x0[S], atol=1e-12)  # the bead lies still too


def test_sliding_stops_after_coulomb_distance(cfg):
    """Sliding on the legs decelerates at mu g: the stopping distance is v^2 / (2 mu g)."""
    h = HybridDynamics(cfg.vehicle, None, cfg.ground)
    x = h.rest_on_ground()
    v0 = 0.5
    x[V][0] = v0
    x, _, xs = run(h, x, 1500, record=lambda x, a: x[P][0])
    mu = cfg.ground.friction
    assert xs[-1] == pytest.approx(v0**2 / (2 * mu * GRAVITY), rel=0.03)
    assert abs(x[V][0]) < 1e-3


def test_drop_restitution_and_no_sinking(cfg):
    """Dropped from 0.3 m with motors off: small rebound, legs compress < 5 mm, then rest."""
    h = HybridDynamics(cfg.vehicle, None, cfg.ground)
    x = h.rest_on_ground()
    rest = x[P][2]
    x[P][2] += 0.3
    x, _, z = run(h, x, 1500, record=lambda x, a: x[P][2])
    i_min = int(np.argmin(z))
    assert rest - z.min() < 0.005
    rebound = z[i_min:].max() - rest
    restitution = np.sqrt(rebound / 0.3)
    assert restitution < 0.25
    assert x[P][2] == pytest.approx(rest, abs=1e-6)


def test_landing_touchdown_does_not_bounce(cfg):
    """A touchdown at 0.3 m/s (a normal landing) rebounds by less than 1 mm."""
    h = HybridDynamics(cfg.vehicle, None, cfg.ground)
    x = h.rest_on_ground()
    rest = x[P][2]
    x[P][2] += 0.001
    x[V][2] = -0.3
    _, _, z = run(h, x, 300, record=lambda x, a: x[P][2])
    i_min = int(np.argmin(z))
    assert z[i_min:].max() - rest < 1e-3


# ---------------------------------------------------------------- the re-tension jerk
def _slack_state_at_full_length(h, rng):
    """Random vehicle state in the air, bead exactly at the end of the string, moving away."""
    x = np.zeros(23)
    x[P] = rng.normal(size=3) + [0, 0, 2.0]
    q = rng.normal(size=4)
    x[Q] = q / np.linalg.norm(q)
    x[V] = rng.normal(scale=0.5, size=3)
    x[W] = rng.normal(scale=3.0, size=3)
    x[OMEGA] = 1500.0
    h.mode = SLACK
    p_a, v_a = h.attach_point(x)
    u = rng.normal(size=3)
    u[2] = -abs(u[2]) - 0.3
    u /= np.linalg.norm(u)
    x[S] = p_a + h.payload.cable_length * u
    tangential = rng.normal(scale=1.0, size=3)
    tangential -= np.dot(tangential, u) * u
    x[SD] = v_a + tangential + rng.uniform(0.2, 2.0) * u  # separating along the string
    return x, u


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (0.004, -0.003, -0.02)])
def test_retension_conserves_momentum_and_dissipates_energy(rng, offset):
    veh, pay = make_vehicle(attach_offset=offset), make_payload()
    h = HybridDynamics(veh, pay, None)
    for _ in range(20):
        x, u = _slack_state_at_full_length(h, rng)
        p0, h0, e0 = h.momentum(x), h.angular_momentum(x), h.energy(x)
        p_a, v_a = h.attach_point(x)
        v_sep = float(np.dot(u, x[SD] - v_a))
        x1 = h.to_taut(x)
        assert h.mode == TAUT and h.last_impulse > 0
        np.testing.assert_allclose(h.momentum(x1), p0, atol=1e-12)
        np.testing.assert_allclose(h.angular_momentum(x1), h0, atol=1e-12)
        # energy drops by exactly J^2 m_eff^-1 / 2 = J v_sep / 2  (perfectly inelastic)
        assert h.energy(x1) <= e0
        assert e0 - h.energy(x1) == pytest.approx(0.5 * h.last_impulse * v_sep, rel=1e-9)
        # no relative motion along the string afterwards
        p_a1, v_a1 = h.attach_point(x1)
        assert np.dot(x1[S], h.payload_velocity(x1) - v_a1) == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(h.payload_position(x1), x[S], atol=1e-12)


def test_string_does_not_catch_a_bead_moving_toward_the_hook(rng):
    h = HybridDynamics(make_vehicle(), make_payload(), None)
    x, u = _slack_state_at_full_length(h, rng)
    _, v_a = h.attach_point(x)
    x[SD] = v_a - 0.5 * u + 0.3 * np.cross(u, [0, 0, 1.0])  # approaching
    x1 = h.to_taut(x)
    assert h.mode == SLACK and h.last_impulse == 0.0
    np.testing.assert_array_equal(x1, x)


def test_energy_never_increases_through_slack_and_snap_cycles():
    """Conservative system (no thrust, drag, damping or floor), everything in free fall: the
    bead is thrown toward the hook, flies slack, snaps tight, swings, ... The energy is constant
    while slack or taut and only drops at the snaps."""
    h = HybridDynamics(make_vehicle(), make_payload(), None)
    dyn = h.taut_model
    x = dyn.initial_state(position=(0, 0, 50.0), swing=(0.3, 0.0), rotor_speed=0.0)
    h.mode = TAUT
    x = h.to_slack(x)
    _, v_a = h.attach_point(x)
    x[SD] = v_a + np.array([-1.2, 0.4, 2.5])  # thrown up and back toward the hook
    energy = [h.energy(x)]
    modes = [h.mode]
    for _ in range(3000):
        x, _ = h.step(x, np.zeros(4), DT)
        energy.append(h.energy(x))
        modes.append(h.mode)
    energy = np.array(energy)
    assert h.retension_events >= 1 and SLACK in modes and TAUT in modes
    rise = np.diff(energy)
    assert rise.max() < 1e-9 * abs(energy[0])  # never increases (beyond round-off)
    assert energy[0] - energy[-1] > 1e-3  # the snaps dissipated a measurable amount


def test_slack_bead_is_ballistic():
    """While slack and airborne the bead follows p0 + v0 t - g t^2 / 2 exactly (RK4 is exact)."""
    pay = PayloadParams(mass=0.012, cable_length=0.25)  # no drag
    h = HybridDynamics(make_vehicle(), pay, None)
    x = h.taut_model.initial_state(position=(0, 0, 5.0), rotor_speed=0.0)
    h.mode = TAUT
    x = h.to_slack(x)
    _, v_a = h.attach_point(x)
    x[SD] = v_a + np.array([0.0, 0.0, 0.8])
    p0, v0 = x[S].copy(), x[SD].copy()
    n = 150
    x, _, _ = run(h, x, n)
    t = n * DT
    assert h.mode == SLACK
    np.testing.assert_allclose(x[S], p0 + v0 * t - 0.5 * GRAVITY * t * t * np.array([0, 0, 1]),
                               atol=1e-12)


# ---------------------------------------------------------------- take-off geometry
def test_bead_lifts_off_when_hook_is_length_plus_radius_above_floor(cfg):
    """Bead below the hook, vehicle climbing slowly (0.05 m/s^2): the bead leaves the floor when
    the vehicle CoM is at |attach z| + L + r above the floor (the hook is 15 mm below the CoM)."""
    h = HybridDynamics(cfg.vehicle, cfg.payload, cfg.ground)
    x = h.rest_on_ground(bead_offset=(0.0, 0.0))
    veh = cfg.vehicle
    thrust = veh.mass * (GRAVITY + 0.05)
    cmd = np.full(4, veh.rotor_speed_for_thrust(thrust / 4))
    x[OMEGA] = cmd
    lift_z = None
    for _ in range(6000):
        x, aux = h.step(x, cmd, DT)
        if h.mode == TAUT and aux.bead_normal == 0.0 and h.payload_position(x)[2] > \
                cfg.payload.radius + 1e-4:
            lift_z = x[P][2]
            break
    expected = -cfg.vehicle.attach_offset[2] + cfg.payload.cable_length + cfg.payload.radius
    assert lift_z is not None
    assert lift_z == pytest.approx(expected, abs=1.5e-3)


# ---------------------------------------------------------------- consistency with Step 2
def test_airborne_taut_flight_is_bit_identical_to_the_step2_model(cfg):
    h = HybridDynamics(cfg.vehicle, cfg.payload, cfg.ground)
    dyn = CoupledDynamics(cfg.vehicle, cfg.payload)
    # open loop (no controller), so start high: the vehicle must stay clear of the floor
    x_h = h.hover_state(position=(0.1, -0.2, 50.0), swing=(0.2, -0.1), swing_rate=(0.5, 0.3))
    x_c = x_h.copy()
    rng = np.random.default_rng(3)
    for k in range(2000):
        cmd = x_c[OMEGA] + rng.normal(scale=5.0, size=4) if k % 50 == 0 else cmd
        x_h, aux_h = h.step(x_h, cmd, DT)
        x_c, aux_c = rk4_step(dyn, x_c, cmd, DT)
        assert aux_h.tension == aux_c.tension
    assert h.mode == TAUT
    np.testing.assert_array_equal(x_h, x_c)
