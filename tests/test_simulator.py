"""Closed-loop simulation: physics + firmware replica + sensors, with the real Brushless config.

Besides "it flies", these tests pin down the properties the twin's identification relies on:
the logged rotor speeds encode the weight (and nothing else, e.g. not the battery voltage or a
thrust-model error), the logs have the real format, and the swing is visible in the IMU.
"""

from pathlib import Path

import numpy as np
import pytest

from twin_core.models.params import GRAVITY, load_config
from twin_core.models.trajectory import Hold, RestToRest
from twin_core.sensors.log_schema import BLOCKS, TIME_COL, merge_blocks, raw_columns, to_si
from twin_core.sensors.models import dshot_rpm
from twin_core.sim.simulator import FlightSimulator, SimOptions

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def hover_run(config):
    sim = FlightSimulator(config)
    sim.reset(position=(0.0, 0.0, 1.0))
    return sim, sim.run(Hold((0.0, 0.0, 1.0)), 2.0)


@pytest.fixture(scope="module")
def step_run(config):
    sim = FlightSimulator(config)
    sim.reset(position=(0.0, 0.0, 1.0))
    return sim, sim.run(RestToRest([0, 0, 1], [0.5, 0, 1], 1.5, t0=0.5), 6.0)


def logged_thrust(config, mot_raw):
    si = to_si("mot", mot_raw)
    omega = si[["omega_1", "omega_2", "omega_3", "omega_4"]].to_numpy()
    return config.vehicle.rotor_thrust(omega).sum(axis=1)


# ---------------------------------------------------------------- hover
def test_hover_holds_position_and_tension(config, hover_run):
    _, res = hover_run
    tr = res.truth
    assert np.abs(tr[["x", "y"]].to_numpy()).max() < 1e-6
    assert np.abs(tr.z - 1.0).max() < 2e-3
    assert res.min_tension == pytest.approx(config.payload.mass * GRAVITY, rel=5e-3)
    assert res.capped_ticks == 0


def test_logged_rpm_encodes_the_total_weight(config, hover_run):
    """Sum of thrust(rpm_logged) = (m_q + m_p) g: the basis of payload-mass identification."""
    sim, res = hover_run
    thrust = logged_thrust(config, res.logs["mot"])
    assert thrust.mean() == pytest.approx(sim.total_mass * GRAVITY, rel=5e-3)


def test_logged_accelerometer_reads_one_g_in_hover(hover_run):
    _, res = hover_run
    imu = res.logs["imu"]
    assert imu["acc.z"].mean() == pytest.approx(1.0, abs=1e-3)
    assert np.abs(imu["acc.x"]).max() < 1e-4


@pytest.mark.parametrize("change", [{"vbat": 3.6}, {"vbat": 4.15}, {"thrust_scale": 0.93}])
def test_hover_rpm_independent_of_battery_and_thrust_model_error(config, hover_run, change):
    """Battery voltage and a wrong firmware thrust model change the *command*, not the rotor
    speed needed to hold the weight; the z integrator absorbs them.

    The z loop is slow: a 7 % thrust-model error makes the drone sag ~5 cm and recover over
    several seconds. Identification windows must therefore start >= 6 s after a load change."""
    sim0, res0 = hover_run
    sim = FlightSimulator(config, SimOptions(**change))
    sim.reset(position=(0.0, 0.0, 1.0))
    res = sim.run(Hold((0.0, 0.0, 1.0)), 8.0)
    late = res.logs["mot"][TIME_COL] > 6000
    thrust = logged_thrust(config, res.logs["mot"][late])
    assert thrust.mean() == pytest.approx(sim0.total_mass * GRAVITY, rel=5e-3)
    assert abs(res.truth.z.iloc[-1] - 1.0) < 0.015


def test_payload_raises_hover_rpm_as_predicted(config, hover_run):
    _, res = hover_run
    sim = FlightSimulator(config.with_payload(None))
    sim.reset(position=(0.0, 0.0, 1.0))
    res_empty = sim.run(Hold((0.0, 0.0, 1.0)), 2.0)
    rpm_loaded = res.logs["mot"]["motor.m1_rpm"].mean()
    rpm_empty = res_empty.logs["mot"]["motor.m1_rpm"].mean()
    veh = config.vehicle
    expected = (veh.hover_rotor_speed(veh.mass + config.payload.mass)
                / veh.hover_rotor_speed(veh.mass))
    assert rpm_loaded / rpm_empty == pytest.approx(expected, rel=2e-3)


# ---------------------------------------------------------------- log format
def test_logs_have_the_real_format_and_merge_cleanly(hover_run):
    _, res = hover_run
    for name in BLOCKS:
        df = res.logs[name]
        assert list(df.columns) == raw_columns(name)
        assert np.all(np.diff(df[TIME_COL]) == 10)  # 100 Hz on the Crazyflie clock
    merged = merge_blocks({n: to_si(n, df) for n, df in res.logs.items()})
    assert len(merged) > 150 and not merged.isna().any().any()


def test_rpm_quantisation_matches_dshot_encoding():
    """12-pole motor, 9-bit mantissa: steps of a few tens of rpm near hover."""
    w = 17900 * 2 * np.pi / 60
    values = {dshot_rpm(w * (1 + k * 1e-4)) for k in range(-50, 50)}
    steps = np.diff(sorted(values))
    assert 20 < np.median(steps) < 80


# ---------------------------------------------------------------- manoeuvre
def test_step_reaches_goal_and_payload_swings_then_settles(step_run):
    _, res = step_run
    tr = res.truth
    assert tr.x.iloc[-1] == pytest.approx(0.5, abs=0.01)
    assert res.min_tension > 0.0 and res.capped_ticks == 0
    peak = np.degrees(np.abs(tr.theta_x).max())
    late = np.degrees(np.abs(tr.theta_x[tr.index > 5.0]).max())
    assert peak > 5.0 and late < 0.5 * peak


def _two_mode_fit(t, y):
    """Best of a small multi-start least-squares fit of two damped cosines + offset."""
    from scipy.optimize import least_squares

    def model(p):
        a1, s1, w1, f1, a2, s2, w2, f2, b = p
        return (a1 * np.exp(-s1 * t) * np.cos(w1 * t + f1)
                + a2 * np.exp(-s2 * t) * np.cos(w2 * t + f2) + b)

    amp = np.ptp(y) / 2
    lo = [-10 * amp, 0, 2, -20, -10 * amp, 0, 5, -20, -10]
    hi = [10 * amp, 10, 5, 20, 10 * amp, 10, 12, 20, 10]
    best = None
    for f1 in (0, 1.5, 3, 4.5):
        for f2 in (0, 1.5, 3, 4.5):
            p0 = [amp, 1.0, 2 * np.pi * 0.6, f1, amp, 0.5, 2 * np.pi * 1.15, f2, y.mean()]
            r = least_squares(lambda p: model(p) - y, p0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
    resid = y - model(best.x)
    return best.x, 1 - resid.var() / y.var()


def test_swing_frequency_is_visible_in_the_logged_accelerometer(config, step_run):
    """After a move the response has two coupled modes: the slow, heavily damped position
    loop (~0.5-0.7 Hz) and the swing (~1.1 Hz). The swing mode identified from the logged
    acc.x must match the one in the hidden true swing angle. (A single-mode fit is biased
    here, which is why identification uses a two-mode / model-based fit.)"""
    _, res = step_run
    tr = res.truth
    imu = to_si("imu", res.logs["imu"])
    m_t = (tr.index > 2.2) & (tr.index < 6.0)
    m_i = (imu.index > 2.2) & (imu.index < 6.0)
    p_theta, r2_theta = _two_mode_fit(tr.index[m_t].to_numpy() - 2.2, tr.theta_x[m_t].to_numpy())
    p_acc, r2_acc = _two_mode_fit(imu.index[m_i].to_numpy() - 2.2, imu.f_bx[m_i].to_numpy())
    assert r2_theta > 0.995 and r2_acc > 0.995
    assert p_acc[6] == pytest.approx(p_theta[6], rel=0.03)  # swing-mode frequency
    # and it is far from the ruler + textbook value sqrt(g/L): the twin must identify it
    w_ruler = np.sqrt(GRAVITY / config.payload.cable_length)
    assert p_theta[6] / w_ruler > 1.05
