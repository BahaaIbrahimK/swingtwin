"""The shared decision contract: routes and input shaping, uploaded-trajectory pieces, metrics."""

import math

import numpy as np
import pandas as pd
import pytest

from twin_core.decision.api import PayloadBelief, SwingForecast
from twin_core.decision.metrics import delivery_time, peak_swing_deg, total_swing_deg
from twin_core.decision.routes import (
    MAX_TRAJECTORY_PIECES,
    RouteSpec,
    shaper_impulses,
)
from twin_core.models.trajectory import RestToRest

W = 7.0  # rad/s, a swing mode like the identified one


# ---------------------------------------------------------------- shapers
@pytest.mark.parametrize("kind", ["none", "zv", "zvd"])
@pytest.mark.parametrize("zeta", [0.0, 0.1])
def test_impulses_sum_to_one_and_start_at_zero(kind, zeta):
    imp = shaper_impulses(kind, W, zeta)
    assert imp[0][0] == 0.0
    assert sum(a for _, a in imp) == pytest.approx(1.0)
    assert all(a > 0 for _, a in imp)


@pytest.mark.parametrize("kind", ["zv", "zvd"])
@pytest.mark.parametrize("zeta", [0.0, 0.1])
def test_shaper_cancels_residual_vibration_of_its_design_mode(kind, zeta):
    """Residual-vibration ratio of an impulse sequence on a mode (omega, zeta) is zero at design."""
    imp = shaper_impulses(kind, W, zeta)
    wd = W * math.sqrt(1 - zeta**2)
    tn = imp[-1][0]
    c = sum(a * math.exp(zeta * W * t) * math.cos(wd * t) for t, a in imp)
    s = sum(a * math.exp(zeta * W * t) * math.sin(wd * t) for t, a in imp)
    V = math.exp(-zeta * W * tn) * math.hypot(c, s)
    assert V == pytest.approx(0.0, abs=1e-12)


def test_zv_residual_follows_the_textbook_robustness_curve():
    """Undamped ZV designed at W, mode at r*W: V = |cos(pi r / 2)| (proposal Eq. residual)."""
    imp = shaper_impulses("zv", W, 0.0)
    for r in (0.9, 1.1, 1.3):
        w = r * W
        V = math.hypot(sum(a * math.cos(w * t) for t, a in imp), sum(a * math.sin(w * t) for t, a in imp))
        assert V == pytest.approx(abs(math.cos(math.pi * r / 2)), abs=1e-12)


def test_invalid_shaper_settings_are_rejected():
    with pytest.raises(ValueError):
        RouteSpec((0, 0, 1), (1, 0, 1), 2.0, shaper="zv")  # no omega_n
    with pytest.raises(ValueError):
        RouteSpec((0, 0, 1), (1, 0, 1), 2.0, shaper="zx", omega_n=W)
    with pytest.raises(ValueError):
        RouteSpec((0, 0, 1), (1, 0, 1), 0.0)


# ---------------------------------------------------------------- reference
def test_unshaped_route_is_the_go_to_polynomial():
    r = RouteSpec((0, 0, 1), (1, 0.5, 1.2), 2.0)
    ref = RestToRest([0, 0, 1], [1, 0.5, 1.2], 2.0)
    for t in np.linspace(-0.5, 2.5, 31):
        for a, b in zip(r.reference(t), ref(t)):
            np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("kind", ["zv", "zvd"])
def test_shaped_route_starts_and_ends_at_rest(kind):
    r = RouteSpec((0, 0, 1), (1, 0, 1), 1.5, shaper=kind, omega_n=W, zeta=0.05)
    p0, v0, a0 = r.reference(0.0)
    p1, v1, a1 = r.reference(r.total_duration)
    np.testing.assert_allclose(p0, [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(p1, [1, 0, 1], atol=1e-12)
    np.testing.assert_allclose(np.concatenate([v0, a0, v1, a1]), 0.0, atol=1e-12)
    assert r.total_duration > r.duration


def test_shaping_lowers_the_peak_acceleration_of_the_same_move():
    plain = RouteSpec((0, 0, 1), (1, 0, 1), 1.5)
    zv = RouteSpec((0, 0, 1), (1, 0, 1), 1.5, shaper="zv", omega_n=W)
    assert zv.peak_acceleration() < plain.peak_acceleration()
    assert plain.peak_acceleration() == pytest.approx(RestToRest([0, 0, 1], [1, 0, 1], 1.5).peak_acceleration, rel=1e-3)


# ---------------------------------------------------------------- uploaded trajectory
@pytest.mark.parametrize("kind", ["none", "zv", "zvd"])
def test_poly4d_pieces_reproduce_the_reference(kind):
    r = RouteSpec((0.2, -0.1, 1.0), (1.2, 0.4, 1.3), 1.4, shaper=kind, omega_n=W, zeta=0.08)
    pieces = r.poly4d_pieces()
    assert 1 <= len(pieces) <= MAX_TRAJECTORY_PIECES
    assert sum(p.duration for p in pieces) == pytest.approx(r.total_duration)
    t0 = 0.0
    for p in pieces:
        for u in np.linspace(0.0, p.duration, 9):
            np.testing.assert_allclose(p.evaluate(u), r.reference(t0 + u)[0], atol=1e-9)
        t0 += p.duration


def test_pieces_are_continuous_up_to_acceleration():
    r = RouteSpec((0, 0, 1), (1, 0, 1), 1.5, shaper="zvd", omega_n=W, zeta=0.05)
    pieces = r.poly4d_pieces()
    P = np.polynomial.polynomial
    for a, b in zip(pieces, pieces[1:]):
        for deriv in range(3):
            ca, cb = np.array(a.x), np.array(b.x)
            for _ in range(deriv):
                ca, cb = P.polyder(ca), P.polyder(cb)
            assert P.polyval(a.duration, ca) == pytest.approx(P.polyval(0.0, cb), abs=1e-9)


# ---------------------------------------------------------------- metrics and belief
def _truth(t, theta_x, payload_x):
    return pd.DataFrame({"t": t, "theta_x": theta_x, "theta_y": np.zeros_like(t),
                         "payload_x": payload_x, "payload_y": np.zeros_like(t)})


def test_total_swing_combines_axes():
    df = pd.DataFrame({"theta_x": [math.radians(3)], "theta_y": [math.radians(4)]})
    assert total_swing_deg(df)[0] == pytest.approx(5.0, abs=0.02)


def test_peak_swing_and_delivery_time():
    t = np.arange(0, 10, 0.01)
    theta = np.radians(10) * np.exp(-0.5 * t) * np.cos(7 * t) * (t > 1)
    px = np.clip(t - 1, 0, 1)  # arrives at x = 1 m at t = 2 s
    df = _truth(t, theta, px)
    # exact first extremum after t = 1 s of e^(-s t) cos(w t): tan(w t) = -s/w near w t = 3 pi
    s_, w_ = 0.5, 7.0
    t_star = (3 * math.pi - math.atan(s_ / w_)) / w_
    expected = 10 * math.exp(-s_ * t_star) * w_ / math.hypot(w_, s_)
    assert peak_swing_deg(df) == pytest.approx(expected, rel=1e-3)  # 10 ms sampling
    dt = delivery_time(df, (1.0, 0.0), t_start=1.0)
    # the envelope 10 e^(-0.5 t) falls below 2 deg at t = 2 ln 5; the last peak above 2 deg is at
    # most half a swing period (pi/7) earlier. Reported from t_start = 1 s.
    t_env = 2 * math.log(5)
    assert t_env - math.pi / 7 - 1.0 <= dt <= t_env - 1.0
    assert delivery_time(df, (5.0, 0.0), t_start=1.0) == math.inf  # never reaches that goal


def test_belief_sampling_and_construction():
    belief = PayloadBelief.from_identification({"payload_mass_g": 12.0, "payload_mass_std_g": 0.3,
                                                "length_m": 0.25, "length_std_m": 0.003})
    s = belief.sample(4000, np.random.default_rng(0))
    assert s.shape == (4000, 3)
    assert s[:, 0].mean() == pytest.approx(0.012, rel=0.01)
    assert s[:, 1].std() == pytest.approx(0.003, rel=0.1)
    f = SwingForecast(np.array([5.0, 9.0, 16.0, 12.0]), np.array([2.0, 2.1, 2.5, 2.2]), 1.5)
    assert f.p_exceed(15.0) == 0.25
    assert f.delivery_quantile(0.5) == pytest.approx(2.15)
