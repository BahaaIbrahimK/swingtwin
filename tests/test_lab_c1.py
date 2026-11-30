"""The C1 laboratory twin (``twin_core.lab``): measured values, lab geometry, ambient swing and
the in-loop wake calibration."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twin_core import lab
from twin_core.models.params import load_config

REPO = Path(__file__).resolve().parents[1]


def test_c1_config_carries_the_measured_mass_and_thrust_scale():
    base = load_config(lab.CONFIG_FILE)
    cfg = lab.c1_config()
    assert cfg.vehicle.mass == 0.042
    assert np.allclose(cfg.vehicle.thrust_coeffs,
                       0.9428508814270399 * np.asarray(base.vehicle.thrust_coeffs), rtol=1e-12)
    assert np.allclose(lab.c1_config(None).vehicle.thrust_coeffs, base.vehicle.thrust_coeffs)
    # the stored calibration is the source of the constant
    stored = json.loads((REPO / "docs/real_flights/results_real.json").read_text())
    assert lab.THRUST_SCALE == stored["identify"]["calibration"]["kappa"]
    assert lab.c1_noise() is not None and lab.NOISE_PRESET == "measured_c1"


def test_with_bead_converts_the_damping_rate():
    cfg = lab.with_bead(lab.c1_config(), 0.009, 0.19, 0.5)
    assert cfg.payload.mass == 0.009 and cfg.payload.cable_length == 0.19
    assert cfg.payload.pivot_damping == pytest.approx(0.5 * 0.009 * 0.19**2)


def test_trip_points_are_relative_to_the_take_off_spot_and_inside_the_safety_zone():
    s, b = lab.trip_points((0.4, -1.0))
    assert s == (0.4, -1.0, 1.5) and b == pytest.approx((1.15, -1.0, 1.5))
    s, b = lab.trip_points((0.0, 0.0), 0.5, direction=(0.0, -2.0), height=1.2)
    assert b == pytest.approx((0.0, -0.5, 1.2))
    with pytest.raises(ValueError):
        lab.trip_points(distance=1.1)  # beyond 1.2 m - 0.2 m margin
    with pytest.raises(ValueError):
        lab.trip_points(direction=(0.0, 0.0))


def test_ambient_swing_uses_the_hover_and_the_free_swing_tails():
    meta = {"protocol_t0_cf_s": 100.0,
            "protocol": {"windows": {"mass": [[2.0, 6.0]], "free_swing": [[8.0, 14.0],
                                                                           [16.0, 22.0]]}}}
    assert lab.ambient_windows(meta) == [(2.0, 6.0), (11.0, 14.0), (19.0, 22.0)]
    t = 100.0 + np.arange(0.0, 24.0, 0.01)
    th = np.where(((t - 100 >= 2) & (t - 100 < 6)) | ((t - 100 >= 11) & (t - 100 < 14))
                  | ((t - 100 >= 19) & (t - 100 < 22)), math.radians(4.0), math.radians(30.0))
    rec = pd.DataFrame({"theta_x": th, "theta_y": 0.0 * th}, index=t)
    assert lab.ambient_swing_rms(rec, meta) == pytest.approx(4.0, rel=1e-9)  # moves excluded


def test_fit_wake_solves_the_linear_variance_model():
    a, c = 9.0, 20.0
    qs = (0.0, 0.0, 1.0, 1.0, 3.0, 3.0)
    rms = [math.sqrt(a + c * q) for q in qs]
    w = lab.fit_wake(qs, rms, target_rms_deg=7.0)
    assert w.q_in == pytest.approx((49.0 - 9.0) / 20.0) and not w.saturated
    assert w.var_intercept_deg2 == pytest.approx(a) and w.var_slope_deg2_per_q == pytest.approx(c)
    low = lab.fit_wake(qs, rms, target_rms_deg=2.0)  # below the no-wake swing
    assert low.q_in == 0.0 and low.saturated
    with pytest.raises(ValueError):
        lab.fit_wake((1.0, 1.0), (3.0, 3.1), 5.0)


@pytest.mark.slow
def test_calibrate_wake_reproduces_a_known_intensity():
    """Simulate a 'real' ambient swing with a known q, then recover q (two seeds per point)."""
    true_q = 1.5
    target = lab._hover_swing_rms((lab.THRUST_SCALE, 0.009, 0.17, 0.5, true_q, 99, 30.0, 1.5))
    w = lab.calibrate_wake(0.009, 0.17, 0.5, target, workers=4)
    assert w.q_in == pytest.approx(true_q, rel=0.35)  # 30 s hovers: sampling error ~ 15-25 %
    assert w.grid_rms_deg[-1] > w.grid_rms_deg[0]
