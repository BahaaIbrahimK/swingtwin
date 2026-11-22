"""Step 4: identification of payload mass, cable length and the hidden swing, against truth."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twin_core.identification.mass import (
    block_bootstrap_mean_std,
    calibrate_thrust,
    estimate_payload_mass,
)
from twin_core.identification.pipeline import identify_flight
from twin_core.identification.validation import SCALE_STD_KG, monte_carlo, run_case
from twin_core.models.params import load_config
from twin_core.protocol import calibration_protocol, nudge_protocol
from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import meta_for, run_protocol

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


def _fly(config, protocol, noise=None, seed=0):
    opts = SimOptions(noise=noise or SimOptions().noise, seed=seed)
    return run_protocol(config, protocol, opts), meta_for(config, protocol, opts, CONFIG)


@pytest.fixture(scope="module")
def calibration(config):
    proto = calibration_protocol()
    res, _ = _fly(config.with_payload(None), proto, ASSUMED_INFLIGHT_NOISE, seed=21)
    return calibrate_thrust(res.logs["mot"], proto.windows("mass")[0], config.vehicle,
                            config.vehicle.mass, SCALE_STD_KG)


@pytest.fixture(scope="module")
def clean_flight(config):
    return _fly(config, nudge_protocol(0.25, 1.2))


@pytest.fixture(scope="module")
def noisy_flight(config):
    return _fly(config, nudge_protocol(0.25, 1.2), ASSUMED_INFLIGHT_NOISE, seed=22)


# ---------------------------------------------------------------- mass
def test_block_bootstrap_matches_ar1_theory():
    """For AR(1) noise the std of the mean is sigma*sqrt((1+rho)/((1-rho) n)); the naive iid
    formula is far too small. The block bootstrap must recover the correct value."""
    rng = np.random.default_rng(5)
    rho, n = 0.9, 4000
    e = rng.normal(size=n)
    x = np.zeros(n)
    for k in range(1, n):
        x[k] = rho * x[k - 1] + e[k]
    theory = x.std() * np.sqrt((1 + rho) / ((1 - rho) * n))
    assert block_bootstrap_mean_std(x, block=200) == pytest.approx(theory, rel=0.3)
    assert x.std() / np.sqrt(n) < 0.4 * theory


def test_calibration_of_the_nominal_drone_is_unity(calibration):
    assert calibration.kappa == pytest.approx(1.0, abs=5e-3)


def test_payload_mass_within_one_gram(config, calibration, noisy_flight):
    res, meta = noisy_flight
    (window,) = meta["protocol"]["windows"]["mass"]
    est = estimate_payload_mass(res.logs["mot"], window, config.vehicle, calibration)
    assert abs(est.value - config.payload.mass) < 1e-3
    assert est.std < 0.5e-3
    assert abs(est.value - config.payload.mass) < 3 * est.std  # honest uncertainty


def test_invalid_rpm_samples_are_ignored(config, calibration, noisy_flight):
    res, meta = noisy_flight
    (window,) = meta["protocol"]["windows"]["mass"]
    mot = res.logs["mot"].copy()
    mot.loc[mot.index[::7], "motor.m3_rpm"] = 65535  # every 7th sample invalid on one motor
    clean = estimate_payload_mass(res.logs["mot"], window, config.vehicle, calibration).value
    dirty = estimate_payload_mass(mot, window, config.vehicle, calibration).value
    assert dirty == pytest.approx(clean, abs=2e-4)


def test_calibration_cancels_a_thrust_curve_error():
    """The real props give 5 % more thrust than the paper curve the twin uses: the absolute
    method is off by grams, the calibrated ratio method is not."""
    case = run_case(CONFIG, seed=31, noise=ASSUMED_INFLIGHT_NOISE, thrust_curve_error=0.05)
    assert case["kappa"] == pytest.approx(1.05, rel=5e-3)
    assert abs(case["mass_error_g"]) < 1.0
    twin = load_config(CONFIG)
    absolute_error_g = 1e3 * 0.05 * (twin.vehicle.mass + twin.payload.mass)  # ~3 g
    assert absolute_error_g > 2.5


# ---------------------------------------------------------------- swing
def test_length_from_a_clean_flight(config, calibration, clean_flight):
    res, meta = clean_flight
    out = identify_flight(res.logs, meta, config, calibration)
    assert out.swing.length == pytest.approx(config.payload.cable_length, rel=0.01)


def test_length_and_hidden_swing_from_a_noisy_flight(config, calibration, noisy_flight):
    res, meta = noisy_flight
    out = identify_flight(res.logs, meta, config, calibration)
    L = config.payload.cable_length
    assert out.swing.length == pytest.approx(L, rel=0.05)  # proposal budget: +/- 10 %
    lo, hi = out.length_interval()
    assert lo <= L <= hi
    rec = out.reconstruction
    truth = np.interp(rec.index, res.truth.index, res.truth.theta_x)
    err = np.degrees(rec.theta_x.to_numpy() - truth)
    assert np.sqrt(np.mean(err**2)) < 1.0  # proposal budget: <= 3 deg RMS
    assert np.mean(np.abs(err) < 2 * np.degrees(rec.theta_x_std)) > 0.85
    assert out.swing.measurement_noise_std / 9.81 == pytest.approx(0.03, rel=0.1)


def test_summary_is_serialisable(config, calibration, noisy_flight):
    import json

    res, meta = noisy_flight
    out = identify_flight(res.logs, meta, config, calibration)
    text = json.dumps(out.summary())
    assert "length_95_m" in text and "payload_mass_g" in text


@pytest.mark.slow
def test_monte_carlo_accuracy_and_coverage():
    """Six independent noisy cases: every estimate inside the proposal budgets, and the 95 %
    intervals cover the truth in (at least) 5 of 6 cases."""
    table = monte_carlo(CONFIG, seeds=range(101, 107), noise=ASSUMED_INFLIGHT_NOISE)
    assert (table.mass_error_g.abs() < 1.0).all()
    assert (table.length_error_pct.abs() < 10.0).all()
    assert table.length_covered_95.sum() >= 5
    assert table.mass_covered_95.sum() >= 5
    assert (table.theta_rms_deg < 3.0).all()
