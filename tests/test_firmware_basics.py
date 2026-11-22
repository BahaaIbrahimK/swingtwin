"""Firmware replica building blocks: the lpf2p filter and the generic PID."""

import math

import numpy as np
import pytest
from scipy import signal

from twin_core.firmware.filters import Lpf2p
from twin_core.firmware.pid import Pid


# ---------------------------------------------------------------- lpf2p
@pytest.mark.parametrize("cutoff", [30.0, 80.0])
def test_lpf2p_is_a_butterworth_with_exact_cutoff(cutoff):
    """Bilinear transform with pre-warping: |H| = 1/sqrt(2) exactly at the cutoff."""
    f = Lpf2p(1000.0, cutoff)
    b = [f.b0, f.b1, f.b2]
    a = [1.0, f.a1, f.a2]
    w, h = signal.freqz(b, a, worN=[0.0, cutoff, 3 * cutoff], fs=1000.0)
    assert abs(h[0]) == pytest.approx(1.0, abs=1e-12)  # unit DC gain
    assert abs(h[1]) == pytest.approx(1 / math.sqrt(2), abs=1e-9)  # -3 dB at the cutoff
    assert abs(h[2]) < 0.15  # 2nd order: about -19 dB at 3x the cutoff
    # matches SciPy's Butterworth design exactly
    b_ref, a_ref = signal.butter(2, cutoff, fs=1000.0)
    np.testing.assert_allclose(b, b_ref, atol=1e-12)
    np.testing.assert_allclose(a, a_ref, atol=1e-12)


def test_lpf2p_time_domain_matches_scipy_lfilter():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    f = Lpf2p(1000.0, 30.0)
    y = [f.apply(v) for v in x]
    y_ref = signal.lfilter([f.b0, f.b1, f.b2], [1.0, f.a1, f.a2], x)
    np.testing.assert_allclose(y, y_ref, atol=1e-12)


def test_lpf2p_reset_settles_at_constant_input():
    f = Lpf2p(1000.0, 30.0)
    assert f.reset(1.0) == pytest.approx(1.0)
    assert all(f.apply(1.0) == pytest.approx(1.0) for _ in range(10))


def test_lpf2p_guard_recovers_from_overflowed_state():
    """The guard replaces a non-finite new delay element by the sample; the output still uses
    the old (infinite) delay elements, so it recovers once both have been flushed: on the third
    sample. Traced by hand from filter.c."""
    f = Lpf2p(1000.0, 30.0)
    f.reset(0.5)
    f.d1 = float("inf")  # e.g. after an overflow
    outputs = [f.apply(0.5) for _ in range(3)]
    assert not math.isfinite(outputs[0]) and not math.isfinite(outputs[1])
    assert math.isfinite(outputs[2])


def test_lpf2p_nan_input_poisons_the_filter_as_in_firmware():
    """Faithful to filter.c: d0 = sample when d0 is not finite, so a NaN *input* stays NaN.
    Sensor models feeding this filter must therefore never produce NaN."""
    f = Lpf2p(1000.0, 30.0)
    f.reset(0.5)
    f.apply(float("nan"))
    assert math.isnan(f.apply(0.5))


# ---------------------------------------------------------------- pid
def test_pid_terms_one_step():
    pid = Pid(kp=2.0, ki=3.0, kd=0.5, kff=0.1, dt=0.01, desired=1.0)
    pid.reset(0.2)
    out = pid.update(0.3)
    err = 0.7
    assert pid.out_p == pytest.approx(2.0 * err)
    assert pid.out_d == pytest.approx(0.5 * -(0.3 - 0.2) / 0.01)  # derivative of measurement
    assert pid.out_i == pytest.approx(3.0 * err * 0.01)
    assert pid.out_ff == pytest.approx(0.1 * 1.0)
    assert out == pytest.approx(pid.out_p + pid.out_d + pid.out_i + pid.out_ff)


def test_pid_has_no_derivative_kick_on_setpoint_step():
    pid = Pid(kp=0.0, ki=0.0, kd=1.0, kff=0.0, dt=0.01)
    pid.reset(0.0)
    pid.desired = 100.0  # big setpoint jump, constant measurement
    assert pid.update(0.0) == 0.0


def test_pid_integral_and_output_limits():
    pid = Pid(kp=0.0, ki=1.0, kd=0.0, kff=0.0, dt=1.0, desired=10.0)
    pid.i_limit = 25.0
    for _ in range(5):
        pid.update(0.0)
    assert pid.integ == 25.0
    pid.output_limit = 7.0
    assert pid.update(0.0) == 7.0


def test_zero_limits_mean_unlimited():
    pid = Pid(kp=1.0, ki=0.0, kd=0.0, kff=0.0, dt=0.01, desired=1e6)
    pid.output_limit = 0.0
    assert pid.update(0.0) == pytest.approx(1e6)


def test_yaw_error_wraps_through_180():
    pid = Pid(kp=1.0, ki=0.0, kd=0.0, kff=0.0, dt=0.01, desired=170.0)
    pid.reset(-170.0)
    assert pid.update(-170.0, is_yaw_angle=True) == pytest.approx(-20.0)  # not +340
