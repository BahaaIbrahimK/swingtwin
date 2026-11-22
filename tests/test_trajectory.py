import numpy as np
import pytest

from twin_core.models.trajectory import RestToRest, smoothstep7


def test_smoothstep7_boundary_conditions():
    for tau, expected_s in [(0.0, 0.0), (1.0, 1.0)]:
        s, ds, dds, ddds = smoothstep7(tau)
        assert s == pytest.approx(expected_s)
        assert ds == pytest.approx(0.0) and dds == pytest.approx(0.0) and ddds == pytest.approx(0.0)


def test_derivatives_are_consistent_with_position():
    tau = np.linspace(0.01, 0.99, 500)
    h = 1e-6
    s_p, ds_p, dds_p, _ = smoothstep7(tau + h)
    s_m, ds_m, dds_m, _ = smoothstep7(tau - h)
    _, ds, dds, ddds = smoothstep7(tau)
    np.testing.assert_allclose((s_p - s_m) / (2 * h), ds, atol=1e-6)
    np.testing.assert_allclose((ds_p - ds_m) / (2 * h), dds, atol=1e-5)
    np.testing.assert_allclose((dds_p - dds_m) / (2 * h), ddds, atol=1e-4)


def test_move_reaches_goal_at_rest():
    traj = RestToRest(start=[0, 0, 1], goal=[1, 0.5, 1], duration=2.0, t0=1.0)
    p, v, a = traj(traj.end_time)
    np.testing.assert_allclose(p, [1, 0.5, 1])
    np.testing.assert_allclose(v, 0, atol=1e-12)
    np.testing.assert_allclose(a, 0, atol=1e-12)
    p, v, a = traj(0.5)  # before the start: still at rest at the start point
    np.testing.assert_allclose(p, [0, 0, 1])


def test_peak_acceleration_formula_matches_dense_sampling():
    traj = RestToRest(start=[0, 0, 1], goal=[1, 0, 1], duration=2.0)
    t = np.linspace(0, 2, 200001)
    acc = np.array([np.linalg.norm(traj(ti)[2]) for ti in t[::10]])
    assert traj.peak_acceleration == pytest.approx(acc.max(), rel=1e-5)
    assert traj.peak_acceleration == pytest.approx(7.5132 * 1.0 / 2.0**2, rel=1e-4)
