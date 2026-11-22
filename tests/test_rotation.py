import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from twin_core.models.rotation import (
    quat_derivative,
    quat_from_axis_angle,
    quat_multiply,
    quat_to_euler_rpy,
    quat_to_rotmat,
)


def random_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def test_rotmat_matches_scipy(rng):
    """Our scalar-last convention must be exactly SciPy's (and the Crazyflie log's)."""
    for _ in range(50):
        q = random_quat(rng)
        np.testing.assert_allclose(quat_to_rotmat(q), Rotation.from_quat(q).as_matrix(), atol=1e-12)


def test_rotmat_is_proper_rotation(rng):
    R = quat_to_rotmat(random_quat(rng))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_product_composes_rotations(rng):
    a, b = random_quat(rng), random_quat(rng)
    np.testing.assert_allclose(
        quat_to_rotmat(quat_multiply(a, b)), quat_to_rotmat(a) @ quat_to_rotmat(b), atol=1e-12
    )


def test_axis_angle_yaw_90_maps_x_to_y():
    R = quat_to_rotmat(quat_from_axis_angle([0, 0, 1], np.pi / 2))
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_positive_pitch_tilts_thrust_toward_plus_x():
    """Right-handed rotation about +y tilts body z (thrust) toward world +x."""
    R = quat_to_rotmat(quat_from_axis_angle([0, 1, 0], np.deg2rad(10)))
    thrust_dir = R @ [0, 0, 1]
    assert thrust_dir[0] > 0
    assert quat_to_euler_rpy(quat_from_axis_angle([0, 1, 0], 0.3))[1] == pytest.approx(0.3)


def test_quat_derivative_integrates_constant_rate():
    """Integrating q_dot for a constant body rate reproduces the closed-form rotation."""
    w = np.array([0.3, -0.2, 0.5])
    q = np.array([0.0, 0.0, 0.0, 1.0])
    dt, n = 1e-4, 10000
    for _ in range(n):
        q = q + dt * quat_derivative(q, w)
        q /= np.linalg.norm(q)
    expected = quat_from_axis_angle(w, np.linalg.norm(w) * dt * n)
    assert abs(np.dot(q, expected)) == pytest.approx(1.0, abs=1e-7)
