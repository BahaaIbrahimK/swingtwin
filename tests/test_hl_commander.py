"""High-level commander and planner replica (pptraj.c, planner.c, crtp_commander_high_level.c).

The tests pin down the behaviours a flight script depends on: the polynomial's boundary
conditions, planning from the *current* setpoint (pos, vel, acc) rather than from rest, the linear
and relative variants, the shortest yaw rotation, the planner state machine (takeoff only from
IDLE, land ending in IDLE, stop), 100 Hz setpoints, the null setpoint while idle, and blocking.
"""

import math

import numpy as np
import pytest

from twin_core.firmware.controller_pid import STAB_ABS, STAB_DISABLE
from twin_core.firmware.hl_commander import EBUSY, HighLevelCommander
from twin_core.firmware.planner import (
    Planner,
    Poly4d,
    TrajectoryState,
    TrajEval,
    normalize_radians,
    poly4d_eval,
    poly7_nojerk,
    polyder,
    polyval,
    shortest_signed_angle_radians,
)
from twin_core.models.trajectory import RestToRest


def derivs(p, t):
    d1 = polyder(p)
    d2 = polyder(d1)
    d3 = polyder(d2)
    return polyval(p, t), polyval(d1, t), polyval(d2, t), polyval(d3, t)


# ---------------------------------------------------------------- pptraj.c
def test_poly7_nojerk_meets_all_eight_boundary_conditions(rng):
    for _ in range(50):
        T = rng.uniform(0.3, 5.0)
        x0, dx0, ddx0, xf, dxf, ddxf = rng.normal(size=6)
        p = poly7_nojerk(T, x0, dx0, ddx0, xf, dxf, ddxf)
        np.testing.assert_allclose(derivs(p, 0.0), [x0, dx0, ddx0, 0.0], atol=1e-9)
        np.testing.assert_allclose(derivs(p, T), [xf, dxf, ddxf, 0.0], atol=1e-8)


def test_rest_to_rest_plan_is_the_step2_trajectory():
    """From rest, the planner's polynomial is the 7th-order smoothstep of trajectory.py."""
    T, a, b = 1.7, np.array([0.1, -0.3, 1.0]), np.array([0.6, 0.2, 1.4])
    ref = RestToRest(a, b, T)
    piece = Poly4d([poly7_nojerk(T, a[i], 0, 0, b[i], 0, 0) for i in range(3)]
                   + [poly7_nojerk(T, 0, 0, 0, 0, 0, 0)], T)
    for t in np.linspace(0, T, 23):
        ev = poly4d_eval(piece, t)
        p, v, acc = ref(t)
        np.testing.assert_allclose(ev.pos, p, atol=1e-12)
        np.testing.assert_allclose(ev.vel, v, atol=1e-11)
        np.testing.assert_allclose(ev.acc, acc, atol=1e-10)


def test_body_rates_from_flatness_have_the_right_sign():
    """A forward go_to starts with positive x-jerk: the thrust vector must tilt toward +x, i.e.
    a positive (right-handed) rotation about body y; yaw rate follows the yaw polynomial."""
    T = 2.0
    still = poly7_nojerk(T, 0, 0, 0, 0, 0, 0)
    piece = Poly4d([poly7_nojerk(T, 0, 0, 0, 1.0, 0, 0), still,
                    poly7_nojerk(T, 1, 0, 0, 1, 0, 0), still], T)
    ev = poly4d_eval(piece, 0.1)
    assert ev.jerk[0] > 0 and ev.omega[1] > 0 and abs(ev.omega[0]) < 1e-12
    hover_turn = Poly4d([still, still, poly7_nojerk(T, 1, 0, 0, 1, 0, 0),
                         poly7_nojerk(T, 0, 0, 0, 0.5, 0, 0)], T)
    ev = poly4d_eval(hover_turn, 0.6)  # level: omega_z = z_body.z * dyaw = dyaw
    assert ev.omega[2] == pytest.approx(derivs(hover_turn.p[3], 0.6)[1], rel=1e-12)


def test_angle_helpers_match_math3d():
    assert normalize_radians(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert normalize_radians(-3 * math.pi / 2) == pytest.approx(math.pi / 2)
    assert shortest_signed_angle_radians(math.radians(170), math.radians(-170)) == \
        pytest.approx(math.radians(20))
    assert shortest_signed_angle_radians(math.radians(-170), math.radians(170)) == \
        pytest.approx(math.radians(-20))


# ---------------------------------------------------------------- planner.c state machine
def rest(pos, yaw=0.0):
    z = np.zeros(3)
    return TrajEval(np.array(pos, dtype=float), z, z.copy(), z.copy(), z.copy(), yaw)


def test_takeoff_only_from_idle_and_hover_at_the_end():
    pl = Planner()
    assert pl.takeoff([0, 0, 0.03], 0.0, 1.0, 0.0, 2.0, t=1.0) == 0
    assert pl.state == TrajectoryState.FLYING
    assert pl.takeoff([0, 0, 0.03], 0.0, 1.5, 0.0, 2.0, t=1.5) == 1  # rejected while flying
    ev = pl.current_goal(10.0)  # long after the end: hover at the end point
    np.testing.assert_allclose(ev.pos, [0, 0, 1.0])
    np.testing.assert_allclose(ev.vel, 0.0)
    assert pl.state == TrajectoryState.FLYING


def test_land_goes_idle_when_finished_and_is_not_restartable_while_landing():
    pl = Planner()
    pl.takeoff([0, 0, 0.03], 0.0, 1.0, 0.0, 2.0, t=0.0)
    assert pl.land([0, 0, 1.0], 0.0, 0.0, 0.0, 3.0, t=5.0) == 0
    assert pl.state == TrajectoryState.LANDING
    assert pl.land([0, 0, 1.0], 0.0, 0.0, 0.0, 3.0, t=5.5) == 1
    pl.current_goal(7.0)
    assert pl.state == TrajectoryState.LANDING
    ev = pl.current_goal(8.0)  # finished: idle from now on (motors off), last eval returned
    assert pl.state == TrajectoryState.IDLE
    assert ev.pos[2] == pytest.approx(0.0)
    assert not pl.current_goal(8.01).is_valid()


def test_land_is_accepted_from_idle():
    pl = Planner()
    assert pl.land([0, 0, 0.5], 0.0, 0.0, 0.0, 1.0, t=0.0) == 0
    assert pl.state == TrajectoryState.LANDING


def test_go_to_replans_from_the_current_setpoint_smoothly(rng):
    """A second go_to issued mid-flight starts from the current planned pos, vel and acc
    (not from rest): the setpoint and its first two derivatives are continuous."""
    pl = Planner()
    pl.go_to_from(rest([0, 0, 1]), False, False, [1.0, 0.0, 1.0], 0.0, 2.0, t=0.0)
    t_switch = 0.8
    before = pl.current_goal(t_switch)
    assert np.linalg.norm(before.vel) > 0.1 and np.linalg.norm(before.acc) > 0.1
    pl.go_to(False, False, [1.0, 1.0, 1.2], 0.0, 2.5, t=t_switch)
    after = pl.current_goal(t_switch)
    np.testing.assert_allclose(after.pos, before.pos, atol=1e-12)
    np.testing.assert_allclose(after.vel, before.vel, atol=1e-12)
    np.testing.assert_allclose(after.acc, before.acc, atol=1e-12)
    np.testing.assert_allclose(pl.current_goal(t_switch + 2.5).pos, [1.0, 1.0, 1.2], atol=1e-12)


def test_linear_and_relative_go_to():
    pl = Planner()
    pl.go_to_from(rest([0.2, 0, 1]), True, True, [0.6, 0.0, 0.0], 0.0, 2.0, t=0.0)
    # relative: goal = start + offset; linear: constant velocity (goal - start) / T throughout
    np.testing.assert_allclose(pl.current_goal(2.0).pos, [0.8, 0, 1.0], atol=1e-12)
    for t in (0.0, 0.7, 1.4, 2.0):
        np.testing.assert_allclose(pl.current_goal(t).vel, [0.3, 0, 0], atol=1e-12)
    np.testing.assert_allclose(pl.current_goal(1.0).pos, [0.5, 0, 1.0], atol=1e-12)


def test_go_to_turns_the_short_way_round():
    pl = Planner()
    pl.go_to_from(rest([0, 0, 1], yaw=math.radians(170)), False, False, [0, 0, 1],
                  math.radians(-170), 1.0, t=0.0)
    yaws = [pl.current_goal(t).yaw for t in np.linspace(0, 1, 11)]
    assert np.all(np.diff(yaws) >= 0)  # increasing through 180 deg, not back through 0
    assert yaws[-1] == pytest.approx(math.radians(190))


# ---------------------------------------------------------------- crtp_commander_high_level.c
def test_setpoints_only_at_100_hz_and_null_while_idle():
    hl = HighLevelCommander()
    assert hl.get_setpoint((0.1, 0.2, 0.03), (0, 0, 0), 30.0, tick=7, t=0.007) is None
    sp = hl.get_setpoint((0.1, 0.2, 0.03), (0, 0, 0), 30.0, tick=10, t=0.010)
    assert sp is not None and all(m == STAB_DISABLE for m in sp.mode) and sp.thrust == 0.0
    # while idle the "last setpoint" follows the state estimate, so plans start where we are
    np.testing.assert_allclose(hl.pos, [0.1, 0.2, 0.03])
    assert hl.yaw == pytest.approx(math.radians(30.0))


def test_takeoff_starts_from_the_estimate_and_flies_abs_position_mode():
    hl = HighLevelCommander()
    hl.get_setpoint((0.1, 0.2, 0.03), (0, 0, 0), 0.0, tick=10, t=0.01)
    assert hl.takeoff(1.0, 2.0, t=0.01) == 0
    sp = hl.get_setpoint((0.1, 0.2, 0.03), (0, 0, 0), 0.0, tick=20, t=0.02)
    assert (sp.mode.x, sp.mode.y, sp.mode.z, sp.mode.yaw) == (STAB_ABS,) * 4
    assert (sp.mode.roll, sp.mode.pitch) == (STAB_DISABLE, STAB_DISABLE)
    assert sp.position[0] == pytest.approx(0.1) and sp.position[1] == pytest.approx(0.2)
    sp = hl.get_setpoint((0, 0, 0), (0, 0, 0), 0.0, tick=2010, t=2.01)
    np.testing.assert_allclose(sp.position, [0.1, 0.2, 1.0], atol=1e-12)


def test_stop_cuts_the_motors_and_go_to_from_idle_starts_at_the_estimate():
    """stop() makes the planner idle: the next setpoint is the null setpoint (motors off). That
    is why 'hold' must be a go_to to the current position, never stop()."""
    hl = HighLevelCommander()
    hl.get_setpoint((0, 0, 0.03), (0, 0, 0), 0.0, tick=10, t=0.01)
    hl.takeoff(1.0, 2.0, t=0.01)
    hl.get_setpoint((0, 0, 0.5), (0, 0, 0), 0.0, tick=1000, t=1.0)
    hl.stop()
    sp = hl.get_setpoint((0.05, 0, 0.7), (0, 0, -0.2), 0.0, tick=1010, t=1.01)
    assert all(m == STAB_DISABLE for m in sp.mode)
    np.testing.assert_allclose(hl.pos, [0.05, 0, 0.7])  # tracking the estimate again
    hl.go_to(0.05, 0.0, 0.7, 0.0, 1.0, t=1.01)
    first = hl.planner.current_goal(1.01)
    np.testing.assert_allclose(first.pos, [0.05, 0, 0.7])
    np.testing.assert_allclose(first.vel, [0, 0, -0.2])  # vel from the estimate, acc = 0
    np.testing.assert_allclose(first.acc, 0.0)


def test_blocked_commander_rejects_commands_and_stops_a_running_plan():
    hl = HighLevelCommander()
    hl.block(True)
    assert hl.takeoff(1.0, 2.0, t=0.0) == EBUSY
    assert hl.go_to(0, 0, 1, 0, 1.0, t=0.0) == EBUSY
    assert hl.land(0.0, 1.0, t=0.0) == EBUSY
    hl.block(False)
    assert hl.takeoff(1.0, 2.0, t=0.0) == 0
    hl.block(True)  # e.g. the supervisor no longer allows flight
    assert hl.state == TrajectoryState.IDLE
    assert hl.stop() == 0  # stop is never blocked
