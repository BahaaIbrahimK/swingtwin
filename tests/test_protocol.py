import numpy as np
import pytest

from twin_core.models.trajectory import RestToRest
from twin_core.protocol import FlightProtocol, GoTo, HoldFor, nudge_protocol


def test_segments_are_contiguous_and_sum_to_duration():
    p = nudge_protocol(0.25, 1.0)
    assert p.segments[0].t0 == 0.0
    for a, b in zip(p.segments, p.segments[1:]):
        assert a.t1 == b.t0 and a.end == b.start
    assert p.duration == pytest.approx(6 + 4 + 1 + 6 + 1 + 6)


def test_reference_is_continuous_and_matches_the_planner_polynomial():
    p = nudge_protocol(0.25, 1.0)
    t = np.arange(0.0, p.duration, 0.001)
    pos = np.array([p.reference(ti)[0] for ti in t])
    assert np.abs(np.diff(pos, axis=0)).max() < 1e-3  # no jumps at segment boundaries
    (n0, n1), _ = p.windows("nudge")
    move = RestToRest([0, 0, 1], [0.25, 0, 1], 1.0, n0)
    for ti in np.linspace(n0, n1, 7):
        np.testing.assert_allclose(p.reference(ti)[0], move(ti)[0])
    np.testing.assert_allclose(p.reference(p.duration + 1)[0], [0, 0, 1])  # back home


def test_windows_by_purpose():
    p = nudge_protocol(0.25, 1.0)
    assert p.windows("settle") == [(0.0, 6.0)]
    assert p.windows("mass") == [(6.0, 10.0)]
    assert p.windows("free_swing") == [(11.0, 17.0), (18.0, 24.0)]


def test_validation_enforces_settling_and_acceleration_limits():
    nudge_protocol(0.25, 1.0).validate()
    with pytest.raises(ValueError, match="acceleration"):
        nudge_protocol(0.5, 1.0).validate()  # 7.51 * 0.5 / 1 = 3.8 m/s^2
    short = FlightProtocol("short", (0, 0, 1), [HoldFor(2.0, "settle"), GoTo((0.1, 0, 1), 1.0)])
    with pytest.raises(ValueError, match="settle"):
        short.validate()


def test_cflib_commands_reproduce_the_timeline():
    p = nudge_protocol(0.25, 1.0)
    cmds = p.cflib_commands()
    assert [c["type"] for c in cmds] == ["wait", "wait", "go_to", "wait", "go_to", "wait"]
    goto = cmds[2]
    assert (goto["x"], goto["y"], goto["z"], goto["duration_s"]) == (0.25, 0.0, 1.0, 1.0)
    assert sum(c["duration_s"] for c in cmds) == pytest.approx(p.duration)


def test_rejects_non_positive_durations():
    with pytest.raises(ValueError):
        FlightProtocol("bad", (0, 0, 1), [HoldFor(0.0)])
