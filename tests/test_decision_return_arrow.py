"""The return arrow: uploaded trajectories in the firmware replica, the cflib facade and the full
virtual Crazyflie (crtp_commander_high_level.c, planner.c, pptraj.c, crtp_mem.c at 54f31e2;
cflib 0.1.34 mem/trajectory_memory.py and high_level_commander.py).

Expected values are derived by hand from the cited firmware code (docs/hl_commander_facts.md,
section S7), not from the replica.
"""

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from twin_core.decision.execute import fly_route_in_crazyflie
from twin_core.decision.routes import RouteSpec
from twin_core.decision.simulate import simulate_outcome
from twin_core.firmware.hl_commander import (
    EBUSY,
    ENOEXEC,
    MAX_POLY4D_PIECES,
    TRAJECTORY_MEMORY_SIZE,
    HighLevelCommander,
    TrajectoryUndefinedBehaviour,
    pack_poly4d,
)
from twin_core.firmware.planner import POLY4D_SIZE, TrajectoryState
from twin_core.models.params import load_config
from twin_core.sim.cflib_facade import MemoryElement, Poly4D, SimCrazyflie, SyncCrazyflie
from twin_core.sim.crazyflie import CrazyflieSim

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml")
P = np.polynomial.polynomial
W, Z = 7.0, 0.1  # a swing mode like the identified one


def _routes():
    return [RouteSpec((0.2, -0.1, 1.0), (1.2, 0.4, 1.1), 1.5),
            RouteSpec((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), 1.0, shaper="zv", omega_n=W, zeta=Z),
            RouteSpec((0.0, 0.5, 0.8), (-0.5, 1.5, 1.0), 1.2, shaper="zvd", omega_n=W, zeta=Z,
                      yaw_rad=0.3)]


def _upload(hl: HighLevelCommander, pieces, offset=0) -> None:
    data = b"".join(pack_poly4d(p.duration, p.x, p.y, p.z, p.yaw) for p in pieces)
    assert hl.write_trajectory(offset, data)


def _f32(values):
    return np.array(struct.unpack(f"<{len(values)}f", struct.pack(f"<{len(values)}f", *values)))


def _float32_reference(pieces, t):
    """The uploaded pieces evaluated by hand (numpy) from their float32 coefficients."""
    for p in pieces:
        d = float(_f32([p.duration])[0])
        if t <= d:
            cs = [_f32(c) for c in (p.x, p.y, p.z)]
            return (np.array([P.polyval(t, c) for c in cs]),
                    np.array([P.polyval(t, P.polyder(c)) for c in cs]))
        t -= d
    raise AssertionError("past the end")


def _setpoint(hl: HighLevelCommander, t: float):
    """The HL setpoint at time t (tick 0 is a 100 Hz tick; the time is passed separately)."""
    sp = hl.get_setpoint((0, 0, 0), (0, 0, 0), 0.0, 0, t)
    assert sp is not None
    return sp


# ---------------------------------------------------------------- trajectory memory
def test_memory_is_4096_bytes_and_refuses_writes_past_the_end():
    hl = HighLevelCommander()
    assert hl.trajectory_mem_size() == TRAJECTORY_MEMORY_SIZE == 4096
    assert POLY4D_SIZE == 132 and MAX_POLY4D_PIECES == 31  # 31 x 132 = 4092 bytes
    assert hl.write_trajectory(4090, b"\x01" * 6)
    assert not hl.write_trajectory(4090, b"\x02" * 7)  # all or nothing (L1051-1054)
    assert hl.read_trajectory(4090, 6) == b"\x01" * 6
    assert hl.read_trajectory(4090, 7) is None


def _hover_pieces(n, z=1.0):
    return [Poly4D(0.1, Poly4D.Poly([0.0] * 8), Poly4D.Poly([0.0] * 8),
                   Poly4D.Poly([z] + [0.0] * 7), Poly4D.Poly([0.0] * 8)) for _ in range(n)]


def test_31_pieces_fit_and_32_fail_at_the_packet_that_crosses_the_end():
    sim = CrazyflieSim(CONFIG)
    assert sim.upload_trajectory(_hover_pieces(31))
    sim2 = CrazyflieSim(CONFIG)
    assert not sim2.upload_trajectory(_hover_pieces(32))
    writes = [c for c in sim2.command_log if c["type"] == "mem_write"]
    # 24-byte packets: the one at 4080 (4080 + 24 > 4096) is refused and ends the upload
    assert writes[-1]["addr"] == 4080 and writes[-1]["result"] is False
    assert all(w["result"] for w in writes[:-1]) and len(writes) == 4080 // 24 + 1
    data = b"".join(bytes(p.pack()) for p in _hover_pieces(32))
    assert sim2.mem_read(0, 4080) == data[:4080]  # earlier packets stay written
    assert sim2.mem_read(4080, 16) == bytes(16)  # the refused packet wrote nothing


def test_cflib_trajectory_memory_api():
    cf = SimCrazyflie()
    mems = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)
    assert len(mems) == 1 and mems[0].size == 4096
    mem = mems[0]
    mem.trajectory = _hover_pieces(32)
    assert mem.write_data(lambda m, a: None) == 32 * 132  # returns the byte count, like cflib
    assert mem.write_data_sync() is False
    mem.trajectory = _hover_pieces(31)
    assert mem.write_data_sync() is True
    with pytest.raises(struct.error):  # n_pieces is a uint8 in the packet
        cf.high_level_commander.define_trajectory(1, 0, 300)


# ---------------------------------------------------------------- playing an uploaded route
@pytest.mark.parametrize("route", _routes(), ids=["plain", "zv", "zvd_yaw"])
def test_uploaded_route_setpoint_equals_the_route_reference(route):
    pieces = route.poly4d_pieces()
    hl = HighLevelCommander()
    _upload(hl, pieces)
    assert hl.define_trajectory(3, 0, len(pieces)) == 0
    t0 = 0.5
    assert hl.start_trajectory(3, 1.0, False, False, False, t0) == 0
    assert hl.state == TrajectoryState.FLYING
    worst_p = worst_v = 0.0
    for k in range(int(route.total_duration * 100) + 1):
        t_local = k * 0.01
        sp = _setpoint(hl, t0 + t_local)
        p_ref, v_ref, a_ref = route.reference(t_local)
        p32, v32 = _float32_reference(pieces, t_local)
        # the replica evaluates exactly what is stored (float32 coefficients) ...
        np.testing.assert_allclose(sp.position, p32, atol=1e-12)
        np.testing.assert_allclose(sp.velocity, v32, atol=1e-11)
        # ... which is the route up to the float32 storage of the coefficients
        worst_p = max(worst_p, np.abs(np.subtract(sp.position, p_ref)).max())
        worst_v = max(worst_v, np.abs(np.subtract(sp.velocity, v_ref)).max())
        assert sp.yaw_deg == pytest.approx(math.degrees(route.yaw_rad), abs=1e-5)
    assert worst_p <= 2e-6 and worst_v <= 1e-5
    # after the end: the end point is held, at rest, still FLYING (hover at the end point)
    sp = _setpoint(hl, t0 + route.total_duration + 0.5)
    np.testing.assert_allclose(sp.position, route.goal, atol=2e-6)
    assert sp.velocity == (0.0, 0.0, 0.0)
    assert hl.state == TrajectoryState.FLYING and hl.is_trajectory_finished(t0 + 10)


@pytest.mark.parametrize("route", _routes()[:2], ids=["plain", "zv"])
def test_float64_pieces_reproduce_the_route_to_1e9(route):
    """With the same pieces held in float64 (no memory), the planner path is exact."""
    from twin_core.firmware.planner import PiecewiseTraj, Planner, Poly4d

    pieces = [Poly4d([list(p.x), list(p.y), list(p.z), list(p.yaw)], p.duration)
              for p in route.poly4d_pieces()]
    planner = Planner()
    traj = PiecewiseTraj(pieces=pieces, t_begin=2.0)
    planner.start_trajectory(traj, False, False, False, np.zeros(3), 0.0)
    for t_local in np.linspace(0.0, route.total_duration, 37):
        ev = planner.current_goal(2.0 + t_local)
        p_ref, v_ref, a_ref = route.reference(t_local)
        np.testing.assert_allclose(ev.pos, p_ref, atol=1e-9)
        np.testing.assert_allclose(ev.vel, v_ref, atol=1e-9)
        np.testing.assert_allclose(ev.acc, a_ref, atol=1e-8)


def test_time_scale_stretches_time():
    """time_scale s: position p(t/s), velocity p'(t/s)/s, acceleration p''(t/s)/s^2, finished
    after s times the duration (pptraj.c L351-383, polystretchtime)."""
    route = _routes()[1]
    pieces = route.poly4d_pieces()
    hl = HighLevelCommander()
    _upload(hl, pieces)
    hl.define_trajectory(0, 0, len(pieces))
    s = 2.0
    hl.start_trajectory(0, s, False, False, False, 1.0)
    for t_local in (0.13, 0.77, 1.5, 2.2):
        sp = _setpoint(hl, 1.0 + t_local)
        p, v, a = route.reference(t_local / s)
        np.testing.assert_allclose(sp.position, p, atol=2e-6)
        np.testing.assert_allclose(sp.velocity, np.asarray(v) / s, atol=1e-5)
        np.testing.assert_allclose(sp.acceleration, np.asarray(a) / s**2, atol=1e-4)
    total = route.total_duration * s
    assert not hl.is_trajectory_finished(1.0 + total - 0.02)
    assert hl.is_trajectory_finished(1.0 + total + 1e-6)


def test_relative_position_starts_from_the_last_setpoint():
    route = _routes()[0]
    pieces = route.poly4d_pieces()
    hl = HighLevelCommander()
    hl.pos = np.array([2.0, -1.0, 0.5])  # last known setpoint (e.g. hovering there)
    _upload(hl, pieces)
    hl.define_trajectory(0, 0, len(pieces))
    hl.start_trajectory(0, 1.0, True, False, False, 0.0)
    shift = np.array([2.0, -1.0, 0.5]) - np.array(route.start)
    for t_local in (0.0, 0.4, 1.0, 1.5):
        sp = _setpoint(hl, t_local)
        np.testing.assert_allclose(sp.position, route.reference(t_local)[0] + shift, atol=2e-6)


def _line_piece(x0, slope, z, duration=2.0):
    return [(duration, [x0, slope] + [0.0] * 6, [0.0] * 8, [z] + [0.0] * 7, [0.0] * 8)]


def _upload_raw(hl, rows):
    data = b"".join(pack_poly4d(*row) for row in rows)
    assert hl.write_trajectory(0, data)
    hl.define_trajectory(0, 0, len(rows))


def test_relative_yaw_rotates_about_the_world_z_axis():
    """x(t) = 0.5 t from (0, 0, 1), started at (1, 2, 1.5) with yaw 90 deg: the move turns
    to +y, velocity rotated too, yaw += 90 deg (planner.c L340-354, pptraj.c L332-344)."""
    hl = HighLevelCommander()
    _upload_raw(hl, _line_piece(0.0, 0.5, 1.0))
    hl.pos, hl.yaw = np.array([1.0, 2.0, 1.5]), math.pi / 2
    hl.start_trajectory(0, 1.0, True, True, False, 0.0)
    for t in (0.0, 0.6, 1.4):
        sp = _setpoint(hl, t)
        np.testing.assert_allclose(sp.position, [1.0, 2.0 + 0.5 * t, 1.5], atol=1e-6)
        np.testing.assert_allclose(sp.velocity, [0.0, 0.5, 0.0], atol=1e-6)
        assert sp.yaw_deg == pytest.approx(90.0, abs=1e-5)


def test_relative_yaw_rotates_about_the_origin_not_the_start_point():
    """Firmware quirk (DERIVED): the shift is computed before the rotation, and the rotation is
    about the world origin, so a trajectory that does not start on the z axis does not begin at
    the current setpoint: p(0) = R p0 + (start - p0) = (0,1,1) + (-1,0,0) = (-1, 1, 1)."""
    hl = HighLevelCommander()
    _upload_raw(hl, _line_piece(1.0, 0.5, 1.0))
    hl.pos, hl.yaw = np.array([0.0, 0.0, 1.0]), math.pi / 2
    hl.start_trajectory(0, 1.0, True, True, False, 0.0)
    np.testing.assert_allclose(_setpoint(hl, 0.0).position, [-1.0, 1.0, 1.0], atol=1e-6)


def test_reversed_plays_the_route_backwards():
    """reversed: p(T - t), velocity -p'(T - t), acceleration p''(T - t) (pptraj.c L385-414);
    relative + reversed shifts the route's *end* onto the current setpoint."""
    route = _routes()[2]
    pieces = route.poly4d_pieces()
    T = route.total_duration
    hl = HighLevelCommander()
    _upload(hl, pieces)
    hl.define_trajectory(0, 0, len(pieces))
    hl.start_trajectory(0, 1.0, False, False, True, 0.0)
    for t in (0.0, 0.3, 0.9, 1.7, T):
        sp = _setpoint(hl, t)
        p, v, a = route.reference(T - t)
        np.testing.assert_allclose(sp.position, p, atol=2e-6)
        np.testing.assert_allclose(sp.velocity, -np.asarray(v), atol=1e-5)
        np.testing.assert_allclose(sp.acceleration, a, atol=1e-4)
    np.testing.assert_allclose(_setpoint(hl, T + 1.0).position, route.start, atol=2e-6)

    hl2 = HighLevelCommander()
    _upload(hl2, pieces)
    hl2.define_trajectory(0, 0, len(pieces))
    hl2.pos = np.array([3.0, 3.0, 1.0])
    hl2.start_trajectory(0, 1.0, True, False, True, 0.0)
    shift = np.array([3.0, 3.0, 1.0]) - np.array(route.goal)
    np.testing.assert_allclose(_setpoint(hl2, 0.0).position, [3.0, 3.0, 1.0], atol=2e-6)
    np.testing.assert_allclose(_setpoint(hl2, 0.8).position,
                               route.reference(T - 0.8)[0] + shift, atol=2e-6)


def test_undefined_ids_blocking_and_out_of_memory_definitions():
    hl = HighLevelCommander()
    assert hl.start_trajectory(5, 1.0, False, False, False, 0.0) == 0  # undefined: ignored
    assert hl.state == TrajectoryState.IDLE
    assert hl.define_trajectory(31, 0, 1) == ENOEXEC  # ids 0..30 (L815-817)
    assert hl.start_trajectory(31, 1.0, False, False, False, 0.0) == 0
    hl.block(True)
    assert hl.define_trajectory(2, 0, 1) == 0  # define has no blocked check
    assert hl.start_trajectory(2, 1.0, False, False, False, 0.0) == EBUSY
    hl.block(False)
    hl.define_trajectory(2, 132, 31)  # 132 + 31 * 132 > 4096: firmware reads past the array
    with pytest.raises(TrajectoryUndefinedBehaviour):
        hl.start_trajectory(2, 1.0, False, False, False, 0.0)


def test_memory_is_read_in_place_and_go_to_plans_from_the_trajectory():
    """trajectory.pieces points into the memory (L788): rewriting it changes what is flown. A
    go_to after the route plans from the held end point."""
    hl = HighLevelCommander()
    _upload_raw(hl, _line_piece(0.0, 0.5, 1.0))
    hl.start_trajectory(0, 1.0, False, False, False, 0.0)
    assert _setpoint(hl, 1.0).position[0] == pytest.approx(0.5)
    assert hl.write_trajectory(4, struct.pack("<f", 1.0))  # slope 0.5 -> 1.0, while flying
    assert _setpoint(hl, 1.5).position[0] == pytest.approx(1.5)
    end = _setpoint(hl, 3.0)
    assert end.position[0] == pytest.approx(2.0) and end.velocity == (0.0, 0.0, 0.0)
    hl.go_to(2.0, 1.0, 1.0, 0.0, 2.0, 3.0)
    np.testing.assert_allclose(_setpoint(hl, 3.0).position, [2.0, 0.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(_setpoint(hl, 5.0).position, [2.0, 1.0, 1.0], atol=1e-9)


# ---------------------------------------------------------------- facade and full simulator
def test_cflib_script_uploads_and_flies_a_route_on_the_virtual_crazyflie():
    route = _routes()[1]
    sim = CrazyflieSim(CONFIG)
    sim.reset_hover(position=route.start)
    with SyncCrazyflie("sim://cf21bl", cf=SimCrazyflie(sim=sim)) as scf:
        cf = scf.cf
        mem = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)[0]
        mem.trajectory = [Poly4D(p.duration, Poly4D.Poly(p.x), Poly4D.Poly(p.y), Poly4D.Poly(p.z),
                                 Poly4D.Poly(p.yaw)) for p in route.poly4d_pieces()]
        assert mem.write_data_sync()
        cf.high_level_commander.define_trajectory(1, 0, len(mem.trajectory))
        cf.sleep(0.5)
        cf.high_level_commander.start_trajectory(1, 1.0, relative_position=False)
        cf.sleep(0.75)
        np.testing.assert_allclose(sim.out.setpoint.position, route.reference(0.75)[0], atol=2e-6)
        cf.sleep(route.total_duration - 0.75 + 4.0)
        np.testing.assert_allclose(sim.x[:3], route.goal, atol=0.02)
    kinds = [c["type"] for c in sim.command_log]
    assert kinds.count("define_trajectory") == 1 and kinds.count("start_trajectory") == 1
    assert sim.command_log[-1]["result"] == 0


def test_uploaded_route_in_crazyflie_sim_matches_the_forecast_model():
    """Noise-free, the route flown through trajectory memory + HL commander + supervisor on the
    hybrid cable model scores the same as ``simulate_outcome`` (reference fed directly)."""
    route = RouteSpec((0, 0, 1), (1, 0, 1), 1.5, shaper="zvd", omega_n=W, zeta=Z)
    forecast = simulate_outcome(CONFIG, route, 0.012, 0.25, 0.13, settle_s=4.0)
    flown = fly_route_in_crazyflie(CONFIG, route, 0.012, 0.25, 0.13, settle_s=4.0)
    assert flown.upload_ok and flown.start_result == 0
    assert flown.outcome.peak_swing_deg == pytest.approx(forecast.peak_swing_deg, abs=1e-3)
    assert flown.outcome.delivery_time_s == pytest.approx(forecast.delivery_time_s, abs=0.011)
    assert flown.outcome.min_tension_n > 0.05 and flown.outcome.capped_ticks == 0
