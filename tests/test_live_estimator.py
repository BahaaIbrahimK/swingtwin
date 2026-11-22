"""M4: the live swing estimator (twin_core.estimation).

Units on synthetic log streams (prediction step against the closed-form damped pendulum, the
measurement update against the Kalman-gain formula, gaps, late rows, reboots, gating, the
online block alignment against ``merge_blocks``, the NIS bounds), then on simulated noisy flights:
row-by-row equivalence with the offline ``kalman_filter``, and tracking of the hidden swing
on a new flight with the parameters identified on an earlier one."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm
from scipy.stats import chi2

from swingsim.twin import live_params_from
from twin_core.estimation import (AxisFilter, BlockAligner, LiveParams, LiveSwingEstimator,
                                  NisMonitor, estimates_frame, replay)
from twin_core.identification.mass import calibrate_thrust
from twin_core.identification.pipeline import identify_flight
from twin_core.identification.swing import kalman_filter, prepare_swing_data
from twin_core.identification.windows import detect_windows
from twin_core.models.params import load_config
from twin_core.models.pendulum import SwingModel
from twin_core.sensors.log_schema import merge_blocks, raw_columns, to_si
from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE
from twin_core.sim.crazyflie import CrazyflieSim
from twin_core.sim.recorder import FlightRecorder
from twin_core.sim.simulator import SimOptions

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"
DT = 0.01
P0 = LiveParams(length=0.25, damping=0.3, mass_ratio=0.26, biases=(0.0, 0.0),
                process_noise=0.05, measurement_noise_std=0.05)


# ====================================================================== synthetic streams
def swing_rows(params, theta0=(0.15, -0.08), n=400, z=1.0, start_ms=1000,
               phases=(("imu", 1), ("att", 5), ("kin", 7))):
    """Log rows of a level, motionless drone whose payload swings freely (noise-free, generated
    with the filter's own discrete model). Grid row k (time start + 7 + 10 k ms) carries theta_k;
    as in the firmware, att is sampled 2 ms before and imu 4 ms after the kin row."""
    gens = []
    for i in range(2):
        f = AxisFilter(params.model(i), 0.0, 0.0, 1.0, DT)
        f.initialize(math.nan, 0.0, 0.0, x0=(theta0[i], 0.0))
        gens.append(f)
    ph = dict(phases)
    mu = params.mass_ratio
    t_imu0 = start_ms + ph["imu"]  # the imu row of the period before the first grid row
    rows = [(t_imu0, "imu", [t_imu0, mu * theta0[0], mu * theta0[1], 1.0, 0.0, 0.0, 0.0])]
    truth = []
    for k in range(n):
        T = start_ms + ph["kin"] + 10 * k
        if k > 0:
            for f in gens:
                f.predict(0.0, 0.0)
        th = (gens[0].a, gens[1].a)
        truth.append((T, *th))
        rows.append((T - ph["kin"] + ph["att"], "att", [T - ph["kin"] + ph["att"], 0.0, 0.0, 0.0, 1.0]))
        rows.append((T, "kin", [T, 0.0, 0.0, z if np.isscalar(z) else z[k], 0.0, 0.0, 0.0]))
        rows.append((T - ph["kin"] + ph["imu"] + 10, "imu",
                     [T - ph["kin"] + ph["imu"] + 10, mu * th[0], mu * th[1], 1.0, 0.0, 0.0, 0.0]))
    rows.sort(key=lambda r: r[0])
    return [(b, r) for _, b, r in rows], np.array(truth)


def feed_all(est, rows):
    out = []
    for b, r in rows:
        out += est.feed(b, r)
    return out


# ====================================================================== filter algebra
def test_prediction_step_is_the_exact_damped_pendulum():
    """Free swing (no input, no process noise): 300 prediction steps follow the closed-form damped
    pendulum, theta(t) = e^(-bt/2) (theta0 cos wd t + (b theta0 / 2) / wd sin wd t), and the
    covariance is propagated as Phi^n P0 Phi^n'. One step adds the discrete white-acceleration
    noise q [[dt^3/3, dt^2/2], [dt^2/2, dt]]."""
    m = SwingModel(0.25, 0.3, 0.26)
    f = AxisFilter(m, 0.0, 0.0, 1.0, DT)
    th0 = 0.12
    f.initialize(math.nan, 0.0, 0.0, x0=(th0, 0.0), P0=((1e-3, 2e-4), (2e-4, 5e-3)))
    wf2 = 9.81 * 1.26 / 0.25
    wd = math.sqrt(wf2 - 0.3**2 / 4)
    for _ in range(300):
        f.predict(0.0, 0.0)
    t = 300 * DT
    expected = math.exp(-0.15 * t) * (th0 * math.cos(wd * t) + 0.15 * th0 / wd * math.sin(wd * t))
    assert f.a == pytest.approx(expected, abs=1e-10)
    A = np.array([[0.0, 1.0], [-wf2, -0.3]])
    Phi_n = expm(A * t)
    P_n = Phi_n @ np.array([[1e-3, 2e-4], [2e-4, 5e-3]]) @ Phi_n.T
    assert np.allclose([f.P_a, f.P_aw, f.P_w], [P_n[0, 0], P_n[0, 1], P_n[1, 1]], rtol=1e-9, atol=1e-15)

    q = 0.4
    g = AxisFilter(m, 0.0, q, 1.0, DT)
    g.initialize(math.nan, 0.0, 0.0, x0=(0.0, 0.0), P0=((0.0, 0.0), (0.0, 0.0)))
    g.predict(0.0, 0.0)
    assert [g.P_a, g.P_aw, g.P_w] == pytest.approx([q * DT**3 / 3, q * DT**2 / 2, q * DT], rel=1e-12)


def test_constant_tilt_makes_the_payload_trail_along_the_thrust_axis():
    """Input path: a held tilt drives the swing to theta = -tilt (cable along the thrust axis)."""
    f = AxisFilter(SwingModel(0.25, 0.8, 0.26), 0.0, 0.0, 1.0, DT)
    f.initialize(math.nan, 0.0, 0.0, x0=(0.0, 0.0))
    for _ in range(3000):
        f.predict(0.05, 0.0)
    assert f.a == pytest.approx(-0.05, abs=1e-6) and abs(f.w) < 1e-6


def test_measurement_update_is_the_kalman_gain_formula():
    m = SwingModel(0.3, 0.2, 0.3, 0.4)
    f = AxisFilter(m, 0.02, 0.1, 0.09, DT)
    P = np.array([[4e-3, 1e-3], [1e-3, 2e-2]])
    f.initialize(math.nan, 0.0, 0.0, x0=(0.05, -0.1), P0=P)
    y, tilt, vel = 0.37, 0.02, 0.3
    nu, S = f.update(y, tilt, vel)
    _, _, C, D = m.state_space()
    x = np.array([0.05, -0.1])
    nu_ref = y - (C @ x + D[0, 0] * tilt + D[0, 1] * vel + 0.02).item()
    S_ref = (C @ P @ C.T).item() + 0.09
    K = P @ C.T / S_ref
    x_ref = x + K[:, 0] * nu_ref
    P_ref = (np.eye(2) - K @ C) @ P
    assert nu == pytest.approx(nu_ref, rel=1e-12) and S == pytest.approx(S_ref, rel=1e-12)
    assert [f.a, f.w] == pytest.approx(list(x_ref), rel=1e-12)
    assert [f.P_a, f.P_aw, f.P_w] == pytest.approx([P_ref[0, 0], P_ref[0, 1], P_ref[1, 1]], rel=1e-12)


# ====================================================================== stream handling
def test_live_estimator_tracks_a_noise_free_swing():
    rows, truth = swing_rows(P0)
    E = feed_all(LiveSwingEstimator(P0, gate=False), rows)
    assert [round(e.t * 1000) for e in E] == list(truth[:, 0])  # one estimate per grid row
    th = np.array([e.theta for e in E])
    assert np.max(np.abs(th[100:] - truth[100:, 1:])) < 2e-4  # rad, after convergence
    assert all(e.status == "tracking" for e in E)


def test_gaps_are_predicted_through_with_growing_uncertainty():
    """0.3 s without any packet: the estimator still gives one estimate per grid step (pure
    model prediction, status 'coasting'), the uncertainty grows through the gap and shrinks
    again once measurements return."""
    rows, truth = swing_rows(P0, n=500)
    gap = (2500, 2800)  # ms
    kept = [(b, r) for b, r in rows if not gap[0] <= r[0] < gap[1]]
    est = LiveSwingEstimator(P0, gate=False)
    E = feed_all(est, kept)
    assert [round(e.t * 1000) for e in E] == list(truth[:, 0])  # no grid step skipped
    t = np.array([e.t for e in E])
    inside = (t * 1000 > gap[0] + 6) & (t * 1000 < gap[1] - 10)
    assert inside.sum() >= 27 and all(E[i].status == "coasting" for i in np.flatnonzero(inside))
    wf2 = 9.81 * 1.26 / 0.25
    V = np.array([wf2 * e.P[0][0] + e.P[0][2] for e in E])  # oscillator 'energy' variance
    idx = np.flatnonzero(inside)
    assert np.all(np.diff(V[idx]) > 0)
    before = idx[0] - 1
    assert E[idx[-1]].sigma[0] > 2 * E[before].sigma[0]  # 2.3x over 0.3 s
    assert E[idx[-1] + 60].sigma[0] < 1.5 * E[before].sigma[0]  # back after 0.6 s of data
    # during the gap the estimate is the model prediction from the last update
    ref = [AxisFilter(P0.model(i), 0.0, P0.process_noise, 1.0, DT) for i in range(2)]
    for i, f in enumerate(ref):
        f.initialize(math.nan, 0.0, 0.0, x0=(E[before].theta[i], E[before].rate[i]))
    for k in idx:
        for f in ref:
            f.predict(0.0, 0.0)
        assert E[k].theta == pytest.approx((ref[0].a, ref[1].a), abs=1e-12)
    assert all(np.isfinite(e.theta).all() for e in E)
    assert est.aligner.missing["imu"] >= 27


def test_missing_attitude_holds_the_input_instead_of_spoiling_the_state():
    """Dropped att packets: the row has no tilt, so the filter predicts with the last valid
    input (the offline filter would propagate NaN for the rest of the flight)."""
    rows, _ = swing_rows(P0)
    kept = [(b, r) for b, r in rows if not (b == "att" and 2000 <= r[0] < 2100)]
    E = feed_all(LiveSwingEstimator(P0, gate=False), kept)
    assert sum(e.status == "coasting" for e in E) == 10
    assert all(np.isfinite(e.theta).all() for e in E) and E[-1].status == "tracking"


def test_late_out_of_order_long_gaps_and_reboots():
    rows, _ = swing_rows(P0, n=300)
    est = LiveSwingEstimator(P0, gate=False)
    # att stays silent for 0.2 s: grid rows are completed without it after max_wait (40 ms)
    held = [(b, r) for b, r in rows if b == "att" and 1500 <= r[0] < 1700]
    stream = [(b, r) for b, r in rows if (b, r) not in held]
    n_before = len(feed_all(est, [x for x in stream if x[1][0] < 1700]))
    n_held = len(feed_all(est, held))  # they arrive now: too late for the rows already done
    assert est.aligner.late == 16 and n_held == 3  # the last 4 still complete 3 grid rows
    rest = [x for x in stream if x[1][0] >= 1700]
    stale = ("imu", next(r for b, r in rows if b == "imu"))  # a 1.5 s old packet, mid-stream
    mid = len(rest) // 2
    duplicate = next(x for x in reversed(rest[:mid]) if x[0] == "kin")  # the last kin again
    rest[mid:mid] = [stale, duplicate]
    E = feed_all(est, rest)
    assert n_before + n_held + len(E) == 300 and np.isfinite(E[-1].theta).all()
    assert est.aligner.out_of_order == 2 and est.reboots == 0
    # 1.5 s without data: predicted through (as kalman_filter), then pulled back by the data
    est2 = LiveSwingEstimator(P0, gate=False)
    E2 = feed_all(est2, [(b, r) for b, r in rows if not 1500 <= r[0] < 3000])
    assert len(E2) == 300 and all(np.isfinite(e.theta).all() for e in E2)
    assert sum(e.status == "coasting" for e in E2) >= 148
    assert E2[-1].status == "tracking" and E2[-1].sigma[0] < 0.01
    # the Crazyflie clock restarts (reboot): new grid
    est3 = LiveSwingEstimator(P0, gate=False)
    feed_all(est3, rows)
    rows2, _ = swing_rows(P0, n=50, start_ms=0)
    E3 = feed_all(est3, rows2)
    assert est3.reboots == 1 and len(E3) == 50 and round(E3[0].t * 1000) == 7


def test_no_identification_means_no_estimate():
    rows, _ = swing_rows(P0, n=100)
    est = LiveSwingEstimator(None, gate=False)
    E = feed_all(est, rows[:150])
    assert E and all(e.status == "no_identification" and e.theta is None for e in E)
    est.set_params(P0)
    assert est.feed_rows({"imu": [], "att": [], "kin": []}) == []
    E = feed_all(est, rows[150:])
    assert E[-1].status == "tracking" and E[-1].theta is not None


def test_gate_follows_the_height_and_new_parameters_wait_for_the_next_flight():
    """Active only above L + 0.10 m (string taut), off below L + 0.05 m. Parameters identified
    while tracking are used from the next activation."""
    n = 600
    z = np.concatenate([np.linspace(0.0, 1.0, 200), np.full(150, 1.0),
                        np.linspace(1.0, 0.0, 150), np.linspace(0.0, 1.0, 100)])
    rows, _ = swing_rows(P0, n=n, z=z)
    est = LiveSwingEstimator(P0)
    E = feed_all(est, rows[:3 * 250])
    zz = np.array([e.height for e in E])
    act = np.array([e.active for e in E])
    first = int(np.argmax(act))
    assert zz[first] > 0.35 >= zz[first - 1]
    p2 = LiveParams(**{**P0.__dict__, "length": 0.30})
    assert est.set_params(p2) is False and est.pending is p2 and est.params is P0
    E += feed_all(est, rows[3 * 250:])
    zz = np.array([e.height for e in E])
    act = np.array([e.active for e in E])
    off = first + int(np.argmin(act[first:]))
    assert zz[off] < 0.30 <= zz[off - 1]  # off below L + 0.05 m
    again = off + int(np.argmax(act[off:]))
    assert zz[again] > 0.40  # p2: L + 0.10 m with the new length
    assert est.params is p2 and est.pending is None


def test_online_alignment_reproduces_merge_blocks():
    """Grid times and the sample chosen for each block equal merge_blocks (nearest within 6 ms,
    grid starting at the latest first sample), for the firmware's block phases and another
    phase layout, with blocks starting in different periods, with and without 8 % of the packets
    lost (then samples exactly 6 ms away are decided by float rounding, as offline)."""
    rng = np.random.default_rng(1)
    for drop in (0.0, 0.08):
        for phases, starts in (({"imu": 1, "att": 5, "kin": 7}, {"imu": 1000, "att": 1000, "kin": 1010}),
                               ({"imu": 0, "att": 2, "kin": 9}, {"imu": 1020, "att": 1000, "kin": 1000})):
            raw = {}
            for b in ("imu", "att", "kin"):
                cols = raw_columns(b)
                t = starts[b] + phases[b] + 10 * np.arange(200)
                df = pd.DataFrame(np.column_stack([t, rng.normal(size=(200, len(cols) - 1))]),
                                  columns=cols).astype({cols[0]: "int64"})
                keep = rng.random(200) >= drop
                keep[0] = keep[-1] = True  # keep the grid's ends identical
                raw[b] = df[keep].reset_index(drop=True)
            merged = merge_blocks({b: to_si(b, raw[b]) for b in raw})
            al = BlockAligner()
            items = sorted([(int(r[0]), i, b, list(r)) for i, b in enumerate(raw)
                            for r in raw[b].itertuples(index=False, name=None)])
            grid = []
            for t, _, b, r in items:
                grid += al.push(b, t, r[1:])
            n = len(grid)
            assert n >= len(merged) - 1
            assert np.array_equal([g.t_s for g in grid], merged.index[:n])  # bit for bit
            for b, col, k in (("imu", "f_bx", 0), ("att", "qx", 0), ("kin", "vx", 3)):
                live = np.array([g.values[b][k] if g.values[b] is not None else np.nan for g in grid])
                scale = 9.81 if b == "imu" else 1.0
                assert np.allclose(live * scale, merged[col].to_numpy()[:n], equal_nan=True, atol=1e-12)


# ====================================================================== NIS monitor
def windows_consistent(mon, innovations, step=200):
    flags = []
    for k, row in enumerate(innovations):
        mon.add(list(row**2))
        if (k + 1) % step == 0:
            flags.append(mon.state()["consistent"])
    return np.array(flags, dtype=bool)


def ar1(rng, rho, n):
    e = rng.normal(size=(n, 2))
    x = np.zeros_like(e)
    x[0] = e[0]
    for k in range(1, n):
        x[k] = rho * x[k - 1] + math.sqrt(1 - rho**2) * e[k]
    return x


def test_nis_bounds_and_consistency_flag():
    mon = NisMonitor(window=200)
    assert mon.state()["consistent"] is None
    lo, hi = mon.bounds(400)
    assert lo == pytest.approx(chi2.ppf(0.025, 400) / 400) and hi == pytest.approx(chi2.ppf(0.975, 400) / 400)
    for _ in range(90):
        mon.add([1.0, 1.0])
    assert mon.state()["consistent"] is None  # window less than half full
    rng = np.random.default_rng(7)
    white = windows_consistent(NisMonitor(200), rng.normal(size=(400 * 200, 2)))
    assert 0.92 <= white.mean() <= 0.98  # nominal 95 %
    # correlated innovations (like the 30 Hz-filtered accelerometer): the AR(1) dof correction
    # restores the nominal rate; without it the test raises false alarms
    x = ar1(rng, 0.6, 400 * 200)
    assert 0.92 <= windows_consistent(NisMonitor(200, rho=0.6), x).mean() <= 0.98
    assert windows_consistent(NisMonitor(200, rho=0.0), x).mean() < 0.88
    # an overconfident filter (innovations 1.5x larger than it thinks) is flagged
    assert windows_consistent(NisMonitor(200), 1.5 * rng.normal(size=(100 * 200, 2))).mean() < 0.05


# ====================================================================== simulated flights
def fly(cfg, seed, hover_s=16.0, moves=((0.25, 0.0, 1.0, 1.2), (0.0, 0.0, 1.0, 1.2)), after_s=7.2):
    sim = CrazyflieSim(cfg, SimOptions(noise=ASSUMED_INFLIGHT_NOISE, seed=seed))
    rec = FlightRecorder(sim)
    sim.run(0.3)
    sim.arm()
    sim.run(0.6)
    sim.takeoff(1.0, 2.5)
    sim.run(2.5 + hover_s)
    for x, y, z, T in moves:
        sim.go_to(x, y, z, 0.0, T)
        sim.run(T + after_s)
    sim.land(0.0, 4.0)
    sim.run(6.0)
    rec.stop()
    return rec


@pytest.fixture(scope="module")
def flights():
    """Calibration hover (no payload), an identification flight and a different tracking flight
    (other seed, larger moves), all with the assumed in-flight sensor noise."""
    cfg = load_config(CONFIG)
    return {"cal": fly(cfg.with_payload(None), 101, hover_s=18.0, moves=()),
            "ident": fly(cfg, 102),
            "track": fly(cfg, 103, moves=((0.5, 0.0, 1.0, 1.5), (0.5, 0.5, 1.0, 1.2),
                                          (0.0, 0.0, 1.0, 2.0)))}


@pytest.fixture(scope="module")
def identified(flights):
    cfg = load_config(CONFIG)
    cal = flights["cal"]
    cw = detect_windows(cal.logs()["kin"], cal.commands())
    calib = calibrate_thrust(cal.logs()["mot"], cw.hover, cfg.vehicle, cfg.vehicle.mass, 1e-5)
    ident = flights["ident"]
    meta = ident.meta(str(CONFIG))
    meta["protocol"]["windows"] = detect_windows(ident.logs()["kin"],
                                                 ident.commands()).as_protocol_windows()
    res = identify_flight(ident.logs(), meta, cfg, calib)
    return res, live_params_from(res, cfg, calib), meta["protocol"]["windows"]


def offline(logs, params, window):
    data = prepare_swing_data(logs, window)
    outs = [kalman_filter(params.model(i), data.tilt[ax], data.vel[ax], data.y[ax],
                          params.biases[i], params.process_noise, params.measurement_noise_std**2,
                          data.dt, store=True) for i, ax in enumerate("xy")]
    return data, outs


def test_live_filter_reproduces_the_offline_filter_row_by_row(flights, identified):
    """The recorded identification flight fed one log row at a time, with the identified
    parameters fixed, gives the offline filtered estimates (theta, theta_dot, covariance) of
    identification.swing.kalman_filter, sample for sample. Also with the height gate: the live
    run then equals the offline filter started at the activation time."""
    _, p, win = identified
    logs = flights["ident"].logs()
    w = (win["mass"][0][0] + 0.0005, win["free_swing"][-1][1])
    data, outs = offline(logs, p, w)
    E = [e for e in replay(logs, LiveSwingEstimator(p, gate=False, start_t=w[0], stop_t=w[1]))
         if e.active]
    assert len(E) == len(data.t) > 1000
    assert np.max(np.abs(np.array([e.t for e in E]) - data.t)) < 1e-9
    for i in range(2):
        xf, Pf = outs[i].x_filt, outs[i].P_filt
        assert np.max(np.abs(np.array([e.theta[i] for e in E]) - xf[:, 0])) < 1e-9
        assert np.max(np.abs(np.array([e.rate[i] for e in E]) - xf[:, 1])) < 1e-9
        P = np.array([e.P[i] for e in E])
        assert np.max(np.abs(P - np.column_stack([Pf[:, 0, 0], Pf[:, 0, 1], Pf[:, 1, 1]]))) < 1e-12
        nis = np.array([e.nis[i] for e in E])
        assert np.allclose(np.sqrt(nis), np.abs(outs[i].innovations), rtol=1e-9)

    E = replay(logs, LiveSwingEstimator(p))
    i0 = next(i for i, e in enumerate(E) if e.active)
    i1 = next((i for i in range(i0, len(E)) if not E[i].active), len(E))
    gated = E[i0:i1]  # from take-off (above L + 0.10 m) to landing (below L + 0.05 m)
    assert gated[-1].t - gated[0].t > 30.0
    t_on = gated[0].t
    data, outs = offline(logs, p, (t_on - 0.005, gated[-1].t + 0.005))
    assert len(gated) == len(data.t)
    assert np.max(np.abs(np.array([e.theta[0] for e in gated]) - outs[0].x_filt[:, 0])) < 1e-9


def test_live_tracking_of_the_hidden_swing_on_a_new_flight(flights, identified):
    """M4 accuracy: parameters identified on one flight, the live filter on the next flight
    (larger moves, 0.5 m diagonal in 1.2 s), against the simulation's hidden truth. Budget: the
    proposal's 3 deg RMS for the swing angle; about 95 % of the true angles inside +/-2 sigma;
    NIS consistent."""
    res, p, _ = identified
    assert p.length == pytest.approx(0.25, rel=0.10)
    rec = flights["track"]
    est = LiveSwingEstimator(p)
    df = estimates_frame(replay(rec.logs(), est))
    act = df[df.active & df.theta_x.notna()]
    act = act[act.index >= act.index[0] + 1.0]  # after the 1 s start-up (filter from one sample)
    assert act.index[-1] - act.index[0] > 40.0
    truth = rec.truth()
    peak = 0.0
    for ax in "xy":
        th = np.interp(act.index, truth.index, truth[f"theta_{ax}"])
        err = act[f"theta_{ax}"].to_numpy() - th
        rms = math.degrees(math.sqrt(np.mean(err**2)))
        inside = float(np.mean(np.abs(err) < 2 * act[f"sigma_{ax}"].to_numpy()))
        peak = max(peak, math.degrees(np.max(np.abs(th))))
        assert rms < 3.0, (ax, rms)
        assert 0.90 <= inside <= 0.995, (ax, inside)
    assert peak > 15.0  # the flight really swings
    nis = act[["nis_x", "nis_y"]].to_numpy()
    assert 0.8 < np.nanmean(nis) < 1.25
    flags = windows_consistent(NisMonitor(200, rho=p.innovation_lag1),
                               np.sqrt(np.nan_to_num(nis[: len(nis) // 200 * 200], nan=1.0)))
    assert flags.mean() >= 0.85


def test_live_filter_reproduces_the_offline_filter_with_dropped_packets(flights, identified):
    """Real links drop packets. With 2 % of each block's rows lost at random, the live filter
    (fed the surviving rows one at a time) still equals kalman_filter on the merged grid with its
    gaps, row for row: same grid rows completed without a block, same held inputs, same skipped
    updates."""
    _, p, win = identified
    logs = flights["ident"].logs()
    rng = np.random.default_rng(2026)
    lossy = {}
    for b, df in logs.items():
        keep = rng.random(len(df)) >= 0.02
        keep[0] = keep[-1] = True
        lossy[b] = df[keep].reset_index(drop=True)
    w = (win["mass"][0][0] + 0.0005, win["free_swing"][-1][1])
    data, outs = offline(lossy, p, w)
    gaps = {k: int(np.isnan(v).sum()) for k, v in
            (("y", data.y["x"]), ("tilt", data.tilt["x"]), ("vel", data.vel["x"]))}
    assert all(n >= 10 for n in gaps.values()), gaps  # every kind of gap occurs in the window
    est = LiveSwingEstimator(p, gate=False, start_t=w[0], stop_t=w[1])
    E = [e for e in replay(lossy, est) if e.active]
    assert len(E) == len(data.t)
    assert np.array_equal([e.t for e in E], data.t)
    for i in range(2):
        xf, Pf = outs[i].x_filt, outs[i].P_filt
        assert np.max(np.abs(np.array([e.theta[i] for e in E]) - xf[:, 0])) < 1e-9
        assert np.max(np.abs(np.array([e.rate[i] for e in E]) - xf[:, 1])) < 1e-9
        P = np.array([e.P[i] for e in E])
        assert np.max(np.abs(P - np.column_stack([Pf[:, 0, 0], Pf[:, 0, 1], Pf[:, 1, 1]]))) < 1e-12
        nis = np.array([np.nan if e.nis[i] is None else e.nis[i] for e in E])
        assert np.array_equal(np.isnan(nis), np.isnan(outs[i].innovations))  # same skipped updates
    assert sum(e.status == "coasting" for e in E) == int(np.isnan(
        np.array([e.nis[0] if e.nis[0] is not None else np.nan for e in E])).sum())
    assert est.aligner.late == 0 and sum(est.aligner.missing.values()) > 0
