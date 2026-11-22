"""M4 in SwingSim: the live twin fed by the session's 100 Hz log rows, its telemetry block
(``twin_live``), the swing guard (the twin acting on the drone in flight), the source tags on
commands, the recording of the live estimates, and the real-time path over a real WebSocket at
1x speed (twin_live sane, the guard's hold, pacing kept with the estimator on)."""

import asyncio
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from websockets.sync.client import connect

from swingsim.live import PARAMS_FILE, SwingGuard
from swingsim.server import SwingSimServer
from swingsim.session import CommandError, SimSession
from swingsim.twin import attach
from twin_core.estimation import LiveParams

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"
# Stand-in for "the last identification": the parameters identify_flight found on a simulated
# noisy flight (calibration seed 101, flight seed 102 of tests/test_live_estimator.py; the truth
# is 12 g on 0.25 m). Accuracy against identification is tested there; here the plumbing.
PARAMS = LiveParams(length=0.2505, damping=0.388, mass_ratio=0.260, biases=(0.0086, 0.0122),
                    process_noise=0.0454, measurement_noise_std=0.2947,
                    drag_over_mass=(0.4605, 0.4605), variance_inflation=1.87,
                    innovation_lag1=0.30, length_std=0.0085, payload_mass_g=12.22,
                    flight="identified_seed102")


@pytest.fixture
def session(tmp_path):
    s = SimSession(CONFIG, tmp_path / "flights", noise="assumed_inflight")
    attach(s)  # part C hookup + the live twin
    return s


def run(session, seconds, every=0.02):
    """Step the simulator and build telemetry at 50 Hz as the runner does (which also lets the
    live twin process its rows when no worker thread runs)."""
    msgs = []
    for _ in range(int(round(seconds / every))):
        session.sim.run(every)
        msgs.append(json.loads(json.dumps(session.telemetry())))
    return msgs


def fly_up(session, settle_s=4.0):
    session.sim.run(0.3)
    session.handle({"cmd": "arm"})
    session.sim.run(0.6)
    session.handle({"cmd": "takeoff", "height": 1.0, "duration": 2.5})
    return run(session, 2.5 + settle_s)


# ---------------------------------------------------------------- stepped session (no threads)
def test_commands_carry_their_source(session):
    log = session.sim.command_log
    session.sim.run(0.2)
    with pytest.raises(CommandError, match="EBUSY"):
        session.handle({"cmd": "takeoff"})  # refused by the firmware: still logged and tagged
    assert log[-1]["type"] == "takeoff" and log[-1]["result"] != 0 and log[-1]["source"] == "user"
    session.handle({"cmd": "arm"})
    assert log[-1]["type"] == "arm" and log[-1]["source"] == "user"
    session.handle({"cmd": "disarm"}, source="autopilot")
    assert log[-1]["source"] == "autopilot"
    with pytest.raises(CommandError, match="source"):
        session.handle({"cmd": "arm"}, source="someone")
    with pytest.raises(CommandError, match="limit_deg"):
        session.handle({"cmd": "set_guard", "limit_deg": 0.5})


def test_live_twin_without_identification_gives_no_angle(session):
    tl = session.telemetry()["twin_live"]
    assert tl["status"] == "no_identification" and tl["params"] is None
    assert tl["theta_deg"] is None and not tl["guard"]["armed"]
    msgs = fly_up(session, 2.0)
    tl = msgs[-1]["twin_live"]
    assert tl["status"] == "no_identification" and tl["theta_deg"] is None
    assert tl["counts"]["rows"] > 400 and tl["guard"]["why"] == "needs an identified payload"
    assert tl["guard"]["holds"] == 0


def test_live_twin_tracks_and_its_estimates_are_recorded(session, tmp_path):
    session.live.set_params(PARAMS)
    assert (tmp_path / "flights" / PARAMS_FILE).exists()  # survives a restart:
    restarted = SimSession(CONFIG, tmp_path / "flights")
    attach(restarted)
    assert restarted.live.est.params == PARAMS
    tl = session.telemetry()["twin_live"]
    assert tl["status"] == "inactive" and tl["params"]["length_m"] == pytest.approx(0.2505)
    session.handle({"cmd": "record_start"})
    msgs = fly_up(session, 4.0)
    tl = msgs[-1]["twin_live"]
    assert tl["status"] == "tracking" and tl["active"] and tl["tracking_s"] > 3.0
    err = [abs(m["twin_live"]["theta_deg"][i] - m["swing"]["theta_deg"][i])
           for m in msgs[-100:] for i in range(2)]
    assert np.median(err) < 2.0 and max(err) < 6.0
    assert all(0.2 < s < 3.0 for m in msgs[-100:] for s in m["twin_live"]["sigma_deg"])
    assert tl["nis"]["n"] == 400 and tl["nis"]["lo"] < 1.0 < tl["nis"]["hi"]
    assert tl["counts"]["late"] == 0 and tl["counts"]["missing"] == {"imu": 0, "att": 0, "kin": 0}
    session.handle({"cmd": "land"})
    run(session, 6.0)
    path = Path(session.handle({"cmd": "record_stop"})["path"])
    df = pd.read_parquet(path / "live_twin.parquet")
    info = json.loads((path / "live_twin.json").read_text(encoding="utf-8"))
    assert (df.status == "tracking").sum() > 500 and df.t.is_monotonic_increasing
    assert np.all(np.diff(df.t) == pytest.approx(0.01))  # every grid row, no gap
    assert info["params"]["length"] == pytest.approx(0.2505) and info["guard_actions"] == []
    assert 0.5 < info["flight"]["nis_mean"] < 2.0


def twin_commands(session):
    return [c for c in session.sim.command_log if c.get("source") == "twin"]


def test_swing_guard_acts_only_during_a_move_and_never_below_the_ambient_swing(session):
    """The guard never acts on the ground, during take-off or in hover (a hold cannot reduce a
    hover swing; repeated holds made the drone freeze and wander). It measures the ambient swing in
    steady hover (not in the residual swing after a move) and refuses or disables a limit below
    it. During a move that swings the bead past the
    limit it slows the move down (same target, longer duration): the drone still arrives. At most
    one action per cooldown and ``max_per_move`` per move; never during landing."""
    session.live.set_params(PARAMS)
    session.handle({"cmd": "set_guard", "enabled": True, "limit_deg": 1.0})  # ambient unknown yet
    session.sim.run(0.3)
    session.handle({"cmd": "arm"})
    msgs = run(session, 1.0)
    assert msgs[-1]["phase"] == "ARMED" and msgs[-1]["twin_live"]["guard"]["actions"] == 0
    session.handle({"cmd": "takeoff", "height": 1.0, "duration": 2.5})
    msgs = run(session, 6.0)  # inside the take-off window (plan 2.5 s + 5 s settle)
    assert any(m["twin_live"]["guard"]["why"] == "waits for the take-off to settle" for m in msgs)
    msgs = run(session, 8.0)  # then steady hover: the ambient swing is measured
    g = msgs[-1]["twin_live"]["guard"]
    assert twin_commands(session) == []  # neither during take-off nor in hover, despite 1 deg
    assert g["ambient_deg"] is not None and g["ambient_deg"] > 1.0
    assert g["why"].startswith("inactive: limit 1° is not above the ambient swing")
    with pytest.raises(CommandError, match="refused"):
        session.handle({"cmd": "set_guard", "limit_deg": 1.0})
    limit = math.ceil(g["ambient_deg"]) + 2.0
    session.handle({"cmd": "set_guard", "limit_deg": limit})
    msgs = run(session, 0.1)  # re-evaluated at the next estimate
    assert msgs[-1]["twin_live"]["guard"]["why"] == "armed; acts only during a move"

    # an aggressive move swings the bead past the limit: the guard slows it, the drone arrives
    session.handle({"cmd": "go_to", "x": 0.8, "y": 0.0, "z": 1.0, "duration": 1.0})
    msgs = run(session, 7.0)
    acts = twin_commands(session)
    assert 1 <= len(acts) <= 2 and all(c["type"] == "go_to" for c in acts)
    assert all([c[k] for k in "xyz"] == pytest.approx([0.8, 0.0, 1.0]) for c in acts)
    assert all(c["duration_s"] >= 1.5 and c["twin"]["reason"] == "swing_guard" for c in acts)
    assert all(c["twin"]["action"] == "slow" and c["twin"]["metric_deg"] > limit for c in acts)
    assert np.all(np.diff([c["t_cf_ms"] for c in acts]) >= 3000)  # cooldown
    g = msgs[-1]["twin_live"]["guard"]
    assert g["actions"] == len(acts) and g["holds"] == 0 and g["last"]["action"] == "slow"
    assert any("Swing guard" in n["text"] and "slow down" in n["text"]
               for m in msgs for n in m["notices"])
    m = msgs[-1]
    assert m["phase"] == "FLYING" and abs(m["state"]["pos"][0] - 0.8) < 0.1  # arrived
    # the move's residual swing is not ambient: the guard stays active for the next move
    assert any(m["twin_live"]["guard"]["why"] == "waits for the move's swing to settle"
               for m in msgs)
    msgs = run(session, 6.0)
    g = msgs[-1]["twin_live"]["guard"]
    assert g["ambient_deg"] < limit and g["why"] == "armed; acts only during a move"

    # the first design (hold) is still available as an option
    session.handle({"cmd": "set_guard", "action": "hold"})
    session.handle({"cmd": "go_to", "x": 0.0, "y": 0.0, "z": 1.0, "duration": 1.0})
    run(session, 4.0)
    holds = [c for c in twin_commands(session) if c["type"] == "hold"]
    assert holds and holds[0]["twin"]["action"] == "hold"
    with pytest.raises(CommandError, match="action"):
        session.handle({"cmd": "set_guard", "action": "brake"})

    # landing: no action, the guard waits for FLYING
    n_before = len(twin_commands(session))
    session.handle({"cmd": "land"})
    msgs = run(session, 7.0)
    assert msgs[-1]["phase"] not in ("FLYING", "LANDING")
    assert msgs[-1]["twin_live"]["guard"]["why"].startswith("waits for FLYING")
    assert len(twin_commands(session)) == n_before


def test_live_twin_compute_cost_is_small_against_real_time(session):
    """The live twin's own overhead, measured on its own (single thread, no pacing): the rows
    of 10 s of flight (3000 log rows, 1000 grid rows, guard checks, telemetry views) must take
    well under 10 s. Measured ~0.1 s (1 % of a core); bound 0.5 s (5 %) for a busy machine."""
    session.live.set_params(PARAMS)
    fly_up(session, 1.5)
    session.sim.run(10.0)  # rows queued, not yet processed
    session.live._flush()
    items = session.live._drain()
    n = sum(len(it[1]) for it in items if len(it) == 2)
    assert n == 3000
    t0 = time.perf_counter()
    session.live._handle(items)
    cost = time.perf_counter() - t0
    assert session.live.est.last.status == "tracking"
    assert cost < 0.5, cost


def test_ambient_swing_bookkeeping_is_cheap_and_follows_the_hover():
    """In steady hover every row feeds the ambient window (10 s, 1000 rows). Recomputing its 95th
    percentile on every row cost ~130 us, more than the whole filter (~20 us); it is recomputed at
    most every 0.5 s (~4 us per row). The level still follows a change of the hover swing."""
    g = SwingGuard()
    t = 0.0
    for _ in range(1000):  # a full window at 5 deg
        t += 0.01
        g.note_hover(t, 5.0)
    assert g.ambient_deg == pytest.approx(5.0)
    updates, last, n = 0, g.ambient_t, 3000
    t0 = time.perf_counter()
    for _ in range(n):  # the swing rises to 9 deg
        t += 0.01
        g.note_hover(t, 9.0)
        if g.ambient_t != last:
            updates, last = updates + 1, g.ambient_t
    per_row_us = 1e6 * (time.perf_counter() - t0) / n
    assert per_row_us < 30.0, per_row_us
    assert updates == pytest.approx(30 / 0.5, abs=1)  # every 0.5 s of drone time
    assert g.ambient_deg == pytest.approx(9.0)  # the window now holds only the new level


def test_reboot_restarts_the_live_stream(session):
    session.live.set_params(PARAMS)
    msgs = fly_up(session, 2.0)
    assert msgs[-1]["twin_live"]["status"] == "tracking"
    session.handle({"cmd": "reset"})
    msgs = run(session, 1.0)
    tl = msgs[-1]["twin_live"]
    assert tl["status"] == "inactive" and tl["t"] < 1.0 and tl["counts"]["out_of_order"] == 0


# ---------------------------------------------------------------- real time, real WebSocket
@pytest.fixture
def live_server(tmp_path):
    sess = SimSession(CONFIG, tmp_path / "flights", speed=1.0, noise="assumed_inflight")
    attach(sess)
    sess.live.set_params(PARAMS)
    sess.live.guard.enabled = False
    srv = SwingSimServer(sess, "127.0.0.1", 0)
    loop = asyncio.new_event_loop()
    ready = asyncio.Event()
    task = {}

    def run_loop():
        asyncio.set_event_loop(loop)
        task["t"] = loop.create_task(srv.run(ready))
        try:
            loop.run_until_complete(task["t"])
        except asyncio.CancelledError:
            pass

    th = threading.Thread(target=run_loop, daemon=True)
    th.start()
    t_end = time.time() + 10
    while not ready.is_set() and time.time() < t_end:
        time.sleep(0.02)
    assert ready.is_set(), "server did not start"
    yield srv
    loop.call_soon_threadsafe(task["t"].cancel)
    th.join(timeout=5)


def test_websocket_live_twin_guard_and_pacing_at_1x(live_server):
    """Over a real WebSocket at 1x: twin_live is present and sane while flying, the live twin's
    own load is small, simulated time keeps pace with the wall clock (>= 0.98x) with the estimator
    on, and with a low limit the swing guard interrupts a go_to with a hold: the setpoint moves to
    the current position, the phase stays FLYING, the hold is in the recorded flight as the
    twin's."""
    sess = live_server.session
    assert sess.live.running  # the worker thread started with the session
    seen = []
    with connect(f"ws://127.0.0.1:{live_server.port}/ws") as ws:
        json.loads(ws.recv())  # hello

        def recv():
            m = json.loads(ws.recv())
            if m["type"] == "telemetry":
                seen.append((time.perf_counter(), m))
            return m

        def call(cmd, **args):
            ws.send(json.dumps({"cmd": cmd, "id": len(seen), **args}))
            while True:
                m = recv()
                if m["type"] == "reply":
                    return m

        def wait_until(pred, timeout):
            t_end = time.time() + timeout
            while time.time() < t_end:
                m = recv()
                if m["type"] == "telemetry" and pred(m):
                    return m
            raise AssertionError(f"timeout; last {seen[-1][1]['phase']} "
                                 f"{seen[-1][1]['twin_live']['status']}")

        assert call("record_start")["ok"]
        wait_until(lambda m: m["t"] > 0.3, 3)
        assert call("arm")["ok"]
        wait_until(lambda m: m["phase"] == "ARMED", 3)
        assert call("takeoff", height=1.0, duration=2.5)["ok"]
        wait_until(lambda m: m["twin_live"]["status"] == "tracking"
                   and m["twin_live"]["tracking_s"] > 2.0, 10)

        # pacing with the estimator on (one re-measurement allowed: the CPU is shared)
        for attempt in range(2):
            n0 = len(seen)
            wait_until(lambda m: time.perf_counter() >= seen[n0 - 1][0] + 3.0, 5)
            (w0, m0), (w1, m1) = seen[n0 - 1], seen[-1]
            ratio = (m1["t"] - m0["t"]) / (w1 - w0)
            if ratio >= 0.98:
                break
        assert ratio >= 0.98, ratio
        tl = seen[-1][1]["twin_live"]
        # the worker's CPU share in situ (Windows charges thread time in 15.6 ms ticks and the
        # CPU is shared, so only a sanity bound here; the compute cost is tested on its own)
        assert tl["load"] is not None and tl["load"] < 0.10

        # twin_live sane over the last ~3 s
        window = [m for _, m in seen[n0:]]
        assert all(m["twin_live"]["status"] == "tracking" for m in window)
        err = [abs(m["twin_live"]["theta_deg"][i] - m["swing"]["theta_deg"][i])
               for m in window for i in range(2)]
        assert np.median(err) < 2.0 and max(err) < 6.0
        assert all(0.2 < s < 3.0 for m in window for s in m["twin_live"]["sigma_deg"])
        assert tl["latency_ms"]["mean_ms"] < 25.0 and tl["latency_ms"]["p95_ms"] < 50.0
        assert tl["params"]["length_m"] == pytest.approx(0.2505) and not tl["guard"]["enabled"]
        assert all(0.0 <= m["twin_live"]["age_s"] < 0.1 for m in window)

        # the swing guard slows down a move that swings the bead past its limit
        t_takeoff = next(c["t_cf_ms"] for c in sess.sim.command_log if c["type"] == "takeoff"
                         and c["result"] == 0) / 1000.0
        wait_until(lambda m: m["t"] > t_takeoff + 8.0, 10)  # past the take-off window (2.5 + 5 s)
        r = call("set_guard", enabled=True, limit_deg=12.0)
        assert r["ok"] and r["result"]["guard"]["limit_deg"] == 12.0
        assert call("go_to", x=0.8, y=0.0, z=1.0, duration=1.0)["ok"]
        m = wait_until(lambda m: m["twin_live"]["guard"]["actions"] >= 1, 3)
        last = m["twin_live"]["guard"]["last"]
        assert last["ok"] and last["metric_deg"] > 12.0 and last["action"] == "slow"
        assert last["e2e_ms"] < 100.0  # proposal budget: log sample -> twin command <= 100 ms
        assert call("set_guard", enabled=False)["ok"]
        t_act = m["t"]
        m = wait_until(lambda m: m["t"] > t_act + 3.0, 5)
        assert m["phase"] == "FLYING"
        assert abs(m["state"]["pos"][0] - 0.8) < 0.15  # the move went on to its target
        assert any("Swing guard" in n["text"] for _, mm in seen for n in mm["notices"])

        assert call("land")["ok"]
        wait_until(lambda m: m["phase"] == "LANDED", 15)
        rec = call("record_stop")
        assert rec["ok"]
    path = Path(rec["result"]["path"])
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    by_source = {}
    for c in meta["commands"]:
        by_source.setdefault(c.get("source"), []).append(c["type"])
    assert by_source["twin"][:1] == ["go_to"] and set(by_source["twin"]) == {"go_to"}
    assert {"arm", "takeoff", "go_to", "land"} <= set(by_source["user"])
    df = pd.read_parquet(path / "live_twin.parquet")
    assert (df.status == "tracking").sum() > 500
    assert df.latency_s.dropna().median() < 0.02
    assert math.isfinite(df.guard_metric_deg.dropna().max())
