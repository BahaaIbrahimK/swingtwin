"""SwingSim server (Step 5B): the command API contract, the telemetry schema, wall-clock pacing,
the static front-end, and a smoke test over a real WebSocket: arm -> take off -> go_to -> land,
with the session recorded in the twin's flight format."""

import asyncio
import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from websockets.sync.client import connect

from swingsim.server import STATIC, SwingSimServer
from swingsim.session import HISTORY_COLUMNS, SCHEMA, SPEEDS, CommandError, SimSession
from twin_core.firmware.supervisor import SupervisorState as SS
from twin_core.io_flight import load_flight
from twin_core.sensors.log_schema import BLOCKS, TIME_COL, raw_columns

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "cf21bl_swingtwin.yaml"


@pytest.fixture
def session(tmp_path):
    return SimSession(CONFIG, tmp_path / "flights")


# ---------------------------------------------------------------- command API (no thread)
def test_unknown_and_malformed_commands_are_refused(session):
    with pytest.raises(CommandError, match="unknown command"):
        session.handle({"cmd": "fly_to_the_moon"})
    with pytest.raises(CommandError, match="unknown command"):
        session.handle({"nocmd": 1})
    with pytest.raises(CommandError, match="must be a number"):
        session.handle({"cmd": "takeoff", "height": "high"})
    with pytest.raises(CommandError, match="outside"):
        session.handle({"cmd": "takeoff", "height": 9.0})
    with pytest.raises(CommandError, match="speed must be one of"):
        session.handle({"cmd": "set_speed", "speed": 3})
    with pytest.raises(CommandError, match="noise preset"):
        session.handle({"cmd": "set_noise", "preset": "loud"})


def test_firmware_rejections_reach_the_operator(session):
    sim = session.sim
    sim.run(0.2)
    with pytest.raises(CommandError, match="EBUSY"):
        session.handle({"cmd": "takeoff", "height": 1.0})  # not armed
    assert any("EBUSY" in n["text"] for n in session.notices)
    session.handle({"cmd": "arm"})
    sim.run(0.5)
    assert sim.supervisor_state == SS.READY_TO_FLY
    session.handle({"cmd": "emergency_stop"})
    sim.run(0.1)
    assert sim.phase() == "LOCKED"
    with pytest.raises(CommandError, match="arming refused"):
        session.handle({"cmd": "arm"})  # locked: a reboot (reset) is needed
    session.handle({"cmd": "reset"})
    sim.run(0.2)
    session.handle({"cmd": "arm"})  # accepted again after the reboot


def test_go_to_is_kept_inside_the_flight_volume(session):
    with pytest.raises(CommandError, match="outside the flight volume"):
        session.handle({"cmd": "go_to", "x": 3.0, "y": 0.0, "z": 1.0})
    with pytest.raises(CommandError, match="outside the flight volume"):
        session.handle({"cmd": "go_to", "x": 0.0, "y": 0.0, "z": 0.0})


def test_payload_only_on_the_ground_disarmed(session):
    sim = session.sim
    sim.run(0.2)
    r = session.handle({"cmd": "set_payload", "mass_g": 20, "length_m": 0.4})
    assert r["payload"]["mass"] == pytest.approx(0.020) and sim.config.payload.cable_length == 0.4
    session.handle({"cmd": "set_payload", "none": True})
    assert sim.config.payload is None
    session.handle({"cmd": "set_payload", "mass_g": 12, "length_m": 0.25})
    session.handle({"cmd": "arm"})
    sim.run(0.5)
    with pytest.raises(CommandError, match="only on the ground, disarmed"):
        session.handle({"cmd": "set_payload", "none": True})


def test_telemetry_schema_and_json(session):
    sim = session.sim
    sim.run(0.2)  # the supervisor needs two 25 Hz updates after boot before it accepts arming
    session.telemetry()  # drain the boot rows
    session.handle({"cmd": "arm"})
    sim.run(1.0)
    msg = json.loads(json.dumps(session.telemetry()))  # strictly JSON-serialisable
    assert msg["type"] == "telemetry" and msg["schema"] == SCHEMA
    for key in ("t", "tick", "sim", "phase", "supervisor", "planner", "state", "estimate",
                "setpoint", "motors", "battery", "contact", "swing", "logs", "log_rows",
                "recording", "notices"):
        assert key in msg, key
    assert msg["phase"] == "ARMED" and msg["supervisor"]["armed"]
    assert len(msg["state"]["pos"]) == 3 and len(msg["state"]["quat"]) == 4
    assert all(1000 <= r <= 3500 for r in msg["motors"]["rpm"])  # idle, armed
    assert msg["swing"]["present"] and not msg["swing"]["taut"] and msg["swing"]["bead_on_floor"]
    assert msg["swing"]["theta_deg"] == [None, None]  # no swing angle for a bead on the floor
    # raw log fields use the firmware names; log_rows hold every 100 Hz row since last message
    for b, vars_ in BLOCKS.items():
        assert list(msg["logs"][b]) == ["t_cf_ms"] + [v.name for v in vars_]
        rows = msg["log_rows"][b]
        assert len(rows) == 100 and all(len(r) == len(raw_columns(b)) for r in rows)
        assert np.all(np.diff([r[0] for r in rows]) == 10)
    assert session.telemetry()["log_rows"]["imu"] == []  # drained
    h = session.hello()
    assert h["history"]["columns"] == HISTORY_COLUMNS and len(h["history"]["rows"]) == 30  # 1.2 s


def test_default_landing_is_slow_enough_not_to_drop_the_drone(session):
    """Firmware: the motors go to idle when the land plan ends, wherever the drone is. With the
    bead the PID lags the plan, so a fast landing drops the drone (a 2.5 s landing from 1 m
    leaves it ~9 cm up, enough to trip the tumble detector on impact). The GCS default of
    4 s per metre keeps the drop at ~1 cm and the drone lands and disarms normally."""
    sim = session.sim
    sim.run(0.3)
    session.handle({"cmd": "arm"})
    sim.run(0.6)
    session.handle({"cmd": "takeoff", "height": 1.0, "duration": 2.5})
    sim.run(12.0)
    session.handle({"cmd": "land"})
    drop, phases = None, set()
    for _ in range(1100):
        sim.step(10)
        phases.add(sim.phase())
        if drop is None and sim.phase() == "MOTORS IDLE":
            drop = sim.x[2] - 0.025
    assert drop is not None and drop < 0.02
    assert "CRASHED" not in phases and sim.phase() == "DISARMED"


def test_reset_reboots_on_the_floor(session):
    sim = session.sim
    sim.run(0.2)
    session.handle({"cmd": "arm"})
    sim.run(0.5)
    session.handle({"cmd": "takeoff", "height": 0.5, "duration": 1.5})
    sim.run(2.0)
    session.handle({"cmd": "reset"})
    assert sim.tick == 0 and sim.phase() == "DISARMED" and sim.x[2] < 0.03
    assert len(session.history.rows) == 0
    assert sim.listeners.count(session.tap) == 1  # no duplicate log tap after a reboot


# ---------------------------------------------------------------- pacing (runner thread)
@pytest.mark.parametrize("speed", [1.0, 2.0])
def test_runner_paces_simulated_time_to_the_wall_clock(session, speed):
    assert speed in SPEEDS
    session.speed = speed
    session.start()
    try:
        time.sleep(0.3)
        t0, w0 = session.sim.t, time.perf_counter()
        time.sleep(1.5)
        ratio = (session.sim.t - t0) / (time.perf_counter() - w0)
    finally:
        session.stop()
    assert ratio == pytest.approx(speed, rel=0.05)
    assert not session.lagging


# ---------------------------------------------------------------- server: static files + WebSocket
@pytest.fixture
def server(tmp_path):
    sess = SimSession(CONFIG, tmp_path / "flights", speed=4.0)
    srv = SwingSimServer(sess, "127.0.0.1", 0)
    loop = asyncio.new_event_loop()
    ready = asyncio.Event()
    task = {}

    def run():
        asyncio.set_event_loop(loop)
        task["t"] = loop.create_task(srv.run(ready))
        try:
            loop.run_until_complete(task["t"])
        except asyncio.CancelledError:
            pass

    th = threading.Thread(target=run, daemon=True)
    th.start()
    t_end = time.time() + 10
    while not ready.is_set() and time.time() < t_end:
        time.sleep(0.02)
    assert ready.is_set(), "server did not start"
    yield srv
    loop.call_soon_threadsafe(task["t"].cancel)
    th.join(timeout=5)


def http_get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers["Content-Type"], r.read()


def test_static_front_end_is_served_offline(server):
    base = f"http://127.0.0.1:{server.port}"
    status, ctype, body = http_get(base + "/")
    assert status == 200 and ctype.startswith("text/html")
    html = body.decode()
    assert '"three": "./vendor/three/three.module.min.js"' in html and "js/app.mjs" in html
    assert "cdn" not in html.lower() and "googleapis" not in html  # nothing from the internet
    for path in ("/js/app.mjs", "/js/scene.mjs", "/js/charts.mjs",
                 "/vendor/three/three.module.min.js",
                 "/vendor/three/addons/controls/OrbitControls.js"):
        status, ctype, _ = http_get(base + path)
        assert status == 200 and ctype.startswith("text/javascript"), path
    for bad in ("/../configs/cf21bl_swingtwin.yaml", "/nope.html", "/%2e%2e/README.md"):
        with pytest.raises(urllib.error.HTTPError) as e:
            http_get(base + bad)
        assert e.value.code == 404


def test_websocket_flight_arm_takeoff_goto_land_with_recording(server):
    """The operator's path through the GCS, over a real WebSocket at 4x speed."""
    url = f"ws://127.0.0.1:{server.port}/ws"
    seen = []
    with connect(url) as ws:
        hello = json.loads(ws.recv())
        assert hello["type"] == "hello" and hello["schema"] == SCHEMA

        def call(cmd, **args):
            ws.send(json.dumps({"cmd": cmd, "id": len(seen), **args}))
            while True:
                m = json.loads(ws.recv())
                if m["type"] == "telemetry":
                    seen.append(m)
                elif m["type"] == "reply":
                    return m

        def wait_until(pred, timeout):
            t_end = time.time() + timeout
            while time.time() < t_end:
                m = json.loads(ws.recv())
                if m["type"] == "telemetry":
                    seen.append(m)
                    if pred(m):
                        return m
            raise AssertionError(f"timeout; last phase {seen[-1]['phase']}")

        bad = call("go_to", x=0.0, y=0.0, z=1.0)
        assert not bad["ok"] and "EBUSY" in bad["error"]
        assert call("record_start")["ok"]
        assert call("arm")["ok"]
        wait_until(lambda m: m["phase"] == "ARMED", 5)
        assert call("takeoff", height=1.0, duration=2.5)["ok"]
        t_to = seen[-1]["t"]
        m = wait_until(lambda m: m["t"] > t_to + 8.0 and m["phase"] == "FLYING", 10)
        assert m["state"]["pos"][2] == pytest.approx(1.0, abs=0.1)
        assert m["swing"]["taut"] and not m["swing"]["bead_on_floor"]
        assert call("go_to", x=0.5, y=0.0, z=1.0, duration=2.0)["ok"]
        t_go = seen[-1]["t"]
        m = wait_until(lambda m: m["t"] > t_go + 6.0, 10)
        assert m["state"]["pos"][0] == pytest.approx(0.5, abs=0.03)
        assert call("land")["ok"]
        wait_until(lambda m: m["phase"] == "LANDING", 5)
        m = wait_until(lambda m: m["phase"] == "LANDED", 15)
        assert m["contact"]["on_ground"] and m["state"]["pos"][2] < 0.03
        rec = call("record_stop")
        assert rec["ok"]
    # asked for 4x to keep the test short; with this client parsing 50 msg/s in the same Python
    # process the CPU reaches ~2.7x. At least the highest GCS speed (2x) must be sustained, and
    # a shortfall must be reported to the operator (the 'lagging' flag)
    rates = [m["sim"]["realtime_factor"] for m in seen[-20:]]
    assert np.median(rates) > 2.0
    assert all(m["sim"]["lagging"] for m in seen[-5:]) == (np.median(rates) < 0.95 * 4.0)
    # telemetry carried every log row without gaps
    imu_ticks = [r[0] for m in seen for r in m["log_rows"]["imu"]]
    assert np.all(np.diff(imu_ticks) == 10)
    # the recorded flight loads in the twin's format
    logs, meta, truth = load_flight(rec["result"]["path"], with_truth=True)
    for b in BLOCKS:
        assert list(logs[b].columns) == raw_columns(b) and np.all(np.diff(logs[b][TIME_COL]) == 10)
    types = [c["type"] for c in meta["commands"]]
    assert types[:3] == ["arm", "takeoff", "go_to"] and "land" in types
    assert truth.z.max() == pytest.approx(1.0, abs=0.12) and truth.cable_taut.any()


def test_front_end_javascript_parses():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    for f in sorted((STATIC / "js").glob("*.mjs")):
        r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{f.name}: {r.stderr}"
