"""Record a demo of the SwingSim ground station (GIF + MP4) for the README.

Starts its own ground-station server on a free port with a fresh data folder, opens the page in a
headless Microsoft Edge (Chrome DevTools Protocol), flies a scenario through the ground station's
WebSocket command channel and films the page while it flies. The frames are encoded with ffmpeg.

Scenarios:
  twin  (SwingTwin) calibration hover, a recorded identification flight and "identify last flight"
        are run first at high speed (not filmed); then a flight at real time is filmed: take-off, a
        1 m move, the swing tracked live by the twin (estimate +-2 sigma against the hidden truth),
        a move back and the landing.
  sim   (SwingSim) a flight at real time: arm, take-off, three moves that make the bead swing, landing.

Run from the repository root:
    .venv/Scripts/python experiments/record_demo.py --scenario twin --module swingsim --out docs/media
    .venv/Scripts/python tools/record_demo.py --scenario sim --module swingsim.groundstation --out docs/media
Needs Microsoft Edge (or Chrome: --browser) and ffmpeg on PATH. Never uses port 8765.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

REPO = Path(__file__).resolve().parents[1]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
VIEWPORT = (1440, 900)
BEAD_G, STRING_M = 6.5, 0.30
NOISE = "assumed_inflight"


def say(text: str) -> None:
    print(f"[demo] {text}", flush=True)


def free_port() -> int:
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
        if p != 8765:
            return p


def http_json(url: str):
    with urllib.request.urlopen(url, timeout=2) as r:
        return json.loads(r.read())


def wait_for(fn, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while True:
        try:
            v = fn()
            if v:
                return v
        except Exception:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.2)


def kill(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


# ---------------------------------------------------------------------------- ground-station link
class Link:
    """A WebSocket client of the ground station: sends commands, keeps the latest telemetry."""

    def __init__(self, url: str):
        self.ws = connect(url, max_size=None, open_timeout=10, ping_interval=None)
        self.cv = threading.Condition()
        self.last: dict | None = None
        self.replies: dict = {}
        self.closed = False
        self.n = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            for raw in self.ws:
                m = json.loads(raw)
                with self.cv:
                    if m.get("type") == "telemetry":
                        m.pop("log_rows", None)
                        self.last = m
                    elif m.get("type") == "reply":
                        self.replies[m.get("id")] = m
                    self.cv.notify_all()
        except (ConnectionClosed, OSError):
            pass
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify_all()

    def wait(self, pred, timeout: float, what: str) -> dict:
        deadline = time.monotonic() + timeout
        with self.cv:
            while True:
                if self.last is not None and pred(self.last):
                    return self.last
                if self.closed:
                    raise RuntimeError(f"link closed while waiting for {what}")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"timed out waiting for {what}")
                self.cv.wait(min(left, 0.5))

    def cmd(self, name: str, check: bool = True, timeout: float = 45.0, **args) -> dict:
        self.n += 1
        mid = f"demo-{self.n}"
        self.ws.send(json.dumps({"cmd": name, "id": mid, **args}))
        deadline = time.monotonic() + timeout
        with self.cv:
            while mid not in self.replies:
                left = deadline - time.monotonic()
                if left <= 0:
                    m = self.last or {}
                    raise TimeoutError(f"no reply to {name} (t {m.get('t')}, phase {m.get('phase')}, "
                                       f"rate {m.get('sim', {}).get('realtime_factor')})")
                self.cv.wait(min(left, 0.5))
            r = self.replies.pop(mid)
        if check and not r.get("ok"):
            raise RuntimeError(f"{name} refused: {r.get('error')}")
        return r

    @property
    def t(self) -> float:
        return self.wait(lambda m: True, 10, "telemetry")["t"]

    def sim_wait(self, seconds: float) -> dict:
        t_end = self.t + seconds
        m = self.last
        speed = m["sim"]["speed"]
        what = (f"sim t {t_end:.1f} (now t {m['t']:.2f}, phase {m['phase']}, paused {m['sim']['paused']}, "
                f"speed {speed}, supervisor {m['supervisor']['name']})")
        return self.wait(lambda m: m["t"] >= t_end, seconds / speed * 2 + 15, what)

    def arm(self) -> None:
        for _ in range(20):
            self.wait(lambda m: m["supervisor"]["state"] == 2, 30, "pre-flight checks passed")
            if self.cmd("arm", check=False).get("ok"):
                self.wait(lambda m: m["supervisor"]["armed"], 5, "armed")
                return
            time.sleep(0.25)
        raise RuntimeError("arming refused repeatedly")

    def landed(self, timeout: float = 90) -> dict:
        return self.wait(lambda m: m["phase"] == "DISARMED", timeout, "landed and disarmed")


# ---------------------------------------------------------------------------- browser
class Cdp:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=None, open_timeout=10)
        self.n = 0

    def call(self, method: str, timeout: float = 30.0, **params) -> dict:
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        deadline = time.monotonic() + timeout
        while True:
            m = json.loads(self.ws.recv(timeout=max(0.01, deadline - time.monotonic())))
            if m.get("id") == mid:
                if "error" in m:
                    raise RuntimeError(f"CDP {method}: {m['error']}")
                return m.get("result", {})

    def js(self, expr: str):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r["result"].get("value")


class Camera(threading.Thread):
    """Films the page through its own DevTools connection while ``rolling`` is set."""

    def __init__(self, ws_url: str, fps: float):
        super().__init__(daemon=True)
        self.cdp = Cdp(ws_url)
        self.period = 1.0 / fps
        self.frames: list[tuple[float, bytes]] = []
        self.rolling = threading.Event()
        self.stop_flag = threading.Event()

    def run(self) -> None:
        while not self.stop_flag.is_set():
            if not self.rolling.is_set():
                time.sleep(0.02)
                continue
            t0 = time.monotonic()
            r = self.cdp.call("Page.captureScreenshot", format="jpeg", quality=82)
            self.frames.append((t0, base64.b64decode(r["data"])))
            time.sleep(max(0.0, self.period - (time.monotonic() - t0)))


def frame_view(cdp: Cdp, zoom_steps: int = 7, tilt_px: float = 30) -> None:
    """Zoom the 3-D view in and tilt it a little, as a user would with the mouse."""
    x, y, w, h = cdp.js("(() => { const r = document.querySelector('.view').getBoundingClientRect();"
                        " return [r.x, r.y, r.width, r.height]; })()")
    cx, cy = x + w / 2, y + h / 2
    for _ in range(abs(zoom_steps)):  # negative steps zoom out
        cdp.call("Input.dispatchMouseEvent", type="mouseWheel", x=cx, y=cy, deltaX=0,
                 deltaY=-100 if zoom_steps > 0 else 100)
        time.sleep(0.05)
    mouse = lambda kind, yy, **kw: cdp.call("Input.dispatchMouseEvent", type=kind, x=cx, y=yy,
                                              button="left", **kw)
    mouse("mousePressed", cy, buttons=1, clickCount=1)
    for i in range(1, 11):
        mouse("mouseMoved", cy + tilt_px * i / 10, buttons=1)
        time.sleep(0.03)
    mouse("mouseReleased", cy + tilt_px, buttons=0, clickCount=1)


# ---------------------------------------------------------------------------- scenarios
def prepare_twin(link: Link) -> None:
    """Calibration hover, recorded identification flight and identification (not filmed)."""
    link.cmd("set_speed", speed=4.0)
    link.cmd("calibration_hover")
    link.wait(lambda m: m["twin"]["busy"], 10, "calibration start")
    m = link.wait(lambda m: not m["twin"]["busy"], 300, "calibration hover")
    say(f"twin: {m['twin']['status']}")
    link.wait(lambda m: m["swing"]["present"], 10, "bead back on")
    say("identification flight"); link.cmd("record_start")
    link.sim_wait(0.3)
    link.arm()
    link.sim_wait(0.6)
    link.cmd("takeoff", height=1.0, duration=2.5)
    link.sim_wait(2.5 + 16.0)
    for x in (0.25, 0.0):  # the identification nudge: 0.25 m in 1.2 s, 6 s free swing, back
        link.cmd("go_to", x=x, y=0.0, z=1.0, duration=1.2)
        link.sim_wait(1.2 + 6.0)
    link.cmd("land")
    link.landed()
    link.cmd("record_stop")
    say("identify"); link.cmd("identify")
    link.wait(lambda m: m["twin"]["busy"], 10, "identification start")
    m = link.wait(lambda m: not m["twin"]["busy"], 600, "identification")
    say(f"twin: {m['twin']['status']}")
    link.wait(lambda m: m["twin_live"]["params"] is not None, 10, "live-twin parameters")


def fly_demo(link: Link, cam: Camera, cdp: Cdp, moves, speed: float) -> None:
    link.cmd("set_speed", speed=speed)
    link.sim_wait(1.0)
    cam.rolling.set()
    link.sim_wait(0.3)
    link.arm()
    link.sim_wait(0.6)
    link.cmd("takeoff", height=1.0, duration=2.5)
    link.sim_wait(2.5 + 1.5)
    # the camera followed the take-off; now it stays on the hover point, so the moves show as moves
    cdp.js("document.getElementById('follow').checked && document.getElementById('follow').click()")
    link.sim_wait(2.0)
    for (x, y, z, T, after) in moves:
        link.cmd("go_to", x=x, y=y, z=z, duration=T)
        link.sim_wait(T + after)
    link.cmd("land")
    link.landed()
    link.sim_wait(1.0)
    cam.rolling.clear()


SCENARIOS = {
    "twin": [(1.0, 0.0, 1.0, 2.0, 5.0), (0.0, 0.0, 1.0, 2.0, 4.0)],
    "sim": [(1.0, 0.0, 1.0, 1.5, 3.5), (0.0, 0.7, 1.1, 1.8, 3.5), (0.0, 0.0, 1.0, 1.8, 3.0)],
}


# ---------------------------------------------------------------------------- encoding
def encode(frames, out: Path, name: str, gif_width: int, gif_fps: int, speed: float = 1.0) -> dict:
    """Frames filmed with the simulator at ``speed`` x real time are played back at real time."""
    tmp = Path(tempfile.mkdtemp(prefix="swingsim_demo_frames_"))
    try:
        lines = []
        for i, (t, data) in enumerate(frames):
            f = tmp / f"f{i:05d}.jpg"
            f.write_bytes(data)
            dur = ((frames[i + 1][0] - t) if i + 1 < len(frames) else 0.1) * speed
            lines += [f"file '{f.as_posix()}'", f"duration {dur:.4f}"]
        lines.append(f"file '{(tmp / f'f{len(frames) - 1:05d}.jpg').as_posix()}'")
        concat = tmp / "frames.txt"
        concat.write_text("\n".join(lines), encoding="utf-8")
        mp4, gif = out / f"{name}.mp4", out / f"{name}.gif"
        base = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat)]
        subprocess.run(base + ["-vf", "fps=25,scale=1280:-2:flags=lanczos", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", str(mp4)],
                       check=True)
        vf = (f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[a][b];"
              f"[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle")
        subprocess.run(base + ["-vf", vf, "-loop", "0", str(gif)], check=True)
        return {"mp4": str(mp4), "mp4_MB": mp4.stat().st_size / 1e6,
                "gif": str(gif), "gif_MB": gif.stat().st_size / 1e6,
                "seconds": (frames[-1][0] - frames[0][0]) * speed, "frames": len(frames)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    ap.add_argument("--module", default="swingsim", help="ground-station module to run with -m")
    ap.add_argument("--out", default="docs/media")
    ap.add_argument("--name", default=None, help="output file name (default: <scenario>_demo)")
    ap.add_argument("--browser", default=EDGE)
    ap.add_argument("--fps", type=float, default=10.0, help="capture rate (wall clock)")
    ap.add_argument("--speed", type=float, default=1.0, choices=(0.25, 0.5, 1.0),
                    help="simulator speed while filming; the video is played back at real time")
    ap.add_argument("--gif-width", type=int, default=800)
    ap.add_argument("--gif-fps", type=int, default=6)
    ap.add_argument("--zoom", type=int, default=-2, help="mouse-wheel steps into (+) or out of (-) the 3-D view")
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH")
    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(tempfile.mkdtemp(prefix="swingsim_demo_data_"))
    profile = Path(tempfile.mkdtemp(prefix="swingsim_demo_browser_"))
    port, cdp_port = free_port(), free_port()
    server = browser = link = cam = None
    try:
        say(f"ground station on port {port}")
        server_log = open(Path(tempfile.gettempdir()) / "swingsim_demo_server.log", "w", encoding="utf-8")
        server = subprocess.Popen([sys.executable, "-m", args.module, "--port", str(port), "--data-dir",
                                   str(data_dir), "--noise", NOISE], cwd=REPO,
                                  stdout=server_log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
        link = wait_for(lambda: Link(f"ws://127.0.0.1:{port}/ws"), 60, "the ground station")
        m = link.wait(lambda m: True, 10, "telemetry")
        if args.scenario == "twin" and "twin" not in m:
            raise SystemExit("this ground station has no twin attached: use --scenario sim")
        link.cmd("set_payload", mass_g=BEAD_G, length_m=STRING_M)
        if args.scenario == "twin":
            prepare_twin(link)

        say("headless browser")
        browser = subprocess.Popen([args.browser, "--headless=new", f"--remote-debugging-port={cdp_port}",
                                    f"--user-data-dir={profile}", f"--window-size={VIEWPORT[0]},{VIEWPORT[1]}",
                                    "--force-device-scale-factor=1", "--hide-scrollbars", "--no-first-run",
                                    "--no-default-browser-check", "--disable-extensions", "--mute-audio",
                                    "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        page = wait_for(lambda: next((t for t in http_json(f"http://127.0.0.1:{cdp_port}/json/list")
                                      if t.get("type") == "page"), None), 30, "the browser page")
        cdp = Cdp(page["webSocketDebuggerUrl"])
        cdp.call("Page.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", width=VIEWPORT[0], height=VIEWPORT[1],
                 deviceScaleFactor=1, mobile=False)
        cdp.call("Page.navigate", url=f"http://127.0.0.1:{port}/")
        wait_for(lambda: cdp.js("document.getElementById('link-text').textContent === 'linked'"), 30,
                 "the page to link")
        time.sleep(1.5)
        frame_view(cdp, zoom_steps=args.zoom)
        cam = Camera(page["webSocketDebuggerUrl"], args.fps)
        cam.start()
        say("filming the flight")
        fly_demo(link, cam, cdp, SCENARIOS[args.scenario], args.speed)
        cam.stop_flag.set()
        cam.join(timeout=5)
        info = encode(cam.frames, out, args.name or f"{args.scenario}_demo", args.gif_width, args.gif_fps,
                      args.speed)
        say(json.dumps(info))
    finally:
        if cam is not None:
            cam.stop_flag.set()
        if link is not None:
            try:
                link.ws.close()
            except Exception:
                pass
        kill(browser)
        kill(server)
        shutil.rmtree(profile, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
