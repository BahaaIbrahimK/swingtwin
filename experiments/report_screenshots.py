"""Screenshots of the SwingSim ground station for the final report: the real app doing real work.

Starts its own SwingSim server (``python -m swingsim``, a free port, a fresh data folder under
``data/sim/report_screens/``) and a headless Microsoft Edge driven over the Chrome DevTools
Protocol, then flies the scenario from the ground-station UI as an operator would (form fields and
buttons; every command's reply is checked):

  1. sensor noise ``assumed_inflight`` (server option); bead 6.5 g on 0.30 m (GO in the trade study);
  2. the twin's *Calibration hover* (no payload; the bead is put back afterwards);
  3. a recorded identification flight: take-off to 1.0 m, 16 s hover to settle (contains the
     mass window), the nudge of ``twin_core.protocol.nudge_protocol(0.25, 1.2)`` (0.25 m in x in
     1.2 s, 6 s free swing, back, 6 s free swing), the slow default landing;
  4. *Identify last flight*, waiting for the result (the live twin gets the parameters);
  5. a second flight tracked by the live twin: take-off, settle, then a 1 m go_to in 3.5 s (the
     unshaped duration the trade study rates GO for this payload). Phases 1-4 and the settle run at
     2x; the swing is flown and captured at 1x, so the rate meter reads normally.

During the swing it captures at the peaks of the true swing |theta_x|. For each capture, incoming
WebSocket messages are held in the page for a moment (a small init script; nothing on screen
changes), so the picture and the numbers recorded with it come from the same telemetry message. The candidate with the largest true
swing in the camera's x-z plane (|theta_x|) that passes the checks (live twin TRACKING, FLYING, no
toast or guard alert, 3-D view drawn, rate 1x) is kept. If none passes (e.g. the swing guard
fired), the move is flown again in the other direction. The 3-D view is framed once after loading,
as a user would: 8 mouse-wheel steps in, then a 25 px downward orbit drag. If the swing guard holds
the drone during the take-off (it is armed once the bead is lifted), the operator flies it back to
1.0 m before the settle; the hold is recorded in the JSON.

Outputs (in ``<Project>/report/figures``, or $SWINGTWIN_REPORT_FIGURES, as report_style.py):
    fig_swingsim_full.png    the whole UI mid-flight (1600 x 1000 CSS px at 2x)
    fig_swingsim_3d.png      crop: the 3-D view (drone, string, bead, trails)
    fig_swingsim_twin.png    crop: right-hand panels from Live twin to the Twin identification table
    swingsim_screens.json    what they show, read from the telemetry at capture time

Run from the repository root (about 2 min):
    .venv/Scripts/python experiments/report_screenshots.py
Never touches another SwingSim server (e.g. the user's on port 8765) or data/sim/swingsim; it stops
the server and the browser it started, also on error.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from twin_core.protocol import GoTo, nudge_protocol  # noqa: E402

OUT = Path(os.environ.get("SWINGTWIN_REPORT_FIGURES", REPO.parent / "report" / "figures"))
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
USER_PORT = 8765  # the user's own SwingSim: never used
VIEWPORT = (1600, 1000)
SCALE = 2

NOISE = "assumed_inflight"
BEAD_G, STRING_M = 6.5, 0.30
HEIGHT, TAKEOFF_S = 1.0, 2.5
SETTLE_S = 16.0  # hover after the take-off plan before the nudge (take-off overshoot: >= 15 s)
NUDGE = nudge_protocol(0.25, 1.2, height=HEIGHT)  # the identification protocol (x axis)
SWING_TARGETS = [(1.0, 0.0, HEIGHT), (0.0, 0.0, HEIGHT), (1.0, 0.0, HEIGHT)]  # one per attempt

T0 = time.monotonic()


def say(text: str) -> None:
    print(f"[{time.monotonic() - T0:6.1f} s] {text}", flush=True)


def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def os_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pick_port(preferred: int | None) -> int:
    if preferred is not None:
        if not port_free(preferred):
            raise SystemExit(f"port {preferred} is in use")
        return preferred
    return next((p for p in range(8791, 8800) if port_free(p)), None) or os_port()


def http_json(url: str, timeout: float = 2.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def kill_tree(proc: subprocess.Popen | None, name: str) -> None:
    """Stop a process this script started, with its children (Windows: taskkill /T)."""
    if proc is None or proc.poll() is not None:
        return
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        say(f"WARNING: {name} (pid {proc.pid}) did not exit")


# ====================================================================== the script's own link
class Link:
    """A second ground-station client on /ws, used only to watch the telemetry (the commands are
    sent from the UI). Keeps the latest message and the last 30 s (without the log rows)."""

    def __init__(self, url: str):
        self.ws = connect(url, max_size=None, open_timeout=10)
        self.hello = json.loads(self.ws.recv(timeout=10))
        self._cv = threading.Condition()
        self.last: dict | None = None
        self.recent: deque = deque(maxlen=1500)
        self.notices: list = []
        self.closed = False
        threading.Thread(target=self._read, name="report-link", daemon=True).start()

    def _read(self) -> None:
        try:
            for raw in self.ws:
                m = json.loads(raw)
                if m.get("type") != "telemetry":
                    continue
                m.pop("log_rows", None)
                with self._cv:
                    self.last = m
                    self.recent.append(m)
                    self.notices += m.get("notices", [])
                    self._cv.notify_all()
        except (ConnectionClosed, OSError):
            pass
        finally:
            with self._cv:
                self.closed = True
                self._cv.notify_all()

    def wait(self, pred, timeout: float, what: str) -> dict:
        deadline = time.monotonic() + timeout
        with self._cv:
            while True:
                if self.last is not None and pred(self.last):
                    return self.last
                if self.closed:
                    raise RuntimeError(f"the server link closed while waiting for {what}")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"timed out after {timeout:.0f} s waiting for {what}")
                self._cv.wait(min(left, 0.5))

    @property
    def t(self) -> float:
        return self.wait(lambda m: True, 10, "telemetry")["t"]

    def until_t(self, t_sim: float, what: str = "") -> dict:
        speed = self.wait(lambda m: True, 10, "telemetry")["sim"]["speed"]
        timeout = max(0.0, t_sim - self.t) / speed * 2.0 + 15.0
        return self.wait(lambda m: m["t"] >= t_sim, timeout, what or f"sim time {t_sim:.1f} s")

    def sim_wait(self, seconds: float) -> dict:
        return self.until_t(self.t + seconds)

    def find(self, t_text: str) -> dict | None:
        with self._cv:
            return next((m for m in reversed(self.recent) if f"{m['t']:.3f}" == t_text), None)

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass


# ====================================================================== Chrome DevTools Protocol
class Cdp:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=None, open_timeout=10)
        self.n = 0
        self.problems: list = []  # console errors, exceptions, log errors of the page

    def call(self, method: str, timeout: float = 30.0, **params) -> dict:
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"CDP {method} timed out")
            m = json.loads(self.ws.recv(timeout=left))
            if m.get("id") == mid:
                if "error" in m:
                    raise RuntimeError(f"CDP {method}: {m['error']}")
                return m.get("result", {})
            self._event(m)

    def _event(self, m: dict) -> None:
        method, p = m.get("method"), m.get("params", {})
        if method == "Runtime.exceptionThrown":
            d = p.get("exceptionDetails", {})
            self.problems.append({"kind": "exception", "text": (d.get("exception") or {}).get(
                "description") or d.get("text")})
        elif method == "Runtime.consoleAPICalled" and p.get("type") in ("error", "assert"):
            self.problems.append({"kind": "console." + p["type"], "text": " ".join(
                str(a.get("value", a.get("description", ""))) for a in p.get("args", []))})
        elif method == "Log.entryAdded" and p.get("entry", {}).get("level") == "error":
            e = p["entry"]
            self.problems.append({"kind": f"log.{e.get('source')}", "text": e.get("text"),
                                  "url": e.get("url")})

    def js(self, expr: str, timeout: float = 30.0):
        r = self.call("Runtime.evaluate", timeout=timeout, expression=expr, returnByValue=True,
                      awaitPromise=True)
        if "exceptionDetails" in r:
            d = r["exceptionDetails"]
            raise RuntimeError(f"page script failed: {(d.get('exception') or {}).get('description') or d.get('text')}")
        return r["result"].get("value")

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass


# Capture aid, injected before the app loads. (1) While ``__shot.hold`` is true the page queues the
# incoming WebSocket messages instead of handling them, so the screenshot and the numbers recorded
# with it come from one telemetry message; ``release()`` hands them over in order. (2) It keeps the
# replies to the UI's commands, so the script can check each button press. (3) ``press``/``fill``
# operate the controls like a user (a click; typing into a field).
INIT_JS = r"""
(() => {
  const Native = window.WebSocket;
  const shot = { hold: false, queue: [], replies: [], last: null };
  window.__shot = shot;
  const kind = (d) => { const m = typeof d === 'string' && /^\{"type":\s*"(\w+)"/.exec(d); return m ? m[1] : null; };
  class HeldWebSocket extends Native {
    set onmessage(fn) {
      super.onmessage = (ev) => {
        const k = kind(ev.data);
        if (k === 'reply') shot.replies.push(JSON.parse(ev.data));
        if (shot.hold) { shot.queue.push([fn, ev]); return; }
        if (k === 'telemetry') shot.last = ev.data;
        fn(ev);
      };
    }
    get onmessage() { return super.onmessage; }
  }
  window.WebSocket = HeldWebSocket;
  shot.release = () => {
    shot.hold = false;
    const q = shot.queue; shot.queue = [];
    for (const [fn, ev] of q) {
      if (kind(ev.data) === 'telemetry') shot.last = ev.data;
      try { fn(ev); } catch (e) { console.error(e); }
    }
    return q.length;
  };
  shot.press = (sel) => {
    const b = document.querySelector(sel);
    if (!b) return 'missing';
    if (b.disabled) return 'disabled';
    b.click();
    return 'clicked';
  };
  shot.fill = (values) => {
    for (const [id, v] of Object.entries(values)) {
      const el = document.getElementById(id);
      el.value = v;
      el.dispatchEvent(new Event('input', { bubbles: true }));
    }
  };
})();
"""

READ_JS = r"""
(() => {
  const q = (s) => document.querySelector(s);
  const box = (el) => { const b = el.getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; };
  const ids = ['simtime', 'rtf', 'phase-text', 'fwstate', 'live-state', 'live-note', 'lv-tx', 'lv-sx',
    'lv-trx', 'lv-ty', 'lv-sy', 'lv-try', 'lv-nis', 'lv-lat', 'lv-model', 'guard-state', 'twin-status',
    'id-mass', 'id-mass-sd', 'id-mass-true', 'id-len', 'id-len-sd', 'id-len-true', 'pl-current',
    'rec-path', 'link-text'];
  return {
    texts: Object.fromEntries(ids.map((i) => [i, document.getElementById(i).textContent.trim()])),
    noise: q('#noise').value,
    speed: (q('#speed .seg-btn[aria-pressed="true"]') || {}).textContent || null,
    toasts: [...document.querySelectorAll('#toasts .toast')].map((e) => e.textContent),
    guardAlert: !q('#guard-alert').hidden,
    rects: { view: box(q('.view')), side: box(q('.side')), live: box(q('#live-panel')),
      twin: box(q('#twin-panel')), legend: box(q('.view-legend')) },
    sideScroll: q('.side').scrollTop,
    dpr: window.devicePixelRatio, inner: [window.innerWidth, window.innerHeight],
    lastT: window.__shot.last ? JSON.parse(window.__shot.last).t : null,
  };
})()
"""


class Ui:
    """The ground station in the browser, operated through its own controls."""

    def __init__(self, cdp: Cdp):
        self.cdp = cdp

    def fill(self, **values) -> None:
        self.cdp.js(f"window.__shot.fill({json.dumps({k.replace('_', '-'): v for k, v in values.items()})})")

    def press(self, sel: str, cmd: str, timeout: float = 10.0, check: bool = True) -> dict:
        """Click a control once it is enabled; return the server's reply to the command it sent."""
        deadline = time.monotonic() + timeout
        n0 = self.cdp.js("window.__shot.replies.length")
        while True:
            state = self.cdp.js(f"window.__shot.press({json.dumps(sel)})")
            if state == "clicked":
                break
            if state == "missing" or time.monotonic() > deadline:
                raise RuntimeError(f"cannot press {sel}: {state}")
            time.sleep(0.05)
        while True:
            for r in self.cdp.js(f"window.__shot.replies.slice({n0})"):
                if r.get("cmd") == cmd:
                    if check and not r.get("ok"):
                        raise RuntimeError(f"{cmd} (from {sel}) refused: {r.get('error')}")
                    return r
            if time.monotonic() > deadline:
                raise TimeoutError(f"no reply to {cmd} (from {sel})")
            time.sleep(0.03)

    def arm(self, link: Link, tries: int = 12) -> None:
        """Arming is refused until the supervisor's pre-flight checks pass: retry for a while."""
        for _ in range(tries):
            link.wait(lambda m: m["supervisor"]["state"] == 2, 30, "pre-flight checks passed")
            if self.press("#btn-arm", "arm", check=False).get("ok"):
                link.wait(lambda m: m["supervisor"]["armed"], 5, "armed")
                return
            time.sleep(0.25)
        raise RuntimeError("arming refused repeatedly")

    def go_to(self, x: float, y: float, z: float, duration: float) -> dict:
        self.fill(go_x=f"{x:.2f}", go_y=f"{y:.2f}", go_z=f"{z:.2f}", go_yaw="0", go_t=f"{duration:g}")
        return self.press("#btn-goto", "go_to")


# ====================================================================== processes
def start_server(port: int, data_dir: Path) -> subprocess.Popen:
    log = open(data_dir / "server.log", "w", encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "swingsim", "--port", str(port), "--data-dir",
                             str(data_dir), "--noise", NOISE, "--speed", "2"],
                            cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env)
    log.close()
    return proc


def start_edge(edge: str, cdp_port: int, profile: Path, log_path: Path) -> subprocess.Popen:
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.Popen([edge, "--headless=new", f"--remote-debugging-port={cdp_port}",
                                 f"--user-data-dir={profile}",
                                 f"--window-size={VIEWPORT[0]},{VIEWPORT[1]}",
                                 f"--force-device-scale-factor={SCALE}",
                                 "--run-all-compositor-stages-before-draw", "--hide-scrollbars",
                                 "--no-first-run", "--no-default-browser-check",
                                 "--disable-extensions", "--mute-audio", "about:blank"],
                                stdout=log, stderr=subprocess.STDOUT)


def wait_for(fn, timeout: float, what: str, proc: subprocess.Popen | None = None):
    deadline = time.monotonic() + timeout
    while True:
        try:
            v = fn()
            if v:
                return v
        except Exception:
            pass
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{what}: the process exited (code {proc.returncode})")
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.2)


# ====================================================================== capture
def bead_pixels(img: Image.Image, rect, legend, dpr: float) -> int:
    """Pixels of the bead colour (#d95926: bead, its marker and trail) in the 3-D view with the
    legend masked: zero means the WebGL view was not drawn."""
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    x0, y0, w, h = (round(v * dpr) for v in rect)
    lx, ly, lw, lh = (round(v * dpr) for v in legend)
    a[ly:ly + lh, lx:lx + lw] = 0
    a = a[y0:y0 + h, x0:x0 + w]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return int(np.count_nonzero((r > 170) & (g > 55) & (g < 130) & (b < 70)))


def capture(cdp: Cdp, link: Link) -> dict:
    cdp.js("window.__shot.hold = true")
    try:
        time.sleep(0.4)  # the render loop (or its 4 Hz watchdog) draws the held state
        before = cdp.js(READ_JS)
        shot = cdp.call("Page.captureScreenshot", timeout=60, format="png", fromSurface=True,
                        captureBeyondViewport=False)
        after = cdp.js(READ_JS)
    finally:
        cdp.js("window.__shot.release()")
    img = Image.open(io.BytesIO(base64.b64decode(shot["data"])))
    img.load()
    shown = link.find(before["texts"]["simtime"])  # the message behind the panels' numbers
    latest = link.find(f"{before['lastT']:.3f}") if before["lastT"] is not None else None
    return {"img": img, "dom": before, "stable": before["texts"] == after["texts"],
            "shown": shown, "latest": latest}


def judge(c: dict) -> list:
    """Reasons to reject a candidate (empty: usable)."""
    d, m, why = c["dom"], c["shown"], []
    tx = d["texts"]
    if not c["stable"]:
        why.append("panel text changed during the capture")
    if m is None:
        why.append("no telemetry for the displayed time")
    if tx["phase-text"] != "FLYING":
        why.append(f"phase {tx['phase-text']}")
    if tx["live-state"] != "TRACKING":
        why.append(f"live twin {tx['live-state']}")
    if d["toasts"]:
        why.append(f"toast: {d['toasts']}")
    if d["guardAlert"]:
        why.append("guard alert shown")
    if tx["id-mass"] == "—":
        why.append("no identification shown")
    if c["bead_px"] < 40:
        why.append(f"3-D view not drawn ({c['bead_px']} bead pixels)")
    try:
        if abs(float(tx["rtf"]) - 1.0) > 0.03:
            why.append(f"rate {tx['rtf']}")
    except ValueError:
        why.append(f"rate {tx['rtf']}")
    if m is not None and (m["sim"]["speed"] != 1.0 or m["twin_live"]["guard"]["alert"]):
        why.append("speed not 1x or guard alert")
    return why


def frame_camera(cdp: Cdp, zoom_steps: int, tilt_px: float) -> None:
    """Frame the 3-D view as a user would: mouse-wheel zoom, then a short vertical drag (orbit
    controls: dragging down raises the camera, so it looks down on the drone and string)."""
    x, y, w, h = cdp.js(READ_JS)["rects"]["view"]
    cx, cy = x + w / 2, y + h / 2
    for _ in range(zoom_steps):
        cdp.call("Input.dispatchMouseEvent", type="mouseWheel", x=cx, y=cy, deltaX=0, deltaY=-100)
        time.sleep(0.05)
    if tilt_px:
        mouse = lambda kind, yy, **kw: cdp.call("Input.dispatchMouseEvent", type=kind, x=cx, y=yy,
                                                  button="left", **kw)
        mouse("mousePressed", cy, buttons=1, clickCount=1)
        for i in range(1, 11):
            mouse("mouseMoved", cy + tilt_px * i / 10, buttons=1)
            time.sleep(0.03)
        mouse("mouseReleased", cy + tilt_px, buttons=0, clickCount=1)


def crop(img: Image.Image, box, dpr: float) -> Image.Image:
    x0, y0, x1, y1 = (round(v * dpr) for v in box)
    return img.crop((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)))


SCROLL_JS = r"""
(() => {
  // the smallest scroll that shows the Twin table, stopping in the gap above a Flight-panel row
  const side = document.querySelector('.side');
  const top = side.getBoundingClientRect().top - side.scrollTop;  // content offset 0
  const off = (el) => el.getBoundingClientRect().top - top;
  const twin = document.getElementById('twin-panel');
  const need = off(twin) + twin.getBoundingClientRect().height - side.clientHeight + 2;
  if (need <= 0) return 0;
  const rows = [...document.getElementById('h-flight').parentElement.children, document.getElementById('live-panel')];
  const stops = rows.map((el) => off(el) - 6).filter((v) => v >= need);
  if (!stops.length || stops[0] > off(document.getElementById('live-panel'))) return null;
  side.scrollTop = Math.min(...stops);
  return side.scrollTop;
})()
"""


def ensure_side_view(cdp: Cdp) -> dict:
    """Scroll the side column (if needed) so the panels from Live twin to the Twin table are in
    view (the twin crop needs them on screen), cutting the Flight panel between two rows."""
    if cdp.js(SCROLL_JS) is None:
        raise RuntimeError("the Live twin and Twin panels do not fit in the side column")
    return cdp.js(READ_JS)


def next_peak(link: Link, t_end: float, min_deg: float) -> dict | None:
    """Wait for the next local maximum of the true |theta_x| (the bead at the end of its arc,
    the swing plane the camera looks at) of at least ``min_deg``; None at ``t_end``."""
    hist: deque = deque(maxlen=3)
    last = None
    while True:
        m = link.wait(lambda m: m["t"] != last, 5, "telemetry")
        last = m["t"]
        if last >= t_end:
            return None
        th = m["swing"]["theta_deg"][0]
        if th is None:
            continue
        hist.append(abs(th))
        if len(hist) == 3 and hist[0] <= hist[1] > hist[2] and hist[1] >= min_deg:
            return m


# ====================================================================== scenario
def run(args) -> dict:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    data_dir = Path(args.data_dir) if args.data_dir else REPO / "data" / "sim" / "report_screens" / stamp
    if data_dir.resolve() == (REPO / "data" / "sim" / "swingsim").resolve():
        raise SystemExit("refusing to use the user's data/sim/swingsim")
    if data_dir.exists() and any(data_dir.iterdir()):
        raise SystemExit(f"{data_dir} is not empty: a fresh folder is needed (no old calibration)")
    data_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    port = pick_port(args.port)
    cdp_port = os_port()
    while cdp_port in (port, USER_PORT):
        cdp_port = os_port()
    profile = Path(tempfile.mkdtemp(prefix="swingsim_report_edge_"))
    server = edge = None
    link = cdp = None
    timing = {}
    try:
        say(f"SwingSim server on port {port}, data {data_dir}")
        server = start_server(port, data_dir)
        link = wait_for(lambda: Link(f"ws://127.0.0.1:{port}/ws"), 60, "the server link", server)
        m = link.wait(lambda m: True, 10, "telemetry")
        if "twin" not in m or "twin_live" not in m:
            raise RuntimeError("the server has no twin / live twin attached")
        if m["twin"]["calibration"] is not None or m["twin_live"]["params"] is not None:
            raise RuntimeError("the fresh data folder already has a calibration or live params")

        say(f"headless Edge (CDP port {cdp_port})")
        edge = start_edge(args.edge, cdp_port, profile, data_dir / "edge.log")
        version = wait_for(lambda: http_json(f"http://127.0.0.1:{cdp_port}/json/version"), 30,
                           "Edge DevTools", edge)
        page = wait_for(lambda: next((t for t in http_json(f"http://127.0.0.1:{cdp_port}/json/list")
                                      if t.get("type") == "page"), None), 30, "the page target", edge)
        cdp = Cdp(page["webSocketDebuggerUrl"])
        for domain in ("Page", "Runtime", "Log"):
            cdp.call(f"{domain}.enable")
        cdp.call("Page.addScriptToEvaluateOnNewDocument", source=INIT_JS)
        cdp.call("Page.navigate", url=f"http://127.0.0.1:{port}/")
        wait_for(lambda: cdp.js("!!window.__shot && document.getElementById('link-text').textContent"
                                " === 'linked' && document.getElementById('noise').options.length > 1"),
                 30, "the ground station page")
        inner = cdp.js("[innerWidth, innerHeight, devicePixelRatio]")
        if inner != [VIEWPORT[0], VIEWPORT[1], SCALE]:
            say(f"viewport {inner}: setting {VIEWPORT} at {SCALE}x")
            cdp.call("Emulation.setDeviceMetricsOverride", width=VIEWPORT[0], height=VIEWPORT[1],
                     deviceScaleFactor=SCALE, mobile=False)
            inner = cdp.js("[innerWidth, innerHeight, devicePixelRatio]")
        ui = Ui(cdp)
        frame_camera(cdp, args.zoom_steps, args.tilt_px)
        timing["setup"] = time.monotonic() - T0

        # ------------------------------------------------------------ 1. payload (noise: server)
        ui.fill(pl_mass=f"{BEAD_G:g}", pl_len=f"{STRING_M:.2f}")
        r = ui.press("#btn-payload", "set_payload")
        say(f"bead set: {r['result']['payload']['mass'] * 1e3:.1f} g on {r['result']['payload']['cable_length']:.3f} m;"
            f" noise {link.last['sim']['noise']}")

        # ------------------------------------------------------------ 2. calibration hover
        ui.press("#btn-cal", "calibration_hover")
        link.wait(lambda m: m["twin"]["busy"], 10, "calibration start")
        m = link.wait(lambda m: not m["twin"]["busy"], 300, "the calibration hover")
        say(f"twin: {m['twin']['status']}")
        if not m["twin"]["status"].startswith("calibrated"):
            raise RuntimeError(m["twin"]["status"])
        m = link.wait(lambda m: m["swing"]["present"] and abs(m["swing"]["mass_kg"] - BEAD_G / 1e3) < 1e-9,
                      10, "the bead back on")
        timing["calibration"] = time.monotonic() - T0

        # ------------------------------------------------------------ 3. identification flight
        ui.press("#btn-rec", "record_start")
        link.sim_wait(0.3)
        ui.arm(link)
        link.sim_wait(0.6)
        ui.fill(to_h=f"{HEIGHT:.2f}", to_t=f"{TAKEOFF_S:g}")
        ui.press("#btn-takeoff", "takeoff")
        t_to = link.t
        say("identification flight: take-off")
        t_nudge = t_to + TAKEOFF_S + SETTLE_S
        first = next(s.t0 for s in NUDGE.segments if s.step.purpose == "nudge")
        for s in NUDGE.segments:
            if s.step.purpose not in ("nudge", "free_swing"):
                continue  # the protocol's settle + mass holds are inside the 16 s settle above
            link.until_t(t_nudge + s.t0 - first)
            if isinstance(s.step, GoTo):
                ui.go_to(*s.end, s.step.duration)
                say(f"  nudge to x = {s.end[0]:.2f} m in {s.step.duration} s")
        link.until_t(t_nudge + NUDGE.duration - first)
        ui.press("#btn-land", "land")
        link.wait(lambda m: m["phase"] == "DISARMED", 90, "landed and disarmed")
        r = ui.press("#btn-rec", "record_stop")
        flight1 = r["result"]["path"]
        say(f"identification flight saved: {flight1}")
        timing["identification_flight"] = time.monotonic() - T0

        # ------------------------------------------------------------ 4. identify
        ui.press("#btn-ident", "identify")
        link.wait(lambda m: m["twin"]["busy"], 10, "identification start")
        m = link.wait(lambda m: not m["twin"]["busy"], 600, "the identification")
        say(f"twin: {m['twin']['status']}")
        ident = m["twin"]["result"]
        if ident is None:
            raise RuntimeError(m["twin"]["status"])
        m = link.wait(lambda m: m["twin_live"]["params"] is not None, 10, "the live twin's parameters")
        live_params = m["twin_live"]["params"]
        q = json.loads((data_dir / "live_params.json").read_text(encoding="utf-8"))["process_noise"]
        say(f"live twin model: process noise q = {q:.3g}"
            + ("  (AT THE FIT'S LOWER BOUND 1e-6: the live sigma will be too small)" if q <= 1.01e-6 else ""))
        timing["identify"] = time.monotonic() - T0

        # ------------------------------------------------------------ 5. tracked flight
        ui.arm(link)
        link.sim_wait(0.6)
        ui.press("#btn-takeoff", "takeoff")
        t_to = link.t
        say("tracked flight: take-off (2x)")
        link.until_t(t_to + TAKEOFF_S + 6.0)
        g = link.last["twin_live"]["guard"]
        takeoff_guard = {"holds": g["holds"], "last": g["last"], "takeoff_t": t_to, "releveled": False}
        if g["holds"]:
            say(f"  the swing guard held during the take-off: {g['last']}")
        sp = link.last["setpoint"]["pos"]
        if sp is None or abs(sp[2] - HEIGHT) > 0.03:  # a hold freezes the climb or the overshoot
            say(f"  setpoint {sp}: back to {HEIGHT} m (operator)")
            ui.go_to(0.0, 0.0, HEIGHT, 2.0)
            takeoff_guard["releveled"] = True
            link.sim_wait(2.0)
        link.until_t(t_to + TAKEOFF_S + 8.0)
        ui.press('#speed .seg-btn[data-speed="1"]', "set_speed")
        t_1x = time.monotonic()
        say("speed 1x")
        link.until_t(t_to + TAKEOFF_S + SETTLE_S)
        while time.monotonic() - t_1x < 6.0:  # the rate meter averages over ~5 s
            time.sleep(0.1)
        link.wait(lambda m: m["twin_live"]["status"] == "tracking", 10, "the live twin tracking")
        g = link.last["twin_live"]["guard"]
        takeoff_guard.update(holds=g["holds"], last=g["last"])
        layout = ensure_side_view(cdp)

        best, tried = None, []
        for attempt, target in enumerate(SWING_TARGETS[:args.attempts], 1):
            holds0 = link.last["twin_live"]["guard"]["holds"]
            ui.go_to(*target, args.move_s)
            t_go = link.t
            say(f"attempt {attempt}: go_to {target} in {args.move_s} s at t = {t_go:.2f} s")
            link.until_t(t_go + args.first_shot_s)
            while next_peak(link, t_go + args.move_s + args.after_s, args.min_swing_deg):
                c = capture(cdp, link)
                c["bead_px"] = bead_pixels(c["img"], c["dom"]["rects"]["view"],
                                           c["dom"]["rects"]["legend"], c["dom"]["dpr"])
                c["why"] = judge(c)
                c["attempt"], c["target"], c["t_go"] = attempt, target, t_go
                m = c["shown"]
                ok = m is not None and None not in m["swing"]["theta_deg"]
                c["swing_deg"] = math.hypot(*m["swing"]["theta_deg"]) if ok else 0.0
                c["swing_x_deg"] = abs(m["swing"]["theta_deg"][0]) if ok else 0.0  # in the view plane
                tried.append(c)
                say(f"  capture at t = {c['dom']['texts']['simtime']} s: |theta_x| {c['swing_x_deg']:.1f} deg, "
                    f"{len(c['dom']['toasts'])} toasts, bead px {c['bead_px']}"
                    + (f"  REJECT: {'; '.join(c['why'])}" if c["why"] else ""))
                if not c["why"] and (best is None or c["swing_x_deg"] > best["swing_x_deg"]):
                    best = c
            if link.last["twin_live"]["guard"]["holds"] > holds0:
                say("  the swing guard held the drone during this move")
            if best is not None:
                break
            link.sim_wait(10.0)  # let toasts and the swing calm before flying back
        if best is None:
            raise RuntimeError("no usable capture: " + " | ".join("; ".join(c["why"]) for c in tried))
        timing["captures"] = time.monotonic() - T0

        ui.press("#btn-land", "land")
        try:
            final = link.wait(lambda m: m["phase"] == "DISARMED", 60, "landed after the tracked flight")["phase"]
        except TimeoutError:
            final = link.last["phase"]
        say(f"landed: {final}")

        # ------------------------------------------------------------ save
        img, d, dpr = best["img"], best["dom"], best["dom"]["dpr"]
        files = {"full": out / "fig_swingsim_full.png", "3d": out / "fig_swingsim_3d.png",
                 "twin": out / "fig_swingsim_twin.png"}
        img.save(files["full"], optimize=True)
        vx, vy, vw, vh = d["rects"]["view"]
        crop(img, (vx, vy, vx + vw, vy + vh), dpr).save(files["3d"], optimize=True)
        sx, sy, sw, sh = d["rects"]["side"]
        top, bottom = d["rects"]["live"][1], d["rects"]["twin"][1] + d["rects"]["twin"][3]
        crop(img, (sx, max(sy, top), sx + sw, min(sy + sh, bottom)), dpr).save(files["twin"], optimize=True)
        timing["total"] = time.monotonic() - T0
        record = describe(best, tried, ident, live_params, takeoff_guard, m_cal=link.last["twin"]["calibration"],
                          flight1=flight1, data_dir=data_dir, port=port, version=version,
                          inner=inner, files=files, timing=timing, final_phase=final,
                          problems=cdp.problems, layout=layout, args=args)
        (out / "swingsim_screens.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
        say(f"wrote {', '.join(p.name for p in files.values())} and swingsim_screens.json to {out}")
        return record
    finally:
        if cdp is not None:
            try:
                bws = connect(http_json(f"http://127.0.0.1:{cdp_port}/json/version")["webSocketDebuggerUrl"],
                              open_timeout=5)
                bws.send(json.dumps({"id": 1, "method": "Browser.close"}))
                bws.close()
                edge.wait(timeout=10)
            except Exception:
                pass
            cdp.close()
        kill_tree(edge, "Edge")
        if link is not None:
            link.close()
        kill_tree(server, "SwingSim server")
        for _ in range(10):  # Edge may hold its profile for a moment after exiting
            shutil.rmtree(profile, ignore_errors=True)
            if not profile.exists():
                break
            time.sleep(0.5)
        say("server and browser stopped")


FIGURE_TEXT = {
    "full": "the whole ground station mid-flight: 3-D view, strip charts, all side panels",
    "3d": "crop of the 3-D view: drone, string, bead and their trails, go-to target",
    "twin": "crop of the right-hand panels from Live twin down to the Twin identification table",
}


def describe(best, tried, ident, live_params, takeoff_guard, m_cal, flight1, data_dir, port, version, inner,
             files, timing, final_phase, problems, layout, args) -> dict:
    m, d, latest = best["shown"], best["dom"], best["latest"]
    lv = m["twin_live"]
    th, sg = lv["theta_deg"], lv["sigma_deg"]
    truth = m["swing"]["theta_deg"]
    rel = lambda p: str(Path(p).resolve().relative_to(REPO)) if Path(p).resolve().is_relative_to(REPO) else str(p)
    pf = Path(data_dir) / "live_params.json"
    q = json.loads(pf.read_text(encoding="utf-8"))["process_noise"] if pf.exists() else None
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "experiments/report_screenshots.py",
        "browser": {"version": version.get("Browser"), "viewport_css_px": inner[:2],
                    "device_scale_factor": inner[2], "headless": True},
        "server": {"command": f"python -m swingsim --port {port} --noise {NOISE} --speed 2",
                   "data_dir": rel(data_dir), "config": "configs/cf21bl_swingtwin.yaml"},
        "scenario": {
            "noise_preset": NOISE, "payload": {"mass_g": BEAD_G, "length_m": STRING_M},
            "calibration": {"kappa": m_cal["kappa"], "flight": rel(m_cal["flight"])},
            "identification_flight": {"path": rel(flight1), "height_m": HEIGHT,
                                      "settle_s": SETTLE_S, "protocol": NUDGE.name,
                                      "nudge": NUDGE.cflib_commands()},
            "tracked_flight_takeoff": {"sim_time_takeoff_s": takeoff_guard["takeoff_t"],
                                       "guard_holds_before_move": takeoff_guard["holds"],
                                       "guard_last_before_move": takeoff_guard["last"],
                                       "releveled_to_height_by_operator": takeoff_guard["releveled"]},
            "camera": {"view": "orbit, follow drone", "wheel_zoom_steps": args.zoom_steps,
                       "tilt_drag_px": args.tilt_px},
            "tracked_flight_move": {"target_m": list(best["target"]), "duration_s": args.move_s,
                                    "attempt": best["attempt"], "sim_time_go_to_s": best["t_go"]},
        },
        "identification": {
            "mass_g": ident["mass_g"], "mass_std_g": ident["mass_std_g"],
            "true_mass_g": ident["true_mass_g"],
            "mass_error_g": ident["mass_g"] - ident["true_mass_g"],
            "length_m": ident["length_m"], "length_std_m": ident["length_std_m"],
            "true_length_m": ident["true_length_m"],
            "length_error_m": ident["length_m"] - ident["true_length_m"],
            "live_model": live_params,
            "process_noise": q,  # exact, from live_params.json (the telemetry rounds it)
            "process_noise_at_lower_bound": q is not None and q <= 1.01e-6,  # fit bound 1e-6
        },
        "capture": {
            "sim_time_s": m["t"],
            "sim_time_3d_and_charts_s": latest["t"] if latest else None,
            "speed": m["sim"]["speed"], "realtime_factor": m["sim"]["realtime_factor"],
            "noise_preset": m["sim"]["noise"], "phase": m["phase"],
            "seconds_after_go_to": round(m["t"] - best["t_go"], 3),
            "drone_pos_m": m["state"]["pos"], "setpoint_m": m["setpoint"]["pos"],
            "live_twin": {
                "status": lv["status"], "tracking_s": lv["tracking_s"],
                "theta_hat_deg": th, "two_sigma_deg": [2 * s for s in sg], "truth_deg": truth,
                "error_deg": [a - b for a, b in zip(th, truth)],
                "inside_2sigma": [abs(a - b) <= 2 * s for a, b, s in zip(th, truth, sg)],
                "nis": lv["nis"], "latency_ms": lv["latency_ms"],
                "guard": {k: lv["guard"][k] for k in ("enabled", "limit_deg", "armed", "why",
                                                      "metric_deg", "holds", "last")},
                "load": lv["load"],
            },
            "charts_and_3d_message": None if latest is None else {
                "t": latest["t"], "swing_truth_deg": latest["swing"]["theta_deg"],
                "theta_hat_deg": latest["twin_live"]["theta_deg"],
                "two_sigma_deg": [2 * v for v in latest["twin_live"]["sigma_deg"]],
                "drone_pos_m": latest["state"]["pos"]},
            "displayed_text": d["texts"],
            "side_column_scroll_px": layout["sideScroll"],
        },
        "figures": {p.name: {"shows": FIGURE_TEXT[k], "size_px": list(Image.open(p).size)}
                    for k, p in files.items()},
        "candidates": [{"sim_time_s": c["dom"]["texts"]["simtime"], "attempt": c["attempt"],
                        "swing_deg": round(c["swing_deg"], 2), "swing_x_deg": round(c["swing_x_deg"], 2),
                        "bead_px": c["bead_px"],
                        "rejected": c["why"], "chosen": c is best} for c in tried],
        "page_problems": problems,
        "final_phase_after_landing": final_phase,
        "wall_time_s": {k: round(v, 1) for k, v in timing.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=None, help="server port (default: first free from 8791)")
    ap.add_argument("--data-dir", default=None,
                    help="fresh folder for the server's recordings (default data/sim/report_screens/<time>)")
    ap.add_argument("--out", default=str(OUT), help="figure folder (default <Project>/report/figures)")
    ap.add_argument("--edge", default=EDGE)
    ap.add_argument("--move-s", type=float, default=3.5, help="duration of the 1 m swing move (s)")
    ap.add_argument("--first-shot-s", type=float, default=0.8, help="first capture after the go_to (s)")
    ap.add_argument("--min-swing-deg", type=float, default=3.0,
                    help="capture only at swing peaks (true |theta_x|) of at least this (deg)")
    ap.add_argument("--after-s", type=float, default=2.0, help="keep capturing until move end + this (s)")
    ap.add_argument("--attempts", type=int, default=3, help="moves to fly if no capture is usable")
    ap.add_argument("--zoom-steps", type=int, default=8, help="mouse-wheel steps into the 3-D view")
    ap.add_argument("--tilt-px", type=float, default=25.0,
                    help="vertical orbit drag in the 3-D view (CSS px; down = look down more)")
    args = ap.parse_args()
    if args.port == USER_PORT:
        raise SystemExit(f"port {USER_PORT} is the user's own SwingSim")
    if not Path(args.edge).exists():
        raise SystemExit(f"Microsoft Edge not found: {args.edge}")
    rec = run(args)
    c = rec["capture"]["live_twin"]
    i = rec["identification"]
    print(json.dumps({"identification": {k: i[k] for k in ("mass_g", "mass_std_g", "true_mass_g", "length_m",
                                                           "length_std_m", "true_length_m")},
                      "live": {k: c[k] for k in ("status", "theta_hat_deg", "two_sigma_deg", "truth_deg")},
                      "nis": c["nis"], "latency_ms": c["latency_ms"], "wall_time_s": rec["wall_time_s"]},
                     indent=1))


if __name__ == "__main__":
    main()
