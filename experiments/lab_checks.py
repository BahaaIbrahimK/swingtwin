"""Laboratory checks before any data are collected: is the drone estimating its position correctly?

Run the steps in order; each prints PASS / FAIL with the reason, and every result is saved in
data/raw/lab_checks/<date>/ so the session is documented.

  scan                     find the Crazyradio and the drones in range (their radio URIs)
  config   --uri URI       Loco deck present, Kalman estimator, Loco mode, rotor-speed logging, battery
  anchors  --uri URI       anchor positions stored in the system, which anchors the drone hears, geometry
  live     --uri URI       print the position estimate 5 times per second (carry the drone by hand)
  point    --uri URI --label A [--truth X Y Z]
                           drone still on a floor mark: estimator reset, then 10 s of estimates;
                           noise, drift and (with --truth) the error against the tape measure
  distance --a A --b B --tape D
                           distance between two recorded points against the tape measure (the scale check)

Typical use (from the repository root, prefix with .venv/Scripts/python):
  experiments/lab_checks.py scan
  experiments/lab_checks.py config  --uri radio://0/80/2M/E7E7E7E7E7
  experiments/lab_checks.py anchors --uri radio://0/80/2M/E7E7E7E7E7
  experiments/lab_checks.py point   --uri radio://0/80/2M/E7E7E7E7E7 --label O --truth 0 0 0
  experiments/lab_checks.py point   --uri radio://0/80/2M/E7E7E7E7E7 --label X1
  experiments/lab_checks.py distance --a O --b X1 --tape 1.000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "raw" / "lab_checks" / date.today().isoformat()

# pass limits (Loco positioning: a few cm of noise, ~10 cm absolute accuracy)
STD_MAX_M = 0.03        # per-axis standard deviation with the drone still
DRIFT_MAX_M = 0.05      # mean of the last 2 s minus the first 2 s
TRUTH_XY_MAX_M = 0.10   # horizontal error against a tape-measured mark
TRUTH_Z_MAX_M = 0.10    # vertical error against a tape-measured mark
DIST_MAX_M = 0.05       # distance between two marks: |estimate - tape| <= max(5 cm, 5 %)
DIST_MAX_FRAC = 0.05


def ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def save(name: str, data) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


# ============================================================================ pure analysis (tested)
def point_stats(xyz: np.ndarray, rate_hz: float, truth=None) -> dict:
    """Noise, drift and error of a still drone's position estimate (rows: samples, cols: x, y, z)."""
    xyz = np.asarray(xyz, float)
    n2 = max(1, int(2 * rate_hz))
    mean = xyz.mean(axis=0)
    std = xyz.std(axis=0)
    drift = xyz[-n2:].mean(axis=0) - xyz[:n2].mean(axis=0)
    out = {"n": len(xyz), "mean": mean.tolist(), "std": std.tolist(), "drift": drift.tolist(),
           "pass_std": bool(np.all(std <= STD_MAX_M)),
           "pass_drift": bool(np.all(np.abs(drift) <= DRIFT_MAX_M))}
    if truth is not None:
        err = mean - np.asarray(truth, float)
        out["truth"] = list(map(float, truth))
        out["error"] = err.tolist()
        out["error_xy"] = float(math.hypot(err[0], err[1]))
        out["pass_truth"] = bool(out["error_xy"] <= TRUTH_XY_MAX_M and abs(err[2]) <= TRUTH_Z_MAX_M)
    return out


def distance_check(a_mean, b_mean, tape_m: float) -> dict:
    est = float(np.linalg.norm(np.asarray(b_mean, float) - np.asarray(a_mean, float)))
    err = est - tape_m
    limit = max(DIST_MAX_M, DIST_MAX_FRAC * tape_m)
    return {"estimated_m": est, "tape_m": tape_m, "error_m": err,
            "error_pct": 100 * err / tape_m if tape_m else float("nan"),
            "limit_m": limit, "pass": bool(abs(err) <= limit)}


def anchor_geometry(anchors: dict) -> dict:
    """Spread of the anchor positions: a good layout spans the flight area in x and y and has
    anchors at clearly different heights (otherwise z is poorly observed)."""
    p = np.array([a["position"] for a in anchors.values() if a["valid"]])
    if len(p) == 0:
        return {"n_valid": 0, "pass": False}
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = hi - lo
    centre = (lo + hi) / 2
    return {"n_valid": len(p), "min": lo.tolist(), "max": hi.tolist(), "span": span.tolist(),
            "centre": centre.tolist(),
            "pass_count": bool(len(p) >= 4),
            "pass_xy": bool(span[0] >= 1.5 and span[1] >= 1.5),
            "pass_z": bool(span[2] >= 0.8),
            "pass": bool(len(p) >= 4 and span[0] >= 1.5 and span[1] >= 1.5 and span[2] >= 0.8)}


# ============================================================================ radio helpers
def init_radio():
    import cflib.crtp
    cflib.crtp.init_drivers()


def connect(uri: str):
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.utils import uri_helper
    init_radio()
    return SyncCrazyflie(uri_helper.uri_from_env(default=uri), cf=Crazyflie(rw_cache=str(REPO / ".cfcache")))


def get_param(cf, name: str):
    try:
        return cf.param.get_value(name)
    except Exception:
        return None


def has_log_var(cf, name: str) -> bool:
    try:
        return cf.log.toc.get_element_by_complete_name(name) is not None
    except Exception:
        return False


def log_block(scf, variables, seconds: float, period_ms: int = 10):
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncLogger import SyncLogger
    lc = LogConfig(name="check", period_in_ms=period_ms)
    for v in variables:
        lc.add_variable(v, "float")
    rows = []
    t_end = time.monotonic() + seconds
    with SyncLogger(scf, lc) as logger:
        for _, data, _ in logger:
            rows.append([data[v] for v in variables])
            if time.monotonic() >= t_end:
                break
    return np.array(rows, float)


def reset_estimator(cf) -> None:
    cf.param.set_value("kalman.resetEstimation", "1")
    time.sleep(0.1)
    cf.param.set_value("kalman.resetEstimation", "0")


# ============================================================================ commands
def cmd_scan(args) -> None:
    import cflib.crtp
    init_radio()
    found = cflib.crtp.scan_interfaces()
    if not found:
        print("FAIL  no Crazyradio or no drone found (radio plugged in? drone switched on? driver installed?)")
        return
    for uri, info in found:
        print(f"found {uri}   {info}")
    print("PASS  use the URI of YOUR drone (the others belong to other drones in the room)")


def cmd_config(args) -> None:
    res = {"uri": args.uri}
    with connect(args.uri) as scf:
        cf = scf.cf
        loco = get_param(cf, "deck.bcLoco") or get_param(cf, "deck.bcDWM1000")
        est = get_param(cf, "stabilizer.estimator")
        mode = get_param(cf, "loco.mode")
        rpm_new = all(has_log_var(cf, f"motor.m{i}_rpm") for i in range(1, 5))
        rpm_old = all(has_log_var(cf, f"rpm.m{i}") for i in range(1, 5))
        rpm = rpm_new or rpm_old
        vbat = float(log_block(scf, ["pm.vbat"], 1.0, period_ms=100)[:, 0].mean())
    modes = {"0": "auto", "1": "TWR", "2": "TDoA2", "3": "TDoA3"}
    res.update(loco_deck=loco, estimator=est, loco_mode=modes.get(str(mode), mode), rpm_logging=rpm, vbat=vbat)
    print(f"{ok(str(loco) == '1')}  Loco deck detected (deck.bcLoco = {loco})")
    print(f"{ok(str(est) == '2')}  Kalman estimator (stabilizer.estimator = {est}; 2 = Kalman)")
    print(f"INFO  Loco mode: {res['loco_mode']} (TWR: one drone; TDoA2/3: many drones at once; either works)")
    name = "motor.m1_rpm..m4_rpm" if rpm_new else "rpm.m1..m4 (older name; the flight scripts log it automatically)"
    print(f"{ok(rpm)}  rotor-speed logging {name if rpm else 'not found'} (needed for the payload mass)")
    print(f"{ok(vbat >= 3.7)}  battery {vbat:.2f} V (start a flight at >= 3.7 V)")
    print(f"saved {save('config.json', res)}")


def cmd_anchors(args) -> None:
    from cflib.crazyflie.mem import MemoryElement
    done = {}
    with connect(args.uri) as scf:
        mems = scf.cf.mem.get_mems(MemoryElement.TYPE_LOCO2)
        if not mems:
            print("FAIL  no Loco memory: is the Loco deck mounted and detected?")
            return
        mem = mems[0]
        for step in ("update_id_list", "update_active_id_list", "update_data"):
            done[step] = False
            getattr(mem, step)(lambda m, s=step: done.__setitem__(s, True))
            t0 = time.monotonic()
            while not done[step] and time.monotonic() - t0 < 10:
                time.sleep(0.05)
            if not done[step]:
                print(f"FAIL  reading the anchors timed out at {step}")
                return
        # the "heard" list changes from moment to moment: sample it for a few seconds
        heard_count, n_reads = {}, 0
        for _ in range(args.reads):
            done["active"] = False
            mem.update_active_id_list(lambda m: done.__setitem__("active", True))
            t0 = time.monotonic()
            while not done["active"] and time.monotonic() - t0 < 5:
                time.sleep(0.05)
            if done["active"]:
                n_reads += 1
                for i in mem.active_anchor_ids:
                    heard_count[int(i)] = heard_count.get(int(i), 0) + 1
            time.sleep(0.4)
        anchors = {int(i): {"position": [float(v) for v in d.position], "valid": bool(d.is_valid),
                            "active": heard_count.get(int(i), 0) > 0,
                            "heard_pct": 100.0 * heard_count.get(int(i), 0) / max(n_reads, 1)}
                   for i, d in mem.anchor_data.items()}
    print(f"anchor   x (m)    y (m)    z (m)   position set   heard (of {args.reads} reads over ~{0.5 * args.reads:.0f} s)")
    for i, a in sorted(anchors.items()):
        x, y, z = a["position"]
        flag = "" if a["heard_pct"] >= 90 else ("   <- weak" if a["heard_pct"] > 0 else "   <- NOT HEARD")
        print(f"  {i:>3}  {x:7.3f}  {y:7.3f}  {z:7.3f}   {'yes' if a['valid'] else 'NO':>12}   {a['heard_pct']:5.0f} %{flag}")
    g = anchor_geometry(anchors)
    n_active = sum(a["active"] for a in anchors.values())
    print(f"{ok(g.get('pass_count', False))}  {g['n_valid']} anchors with a position (need >= 4; 8 is best)")
    print(f"{ok(n_active >= 4)}  {n_active} anchors heard by the drone right now")
    if g["n_valid"]:
        print(f"{ok(g['pass_xy'])}  anchors span {g['span'][0]:.2f} m in x and {g['span'][1]:.2f} m in y (>= 1.5 m)")
        print(f"{ok(g['pass_z'])}  anchors span {g['span'][2]:.2f} m in height (>= 0.8 m; else z is poorly observed)")
        c = g["centre"]
        print(f"INFO  the anchor box runs from x {g['min'][0]:.2f} to {g['max'][0]:.2f}, "
              f"y {g['min'][1]:.2f} to {g['max'][1]:.2f}; its centre is ({c[0]:.2f}, {c[1]:.2f}).")
        print("INFO  the system's origin (0, 0, 0) is where these coordinates are measured from: use `live` "
              "to find it on the floor, and fly near the centre of the box.")
    print(f"saved {save('anchors.json', {'anchors': anchors, 'geometry': g})}")


def cmd_live(args) -> None:
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncLogger import SyncLogger
    with connect(args.uri) as scf:
        lc = LogConfig(name="live", period_in_ms=200)
        for v in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                  "kalman.varPX", "kalman.varPY", "kalman.varPZ"):
            lc.add_variable(v, "float")
        print("Ctrl-C to stop.   x       y       z     (1-sigma of the filter)")
        try:
            with SyncLogger(scf, lc) as logger:
                for _, d, _ in logger:
                    s = [math.sqrt(max(d[f"kalman.varP{a}"], 0.0)) for a in "XYZ"]
                    print(f"  {d['stateEstimate.x']:7.3f} {d['stateEstimate.y']:7.3f} {d['stateEstimate.z']:7.3f}"
                          f"   (+-{s[0]:.3f} {s[1]:.3f} {s[2]:.3f})", flush=True)
        except KeyboardInterrupt:
            pass


def cmd_view(args) -> None:
    """A live picture: the room from above with the anchors, the origin, the marks recorded today and
    the drone (with its trail), and the drone's height on the side. Close the window to stop."""
    from collections import deque

    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from cflib.crazyflie.log import LogConfig

    a_path, p_path = OUT / "anchors.json", OUT / "points.json"
    if not a_path.exists():
        raise SystemExit("run `anchors` first (it stores the anchor positions this view draws)")
    anchors = json.loads(a_path.read_text(encoding="utf-8"))["anchors"]
    marks = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else {}
    trail = deque(maxlen=300)
    latest = {}

    fig, (ax, axz) = plt.subplots(1, 2, figsize=(11, 7.5), gridspec_kw={"width_ratios": [6, 1]})
    fig.canvas.manager.set_window_title("SwingTwin lab view")
    for i, a in anchors.items():
        x, y, z = a["position"]
        high = z > 1.5
        ax.plot(x, y, marker="^" if high else "v", ms=14, color="#c0392b" if high else "#2a78d6", ls="none")
        ax.annotate(f"A{i}\nz={z:.2f}", (x, y), textcoords="offset points", xytext=(10, -4), fontsize=9)
    ax.plot(0, 0, "k+", ms=22, mew=2)
    ax.annotate("origin (0,0)", (0, 0), textcoords="offset points", xytext=(8, 8), fontsize=10)
    ax.annotate("", xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
    ax.annotate("", xy=(0, 1), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
    ax.text(1.05, 0, "+x", va="center", fontsize=11)
    ax.text(0, 1.05, "+y", ha="center", fontsize=11)
    for k, m in marks.items():
        ax.plot(m["mean"][0], m["mean"][1], "s", color="#1baf7a", ms=8)
        ax.annotate(k, (m["mean"][0], m["mean"][1]), textcoords="offset points", xytext=(6, 6), color="#1baf7a")
    (tr,) = ax.plot([], [], "-", color="#eb6834", lw=1, alpha=0.6)
    (dot,) = ax.plot([], [], "o", color="#eb6834", ms=14)
    info = ax.text(0.02, 0.98, "waiting for the drone ...", transform=ax.transAxes, va="top", fontsize=12,
                   family="monospace", bbox=dict(fc="white", ec="0.7"))
    xs = [a["position"][0] for a in anchors.values()]
    ys = [a["position"][1] for a in anchors.values()]
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.9)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Room from above: blue = low anchors, red = high anchors, orange = drone")
    zs = [a["position"][2] for a in anchors.values()]
    axz.set_xlim(-1, 1)
    axz.set_ylim(-0.1, max(zs) + 0.2)
    axz.set_xticks([])
    axz.set_ylabel("height z (m)")
    axz.grid(True, axis="y", alpha=0.3)
    (zbar,) = axz.plot([], [], "o", color="#eb6834", ms=14)
    axz.set_title("height")

    with connect(args.uri) as scf:
        lc = LogConfig(name="view", period_in_ms=50)
        for v in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                  "kalman.varPX", "kalman.varPY", "kalman.varPZ"):
            lc.add_variable(v, "float")

        def on_data(ts, d, conf):
            latest.update(d)
            trail.append((d["stateEstimate.x"], d["stateEstimate.y"]))

        scf.cf.log.add_config(lc)
        lc.data_received_cb.add_callback(on_data)
        lc.start()

        def update(_):
            if not latest:
                return dot, tr, zbar, info
            x, y, z = (latest[f"stateEstimate.{a}"] for a in "xyz")
            s = [math.sqrt(max(latest[f"kalman.varP{a}"], 0.0)) for a in "XYZ"]
            dot.set_data([x], [y])
            tr.set_data([p[0] for p in trail], [p[1] for p in trail])
            zbar.set_data([0], [z])
            info.set_text(f"x = {x:6.3f} m\ny = {y:6.3f} m\nz = {z:6.3f} m\n"
                          f"filter +-{100*max(s):.1f} cm")
            return dot, tr, zbar, info

        anim = FuncAnimation(fig, update, interval=100, blit=False, cache_frame_data=False)
        plt.tight_layout()
        plt.show()
        lc.stop()
        del anim


def cmd_point(args) -> None:
    rate = 100.0
    with connect(args.uri) as scf:
        if args.reset:
            print("estimator reset; keep the drone still ...")
            reset_estimator(scf.cf)
        else:
            print("measuring the running estimate (no reset); keep the drone still ...")
        time.sleep(args.settle)
        xyz = log_block(scf, ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"], args.seconds)
    s = point_stats(xyz, rate, args.truth)
    m, sd, dr = s["mean"], s["std"], s["drift"]
    print(f"point {args.label}: mean ({m[0]:.3f}, {m[1]:.3f}, {m[2]:.3f}) m over {s['n']} samples")
    print(f"{ok(s['pass_std'])}  noise (std) x {100*sd[0]:.1f}  y {100*sd[1]:.1f}  z {100*sd[2]:.1f} cm  (<= {100*STD_MAX_M:.0f} cm)")
    print(f"{ok(s['pass_drift'])}  drift x {100*dr[0]:.1f}  y {100*dr[1]:.1f}  z {100*dr[2]:.1f} cm  (<= {100*DRIFT_MAX_M:.0f} cm)")
    if "error" in s:
        e = s["error"]
        print(f"{ok(s['pass_truth'])}  error vs tape: horizontal {100*s['error_xy']:.1f} cm, vertical {100*e[2]:.1f} cm"
              f"  (<= {100*TRUTH_XY_MAX_M:.0f} / {100*TRUTH_Z_MAX_M:.0f} cm)")
    path = OUT / "points.json"
    pts = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    pts[args.label] = s
    print(f"saved {save('points.json', pts)}")


def cmd_distance(args) -> None:
    path = OUT / "points.json"
    pts = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k in (args.a, args.b):
        if k not in pts:
            raise SystemExit(f"no point '{k}' recorded today: run `point --label {k}` first")
    d = distance_check(pts[args.a]["mean"], pts[args.b]["mean"], args.tape)
    print(f"{ok(d['pass'])}  {args.a} -> {args.b}: estimate {d['estimated_m']:.3f} m, tape {d['tape_m']:.3f} m, "
          f"error {100*d['error_m']:+.1f} cm ({d['error_pct']:+.1f} %; limit {100*d['limit_m']:.0f} cm)")
    path = OUT / "distances.json"
    ds = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    ds[f"{args.a}-{args.b}"] = d
    print(f"saved {save('distances.json', ds)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan")
    for name in ("config", "anchors", "live", "view"):
        sp = sub.add_parser(name)
        sp.add_argument("--uri", required=True)
        if name == "anchors":
            sp.add_argument("--reads", type=int, default=12, help="how often to sample the heard-anchor list")
    p = sub.add_parser("point")
    p.add_argument("--uri", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--truth", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--settle", type=float, default=2.0, help="wait before measuring (s)")
    p.add_argument("--reset", action="store_true", help="restart the estimator first (off by default)")
    d = sub.add_parser("distance")
    d.add_argument("--a", required=True)
    d.add_argument("--b", required=True)
    d.add_argument("--tape", type=float, required=True, help="tape-measured distance (m)")
    args = ap.parse_args()
    {"scan": cmd_scan, "config": cmd_config, "anchors": cmd_anchors, "live": cmd_live, "view": cmd_view,
     "point": cmd_point, "distance": cmd_distance}[args.cmd](args)


if __name__ == "__main__":
    main()
