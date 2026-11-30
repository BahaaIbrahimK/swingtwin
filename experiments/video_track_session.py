"""Camera check of the live twin on the 2026-11-30 flights (the camera is the referee).

The phone stood still on a tripod, looking across the trip direction (x), so the swing in the
trip direction is seen in the image plane. The white bead is small and low-contrast against the
white wall, so tracking uses background subtraction: the background is the per-pixel median of
frames spread over the flight; the drone is the largest moving blob, the bead the moving blob
hanging below it (within the expected string length in pixels).

Per video: drone and bead centres per frame, the camera swing angle
``atan2(bead_x - drone_x, bead_y - drone_y)`` (deg, image plane), saved as CSV; a debug montage of
annotated frames; then synchronisation with the flight log (recording start from the file name ->
laptop clock -> Crazyflie clock via the logged commands, refined by a correlation search of the
camera angle against the live twin's swing estimate) and the comparison: correlation, RMSE,
+-2 sigma coverage.

    .venv/Scripts/python experiments/video_track_session.py --video 20261130_173143.mp4 --flight route_173142
    .venv/Scripts/python experiments/video_track_session.py --all
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
MEDIA = REPO.parent / "Media" / "session_2026-11-30" / "originals"
SESSION = REPO / "data" / "raw" / "session_2026-11-30"
OUT = REPO / "docs" / "lab_loop" / "camera"
ROI = (250, 150, 1300, 600)  # x0, y0, width, height in the 1920x1080 frame (the flight volume; right-edge equipment excluded)
FPS_OUT = 30.0

PAIRS = [  # (video, flight log)
    ("20261130_173143.mp4", "route_173142"), ("20261130_173935.mp4", "route_173936"),
    ("20261130_174224.mp4", "route_174226"), ("20261130_174556.mp4", "route_174558"),
    ("20261130_174719.mp4", "route_174721"), ("20261130_175348.mp4", "route_175348"),
    ("20261130_175522.mp4", "route_175522"), ("20261130_192419.mp4", "hover_192435"),
    ("20261130_193325.mp4", "route_193335"), ("20261130_194331.mp4", "route_194326"),
]


def probe(path: Path) -> tuple[float, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    num, den = d["streams"][0]["r_frame_rate"].split("/")
    return float(num) / float(den), float(d["format"]["duration"])


def frames(path: Path, fps: float = FPS_OUT, start: float = 0.0, duration: float | None = None):
    """Grey ROI frames at ``fps`` (resampled), as uint8 arrays, with their time (s from start)."""
    x0, y0, w, h = ROI
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", f"fps={fps},crop={w}:{h}:{x0}:{y0},format=gray", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    k = 0
    try:
        while True:
            buf = p.stdout.read(w * h)
            if len(buf) < w * h:
                break
            yield start + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w)
            k += 1
    finally:
        p.stdout.close()
        p.wait()


def background(path: Path, t0: float, t1: float, n: int = 41) -> np.ndarray:
    """Per-pixel median of n frames spread over [t0, t1] (the moving drone and bead vanish)."""
    stack = [next(frames(path, start=t)) [1] for t in np.linspace(t0, t1, n)]
    return np.median(np.stack(stack), axis=0).astype(np.int16)


def blobs(diff: np.ndarray, thresh: int):
    lab, n = ndimage.label(diff > thresh)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    size = ndimage.sum(np.ones_like(lab), lab, idx)
    cy, cx = np.array(ndimage.center_of_mass(diff, lab, idx)).T
    return [(float(cx[i]), float(cy[i]), int(size[i])) for i in range(n)]


DRONE_WIDTH_M = 0.12  # apparent width of C1 with guards in the side view (trip 1: ~90 px at ~750 px/m)
DRONE_MAX_Y = 520   # ROI rows searched for the drone (the bead hangs ~140 px below it)


def find_drone(f: np.ndarray, prev, dark: int = 120, win: int = 140):
    """The drone: the largest dark blob wider than tall (black guards), near the previous one."""
    y0 = 0
    sub = f[:DRONE_MAX_Y]
    lab, n = ndimage.label(ndimage.binary_closing(sub < dark, np.ones((7, 7))))  # merge rotor/guard parts
    if n == 0:
        return None
    best = None
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        size = int((lab[sl] == k).sum())
        # the drone with guards: ~60-130 px wide, ~8-45 px tall, a dense blob; door edges are long
        # thin lines (w > 200 or h < 5), door handles are small squares (w ~ h)
        if size < 60 or not (45 <= w <= 200) or not (10 <= h <= 60) or w < 1.8 * h:
            continue
        if size / (w * h) < 0.12:
            continue
        cy, cx = (sl[0].start + sl[0].stop) / 2 + y0, (sl[1].start + sl[1].stop) / 2
        if prev is not None and math.hypot(cx - prev[0], cy - prev[1]) > win:
            continue
        if best is None or size > best[2]:
            best = (cx, cy, size, w)
    return best


def find_bead(f: np.ndarray, drone, L: float, prev, thresh: int = 14):
    """The bead: the strongest local-contrast blob below the drone at about the string length."""
    dx, dy = drone[0], drone[1]
    xa, xb = int(max(0, dx - 0.9 * L)), int(min(f.shape[1], dx + 0.9 * L))
    ya, yb = int(max(0, dy + 0.45 * L)), int(min(f.shape[0], dy + 1.5 * L))
    if xb - xa < 10 or yb - ya < 10:
        return None
    win = f[ya:yb, xa:xb].astype(np.int16)
    contrast = np.abs(win - ndimage.uniform_filter(win, 25))
    contrast = ndimage.uniform_filter(contrast, 3)
    lab, n = ndimage.label(contrast > thresh)
    if n == 0:
        return None
    idx = np.arange(1, n + 1)
    mass = ndimage.sum(contrast, lab, idx)
    cy, cx = np.array(ndimage.center_of_mass(contrast, lab, idx)).T
    objs = ndimage.find_objects(lab)
    cand = []
    for i in range(n):
        sl = objs[i]
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        # the bead (+ its shadow) is a compact blob ~10-40 px; door edges are long thin lines
        if not (5 <= w <= 45 and 6 <= h <= 50) or h > 3.5 * w or w > 3.5 * h:
            continue
        if 0.45 * L < math.hypot(cx[i] + xa - dx, cy[i] + ya - dy) < 1.5 * L:
            cand.append((float(cx[i]) + xa, float(cy[i]) + ya, float(mass[i])))
    if not cand:
        return None
    if prev is not None:
        near = [c for c in cand if math.hypot(c[0] - prev[0], c[1] - prev[1]) < 0.5 * L]
        if near:
            cand = near
    return max(cand, key=lambda c: c[2])


def ncc_match(img: np.ndarray, tpl: np.ndarray, center, radius: int = 120):
    """Normalised cross-correlation of ``tpl`` over a window of ``img`` around ``center``;
    returns (cx, cy, score) of the best match (scipy FFT, no OpenCV needed)."""
    from scipy.signal import fftconvolve
    th, tw = tpl.shape
    x0 = int(max(0, center[0] - radius - tw // 2)); x1 = int(min(img.shape[1], center[0] + radius + tw // 2))
    y0 = int(max(0, center[1] - radius - th // 2)); y1 = int(min(img.shape[0], center[1] + radius + th // 2))
    win = img[y0:y1, x0:x1].astype(np.float64)
    if win.shape[0] <= th or win.shape[1] <= tw:
        return None
    t = tpl.astype(np.float64) - tpl.mean()
    tn = math.sqrt((t * t).sum()) or 1.0
    num = fftconvolve(win, t[::-1, ::-1], mode="valid")
    ones = np.ones_like(t)
    s1 = fftconvolve(win, ones, mode="valid")
    s2 = fftconvolve(win * win, ones, mode="valid")
    var = np.maximum(s2 - s1 * s1 / t.size, 1e-6)
    score = num / (tn * np.sqrt(var))
    j, i = np.unravel_index(np.argmax(score), score.shape)
    return x0 + i + tw / 2, y0 + j + th / 2, float(score[j, i])


def track(path: Path, t0: float, t1: float, px_per_m: float = 750.0, length_m: float = 0.19,
          thresh: int = 14, min_score: float = 0.55) -> pd.DataFrame:
    rows = []
    prev_d = prev_b = None
    tpl = None
    L = length_m * px_per_m
    widths = []  # drone widths at acquisition: the image scale of this video (zoom)
    for t, f in frames(path, start=t0, duration=t1 - t0):
        drone = None
        if tpl is not None and prev_d is not None:  # follow the drone's appearance
            m = ncc_match(f[:DRONE_MAX_Y], tpl, prev_d)
            if m is not None and m[2] >= min_score:
                drone = (m[0], m[1], m[2])
        if drone is None:  # (re)acquire by shape, then take the template from this frame
            found = find_drone(f, None)
            if found is not None:
                cx, cy = int(found[0]), int(found[1])
                widths.append(found[3])
                # string length in pixels from the drone's apparent width (C1 with guards ~0.12 m)
                L = length_m * float(np.median(widths)) / DRONE_WIDTH_M
                hw = int(0.7 * found[3])
                tpl = f[max(0, cy - 22):cy + 22, max(0, cx - hw):cx + hw].copy()
                drone = (found[0], found[1], 1.0)
        if drone is None:
            prev_d = None
            rows.append((t, np.nan, np.nan, np.nan, np.nan, 0))
            continue
        prev_d = drone
        bead = find_bead(f, drone, L, prev_b, thresh)
        prev_b = bead
        rows.append((t, drone[0] + ROI[0], drone[1] + ROI[1],
                     np.nan if bead is None else bead[0] + ROI[0],
                     np.nan if bead is None else bead[1] + ROI[1], drone[2]))
    df = pd.DataFrame(rows, columns=["t_video_s", "drone_x", "drone_y", "bead_x", "bead_y",
                                     "drone_px"])
    df["angle_deg"] = np.degrees(np.arctan2(df.bead_x - df.drone_x, df.bead_y - df.drone_y))
    df["length_px"] = np.hypot(df.bead_x - df.drone_x, df.bead_y - df.drone_y)
    return df


def montage(path: Path, df: pd.DataFrame, out: Path, n: int = 8) -> None:
    """Annotated frames (drone: green box, bead: orange circle) to check the tracker by eye."""
    from PIL import Image, ImageDraw
    ok = df.dropna(subset=["bead_x"])
    pick = ok.iloc[np.linspace(0, len(ok) - 1, n).astype(int)] if len(ok) >= n else ok
    tiles = []
    for _, r in pick.iterrows():
        t, f = next(frames(path, start=float(r.t_video_s)))
        im = Image.fromarray(f).convert("RGB")
        d = ImageDraw.Draw(im)
        dx, dy = r.drone_x - ROI[0], r.drone_y - ROI[1]
        bx, by = r.bead_x - ROI[0], r.bead_y - ROI[1]
        d.rectangle([dx - 30, dy - 15, dx + 30, dy + 15], outline=(0, 160, 60), width=3)
        d.ellipse([bx - 10, by - 10, bx + 10, by + 10], outline=(235, 104, 52), width=3)
        d.line([dx, dy, bx, by], fill=(235, 104, 52), width=2)
        d.text((8, 8), f"t={r.t_video_s:.2f}s  angle {r.angle_deg:+.1f} deg", fill=(0, 0, 0))
        tiles.append(im.resize((im.width // 2, im.height // 2)))
    W, H = tiles[0].size
    sheet = Image.new("RGB", (4 * W, ((len(tiles) + 3) // 4) * H), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % 4) * W, (k // 4) * H))
    sheet.save(out)


# ------------------------------------------------------------------ synchronisation
def video_start_host_s(video: str) -> float:
    """Recording start on the laptop clock (epoch s) from the file name (phone clock, 1 s)."""
    ts = datetime.strptime(Path(video).stem, "%Y%m%d_%H%M%S")
    return ts.timestamp()


def cf_from_host(meta: dict):
    """Crazyflie clock (s) as a function of the laptop clock, from the logged commands."""
    c = [(x["t_host_s"], x["t_cf_ms"] / 1000.0) for x in meta["commands"]
         if "t_host_s" in x and x.get("t_cf_ms", 0) > 0]
    h, f = np.array(c).T
    off = float(np.median(f - h))
    return lambda host: host + off


def compare(cam: pd.DataFrame, flight: str, video: str) -> dict:
    """Synchronise the camera angle with the live twin's estimate and compare them."""
    import sys
    sys.path.insert(0, str(REPO / "experiments"))
    from video_swing import search_offset

    F = SESSION / flight
    meta = json.loads((F / "meta.json").read_text())
    live = pd.read_csv(F / "live_twin.csv", index_col=0) if (F / "live_twin.csv").exists() else None
    to_cf = cf_from_host(meta)
    t_cf0 = to_cf(video_start_host_s(video))  # Crazyflie time of the video's t = 0 (+-1 s)
    res = {"video": video, "flight": flight, "frames": int(len(cam)),
           "bead_found": float(cam.bead_x.notna().mean())}
    if live is None:
        return res
    lv = live[live.status == "tracking"].dropna(subset=["theta_x_deg"])
    t_live = lv.index.to_numpy() - t_cf0  # live estimate times on the (nominal) video clock
    thx, thy, sg = (lv[c].to_numpy() for c in ("theta_x_deg", "theta_y_deg", "sigma_deg"))
    v = cam.dropna(subset=["angle_deg"])
    tv, av = v.t_video_s.to_numpy(), v.angle_deg.to_numpy()

    def at_camera(off, keep=None):
        """The continuous 100 Hz twin estimate at the camera's own valid frames (no gap filling):
        regress the camera angle on (theta_x, theta_y, 1) = the camera's view of the swing."""
        s = (tv >= t_live[0] + off) & (tv <= t_live[-1] + off)
        if keep is not None:
            s &= keep
        X = np.column_stack([np.interp(tv[s] - off, t_live, thx), np.interp(tv[s] - off, t_live, thy),
                             np.ones(int(s.sum()))])
        coef, *_ = np.linalg.lstsq(X, av[s], rcond=None)
        pred = X @ coef
        return s, coef, pred, float(np.corrcoef(av[s], pred)[0, 1])

    # clock: coarse then fine search (the drone-position check gives the same offset)
    coarse = max(np.arange(-3.0, 3.0, 0.02), key=lambda o: at_camera(o)[3])
    off = max(np.arange(coarse - 0.05, coarse + 0.05, 0.002), key=lambda o: at_camera(o)[3])
    s, coef, pred, r_all = at_camera(off)
    # tracker outliers (a door edge or the string picked instead of the bead): > 4 robust sigma
    resid = av[s] - pred
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    keep = np.ones(len(av), bool)
    keep[np.where(s)[0][np.abs(resid - np.median(resid)) > 4 * mad]] = False
    s2, coef2, pred2, r_clean = at_camera(off, keep)
    gain = float(np.hypot(coef2[0], coef2[1]))
    sig = 2 * gain * np.interp(tv[s2] - off, t_live, sg)
    err = av[s2] - pred2
    res.update({"clock_offset_s": float(off), "r_all": r_all, "r": r_clean,
                "outliers_dropped": int(s.sum() - s2.sum()), "n": int(s2.sum()),
                "rmse_deg": float(np.sqrt(np.mean(err ** 2))),
                "camera_rms_deg": float(np.std(av[s2])), "gain": gain,
                "view_azimuth_deg": float(np.degrees(np.arctan2(coef2[1], coef2[0]))),
                "within_2sigma": float(np.mean(np.abs(err) <= sig)),
                "r_theta_x_only": float(np.corrcoef(av[s2], np.interp(tv[s2] - off, t_live, thx))[0, 1])})
    return res


def run(video: str, flight: str, px_per_m: float, length_m: float) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    path = MEDIA / video
    fps, dur = probe(path)
    meta = json.loads((SESSION / flight / "meta.json").read_text())
    # the flight part of the video: from take-off to landing on the laptop clock
    v0 = video_start_host_s(video)
    cmds = meta["commands"]
    t_to = next(c["t_host_s"] for c in cmds if c["type"] == "takeoff") - v0
    t_land = next(c["t_host_s"] for c in reversed(cmds) if c["type"] == "land") - v0
    t0, t1 = max(0.0, t_to + 2.5), min(dur - 0.5, t_land + 0.5)
    df = track(path, t0, t1, px_per_m, length_m)
    stem = Path(video).stem
    df.to_csv(OUT / f"track_{stem}.csv", index=False)
    montage(path, df, OUT / f"check_{stem}.png")
    res = {"fps_native": fps, "duration_s": dur, "tracked_from_s": t0, "tracked_to_s": t1,
           **compare(df, flight, video)}
    (OUT / f"compare_{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--flight")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--px-per-m", type=float, default=750.0)
    ap.add_argument("--length-m", type=float, default=0.19)
    args = ap.parse_args(argv)
    pairs = PAIRS if args.all else [(args.video, args.flight)]
    rows = []
    for video, flight in pairs:
        L = 0.205 if flight in ("hover_192435", "route_193335", "route_194326") else args.length_m
        r = run(video, flight, args.px_per_m, L)
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    if args.all:
        pd.DataFrame(rows).to_csv(OUT / "camera_vs_twin.csv", index=False)


if __name__ == "__main__":
    main()
