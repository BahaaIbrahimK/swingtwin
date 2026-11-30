"""Optical measurement of the bead swing from a lab video (independent of the twin).

The 120 fps clip of a 9 g black bead in front of the white cabinets (lab session 2) shows the
drone and the bead with strong contrast. Each frame is decoded by ffmpeg (grey, full size);
the drone centre is the centroid of the dark pixels (guards, frame, motors) in a box around its
previous position, the bead centre the centroid of the most compact dark blob below the drone.
The image swing angle is atan2(dx, dy) between the two (positive = bead to the right of the
drone in the image). The camera looks across the flight direction, so the image angle is the
swing in the vertical plane through the nudge axis, seen at a slight perspective.

A hand-held phone may roll slowly; ``detrend_s`` removes the running median over that window.

    .venv/Scripts/python experiments/video_swing.py ../Media/video_2026-11-30_01-03-32.mp4 \
        --start 3 --end 43 --fps 60
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "real_flights"


def probe_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    w, h = (int(v) for v in out.split(",")[:2])
    return w, h


def frames(path: Path, start: float, end: float, fps: float):
    """Yield (t, grey image) from ffmpeg, t in seconds of the clip."""
    w, h = probe_size(path)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start}", "-to", f"{end}", "-i", str(path),
           "-vf", f"fps={fps}", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h
    k = 0
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield start + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w)
            k += 1
    finally:
        proc.stdout.close()
        proc.wait()


def dark_centroid(img, cx, cy, hw, hh, thresh):
    h, w = img.shape
    x0, x1 = max(int(cx - hw), 0), min(int(cx + hw), w)
    y0, y1 = max(int(cy - hh), 0), min(int(cy + hh), h)
    win = img[y0:y1, x0:x1]
    ys, xs = np.nonzero(win < thresh)
    if len(xs) < 15:
        return None
    return float(xs.mean() + x0), float(ys.mean() + y0), len(xs)


def find_bead(img, drone, prev, thresh, search=70, min_area=12, max_area=900):
    """Most compact dark blob near the previous bead position (and below the drone)."""
    h, w = img.shape
    px, py = prev
    x0, x1 = max(int(px - search), 0), min(int(px + search), w)
    y0, y1 = max(int(max(py - search, drone[1] + 25)), 0), min(int(py + search), h)
    if y1 <= y0:
        return None
    win = img[y0:y1, x0:x1] < thresh
    lab, n = ndimage.label(win)
    if n == 0:
        return None
    best, best_score = None, -np.inf
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        area = int((lab[sl] == i).sum())
        if not min_area <= area <= max_area:
            continue
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        fill = area / (hh * ww)
        aspect = min(hh, ww) / max(hh, ww)
        cy, cx = ndimage.center_of_mass(lab[sl] == i)
        dist = np.hypot(cx + sl[1].start + x0 - px, cy + sl[0].start + y0 - py)
        score = fill + aspect - dist / search
        if score > best_score:
            best_score, best = score, (cx + sl[1].start + x0, cy + sl[0].start + y0)
    return best


def track(path: Path, start: float, end: float, fps: float, drone0, bead0,
          drone_box=(95, 28), drone_thresh=55, bead_thresh=50) -> pd.DataFrame:
    rows = []
    drone, bead = tuple(drone0), tuple(bead0)
    for t, img in frames(path, start, end, fps):
        d = dark_centroid(img, *drone, *drone_box, drone_thresh)
        if d is not None:  # refine once around the new centroid
            d2 = dark_centroid(img, d[0], d[1], *drone_box, drone_thresh)
            d = d2 or d
        ok_d = d is not None
        if ok_d:
            drone = (d[0], d[1])
        b = find_bead(img, drone, bead, bead_thresh)
        ok_b = b is not None
        if ok_b:
            bead = b
        dx, dy = bead[0] - drone[0], bead[1] - drone[1]
        rows.append({"t_video_s": t, "drone_x": drone[0], "drone_y": drone[1], "bead_x": bead[0],
                     "bead_y": bead[1], "ok": ok_d and ok_b,
                     "angle_deg": float(np.degrees(np.arctan2(dx, dy))),
                     "length_px": float(np.hypot(dx, dy))})
    return pd.DataFrame(rows)


def detrend(df: pd.DataFrame, fps: float, window_s: float) -> pd.Series:
    n = max(int(window_s * fps) | 1, 3)
    return df.angle_deg - df.angle_deg.rolling(n, center=True, min_periods=n // 3).median()


def search_offset(video: pd.DataFrame, t_twin, theta_x_deg, theta_y_deg, offsets,
                  column: str = "angle_deg") -> dict:
    """Clock offset (video t = twin t + offset) and camera view that best explain the video angle.

    For each offset the video angle is regressed on the twin's two reconstructed swing angles,
    a theta_x + b theta_y + c (the camera sees the swing projected on its image plane); the
    offset with the highest correlation wins. Returns the fit, its residual and the view."""
    best = None
    X = np.column_stack([theta_x_deg, theta_y_deg, np.ones_like(theta_x_deg)])
    for off in offsets:
        a = np.interp(np.asarray(t_twin) + off, video.t_video_s, video[column].fillna(0.0))
        coef, *_ = np.linalg.lstsq(X, a, rcond=None)
        fit = X @ coef
        r = float(np.corrcoef(a, fit)[0, 1])
        if best is None or r > best["r"]:
            best = {"r": r, "offset_s": float(off), "a": float(coef[0]), "b": float(coef[1]),
                    "c_deg": float(coef[2]), "rmse_deg": float(np.sqrt(np.mean((a - fit) ** 2))),
                    "video_rms_deg": float(np.std(a)),
                    "view_azimuth_deg": float(np.degrees(np.arctan2(coef[1], coef[0]))),
                    "gain": float(np.hypot(coef[0], coef[1])),
                    "r_theta_x_only": float(np.corrcoef(a, theta_x_deg)[0, 1])}
    return best


def compare_with_twin(video: pd.DataFrame, flight: str, coarse=(0.0, 40.0)) -> dict:
    """Synchronise the video with the twin's reconstruction of ``flight`` (written by
    real_flights.py) by a coarse then a fine offset search."""
    meta = json.loads((REPO / "data" / "raw" / "session_2026-11-29" / flight / "meta.json").read_text())
    rec = pd.read_csv(OUT / f"reconstruction_{flight}.csv", index_col=0)
    t = rec.index.to_numpy() - float(meta["protocol_t0_cf_s"])  # protocol time
    thx, thy = np.degrees(rec.theta_x.to_numpy()), np.degrees(rec.theta_y.to_numpy())
    rough = search_offset(video, t, thx, thy, np.arange(coarse[0], coarse[1], 0.05))
    fine = search_offset(video, t, thx, thy,
                         np.arange(rough["offset_s"] - 0.1, rough["offset_s"] + 0.1, 0.002))
    return {"flight": flight, **fine, "offset_meaning": "video t = protocol t + offset_s"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=3.0)
    ap.add_argument("--end", type=float, default=43.0)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--drone0", default="645,255", help="drone centre (px) in the first frame")
    ap.add_argument("--bead0", default="652,437", help="bead centre (px) in the first frame")
    ap.add_argument("--detrend-s", type=float, default=8.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--flights", default="", help="comma-separated flights to compare with")
    args = ap.parse_args(argv)
    path = Path(args.video)
    df = track(path, args.start, args.end, args.fps,
               [float(v) for v in args.drone0.split(",")], [float(v) for v in args.bead0.split(",")])
    df["angle_detrended_deg"] = detrend(df, args.fps, args.detrend_s)
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or path.stem
    df.to_csv(OUT / f"video_track_{name}.csv", index=False)
    info = {"video": path.name, "start_s": args.start, "end_s": args.end, "fps": args.fps,
            "frames": len(df), "ok_fraction": float(df.ok.mean()),
            "length_px_median": float(df.length_px.median()),
            "angle_rms_deg": float(np.sqrt(np.nanmean(df.angle_detrended_deg ** 2)))}
    if args.flights:
        info["comparisons"] = [compare_with_twin(df, f) for f in args.flights.split(",")]
        info["best"] = max(info["comparisons"], key=lambda c: c["r"])["flight"]
    (OUT / f"video_track_{name}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
