"""Summary of one stored flight: a figure in the flight folder and a row in the session's lab log.

    summary.png   top view of the flight path, height against the commands, rotor speeds,
                  horizontal accelerometer (the swing signature), battery
    LAB_LOG.md    in the session folder (the flight folder's parent): one row per flight with the
                  take-off clock time (to match the camera video), protocol, payload, battery,
                  height, drift and notes

Called automatically by flight_scripts/fly_protocol.py after each flight; can be re-run:
    .venv/Scripts/python experiments/flight_report.py --flight data/raw/session_2026-11-29/hover_101530
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from twin_core.io_flight import load_flight  # noqa: E402

LOG_HEADER = ("| take-off (clock) | flight | protocol | payload (g / m) | battery (V) | "
              "max height (m) | horizontal span (m) | video | note |\n"
              "|---|---|---|---|---|---|---|---|---|\n")


def flight_numbers(logs: dict, meta: dict) -> dict:
    kin, mot = logs["kin"], logs["mot"]
    t0 = kin["t_cf_ms"].iloc[0] if len(kin) else 0
    x, y, z = (kin[f"stateEstimate.{a}"].to_numpy() for a in "xyz")
    vb = mot["pm.vbat"].to_numpy() if "pm.vbat" in mot else np.array([np.nan])
    m = meta.get("measured", {}) or {}
    return {
        "duration_s": float((kin["t_cf_ms"].iloc[-1] - t0) / 1000) if len(kin) else 0.0,
        "z_max": float(np.nanmax(z)) if len(z) else float("nan"),
        "xy_span": float(max(np.nanmax(x) - np.nanmin(x), np.nanmax(y) - np.nanmin(y))) if len(x) else float("nan"),
        "vbat_start": float(vb[:50].mean()) if len(vb) else float("nan"),
        "vbat_end": float(vb[-50:].mean()) if len(vb) else float("nan"),
        "payload_g": m.get("payload_g"), "length_m": m.get("length_m"),
    }


def make_figure(logs: dict, meta: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kin, mot, imu = logs["kin"], logs["mot"], logs["imu"]
    t0 = kin["t_cf_ms"].iloc[0]
    tk = (kin["t_cf_ms"] - t0) / 1000
    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.6])
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(kin["stateEstimate.x"], kin["stateEstimate.y"], color="#eb6834", lw=1)
    ax.plot(kin["stateEstimate.x"].iloc[0], kin["stateEstimate.y"].iloc[0], "go", label="start")
    ax.plot(kin["stateEstimate.x"].iloc[-1], kin["stateEstimate.y"].iloc[-1], "rs", label="end")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Path seen from above")
    ax.legend()
    ax.grid(alpha=0.3)
    cmds = [c for c in meta.get("commands", []) if c.get("type") in ("takeoff", "go_to", "land")]

    def marks(a):
        for c in cmds:
            a.axvline((c["t_cf_ms"] - t0) / 1000, color="0.6", lw=0.7, ls="--")

    a1 = fig.add_subplot(gs[0, 1])
    a1.plot(tk, kin["stateEstimate.z"], color="#2a78d6")
    marks(a1)
    a1.set_ylabel("height z (m)")
    a1.set_title("Height (dashed: commands sent)")
    a1.grid(alpha=0.3)
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    tm = (mot["t_cf_ms"] - t0) / 1000
    for i in range(1, 5):
        a2.plot(tm, mot[f"motor.m{i}_rpm"], lw=0.7, label=f"M{i}")
    marks(a2)
    a2.set_ylabel("rotor speed (rpm)")
    a2.legend(ncol=4, fontsize=8)
    a2.grid(alpha=0.3)
    a3 = fig.add_subplot(gs[2, 1], sharex=a1)
    ti = (imu["t_cf_ms"] - t0) / 1000
    a3.plot(ti, imu["acc.x"], lw=0.6, label="acc.x")
    a3.plot(ti, imu["acc.y"], lw=0.6, label="acc.y")
    marks(a3)
    a3.set_ylabel("acceleration (g)")
    a3.set_xlabel("time from first sample (s)")
    a3.legend(fontsize=8)
    a3.grid(alpha=0.3)
    m = meta.get("measured", {}) or {}
    fig.suptitle(f"{path.parent.name}  |  {meta.get('protocol', {}).get('name', '?')}  |  "
                 f"payload {m.get('payload_g') or 'none'} g / {m.get('length_m') or '-'} m  |  "
                 f"take-off {meta.get('host_takeoff_local', '?')}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def report(flight_dir: str | Path) -> dict:
    d = Path(flight_dir)
    logs, meta = load_flight(d)
    nums = flight_numbers(logs, meta)
    make_figure(logs, meta, d / "summary.png")
    log = d.parent / "LAB_LOG.md"
    if not log.exists():
        log.write_text(f"# Lab log: {d.parent.name}\n\nDrone {meta.get('uri', '?')}\n\n" + LOG_HEADER,
                       encoding="utf-8")
    pl = "none" if not nums["payload_g"] else f"{nums['payload_g']} / {nums['length_m']}"
    row = (f"| {meta.get('host_takeoff_local', '?')} | [{d.name}]({d.name}/summary.png) | "
           f"{meta.get('protocol', {}).get('name', '?')} | {pl} | "
           f"{nums['vbat_start']:.2f} -> {nums['vbat_end']:.2f} | {nums['z_max']:.2f} | "
           f"{nums['xy_span']:.2f} | {meta.get('video') or ''} | {meta.get('note', '')} |\n")
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(row)
    return {"figure": str(d / "summary.png"), "log": str(log), **nums}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flight", required=True)
    r = report(ap.parse_args().flight)
    print(f"summary: {r['figure']}\nlab log: {r['log']}")


if __name__ == "__main__":
    main()
