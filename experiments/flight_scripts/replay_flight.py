"""Replay a real flight through the live twin and its dashboard, in real time (expo demo).

The logged radio packets of a real flight (``data/raw/session_*/route_*``) are fed, in the order
and at the pace they arrived, to the same live twin (``TripTwin``: Kalman filter, forecast band,
guard) and the same dashboard as in the lab. Nothing is precomputed: the twin re-estimates the
hidden swing packet by packet and the guard re-decides, so its action appears at the same moment
as in the real flight. The flight's own plan (decision, live parameters, forecast band) is read
from the flight record.

    .venv/Scripts/python experiments/flight_scripts/replay_flight.py --flight route_193335
    .venv/Scripts/python experiments/flight_scripts/replay_flight.py --flight route_193335 --loop
    .venv/Scripts/python experiments/flight_scripts/replay_flight.py --flight route_193335 \\
        --speed 0 --png out.png         # no window, as fast as possible, snapshot (tests)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twin_core.estimation.live_swing import rows_in_arrival_order  # noqa: E402
from twin_core.io_flight import load_flight  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SESSION = REPO / "data" / "raw" / "session_2026-11-30"
PLANS = {  # flight -> the plan it flew (the flight records the decision; the plan file has the
    #        live parameters and the forecast band)
    "route_173142": "plan_9g.json", "route_174558": "plan_9g.json", "route_175522": "plan_9g.json",
    "route_173936": "baseline_none_1.75s.json", "route_174721": "baseline_none_1.75s.json",
    "route_174226": "baseline_none_4s.json", "route_175348": "baseline_none_4s.json",
    "route_193335": "plan_demo_4g_loiter.json", "route_194326": "plan_demo2_4g_minusx_1m_loiter8.json",
}


def replay(flight: Path, plan: dict, publish, speed: float = 1.0, sleep=time.sleep,
           clock=time.perf_counter):
    """Feed the flight to a fresh live twin at ``speed`` x real time (0 = no pacing)."""
    from fly_route import live_twin_factory, route_of

    logs, meta = load_flight(flight)
    origin = meta.get("origin") or [0.0, 0.0, 0.0]
    p0 = plan["decision"]["route"]["start"]
    route = route_of(plan, origin[0] - float(p0[0]), origin[1] - float(p0[1]))
    twin = live_twin_factory(plan, publish)(route, origin[2])
    start_cmd = next(c for c in meta["commands"] if c["type"] == "start_trajectory")
    t_start = start_cmd["t_cf_ms"] / 1000.0
    hover_cmd = next((c for c in meta["commands"] if c["type"] == "takeoff"), None)
    t_hover = (hover_cmd["t_cf_ms"] / 1000.0 + 7.5) if hover_cmd else None
    rows = rows_in_arrival_order(logs, blocks=("imu", "att", "kin"))
    t0_cf, t0_wall = rows[0][1][0] / 1000.0, clock()
    started = hovering = False
    for block, row in rows:
        t = row[0] / 1000.0
        if speed > 0:
            ahead = (t - t0_cf) / speed - (clock() - t0_wall)
            if ahead > 0.002:
                sleep(ahead)
        if not hovering and t_hover is not None and t >= t_hover:
            twin.mark_hover(t)
            hovering = True
        if not started and t >= t_start:
            twin.start_trip(t_start)
            started = True
        twin.on_row(block, row)
    return twin


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--flight", required=True, help="flight folder name or path")
    ap.add_argument("--plan", default=None, help="plan JSON (default: the one the flight flew)")
    ap.add_argument("--speed", type=float, default=1.0, help="x real time (0: no pacing)")
    ap.add_argument("--loop", action="store_true", help="replay again and again (expo stall)")
    ap.add_argument("--png", default=None, help="no window: save the final dashboard here")
    args = ap.parse_args(argv)
    flight = Path(args.flight) if Path(args.flight).exists() else SESSION / args.flight
    if not flight.exists() and (REPO / "data" / "sample" / args.flight).exists():
        flight = REPO / "data" / "sample" / args.flight          # the sample shipped with the repository
    beside = flight.parent / PLANS.get(flight.name, "")
    plan_path = Path(args.plan) if args.plan else (beside if beside.is_file() else SESSION / PLANS[flight.name])
    plan = json.loads(plan_path.read_text())
    if args.png:
        msgs = []
        twin = replay(flight, plan, msgs.append, args.speed)
        from live_dashboard import render_png
        render_png(msgs, args.png)
        g = twin.guard.fired
        print(f"replayed {flight.name}: {len(msgs)} dashboard messages; guard "
              f"{'acted at ' + format(g['t'], '.2f') + ' s' if g else 'did not act'}; saved {args.png}")
        return
    from live_dashboard import Dashboard
    while True:
        dash = Dashboard(f"SwingTwin live replay: {flight.name}")
        try:
            replay(flight, plan, dash.put, args.speed)
            time.sleep(4.0)
        finally:
            dash.close()
        if not args.loop:
            break


if __name__ == "__main__":
    main()
