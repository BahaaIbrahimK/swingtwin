"""Fly a decided route (the return arrow): upload it, take off, start it, hold, land, log, save.

The same script flies the SwingSim virtual Crazyflie (``sim://``) or the real drone
(``radio://``, cflib 0.1.34 in .venv). The flight code uses only the cflib 0.1.34 API:

    mem = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)[0]
    mem.trajectory = [Poly4D(duration, Poly4D.Poly(x), Poly4D.Poly(y), Poly4D.Poly(z),
                             Poly4D.Poly(yaw)), ...]
    mem.write_data_sync()                                 # 132 B per piece, <= 31 pieces (4096 B)
    cf.high_level_commander.define_trajectory(id, 0, n_pieces)
    cf.high_level_commander.start_trajectory(id, 1.0, relative_position=False)

The route comes from a flight plan written by the decision layer (``Decision.flight_plan()``,
format ``swingtwin.flight_plan/1``): the decision record plus the route's Poly4D pieces, so the
radio side needs nothing but cflib. A plan whose decision is NO-GO is refused.

Sequence: upload + define on the ground (the upload is ~170 radio packets), arm, take off to the
route's start height, go to the start, hover ``--hover`` s, start the trajectory (absolute
coordinates), hold ``--hold`` s at the goal, land slowly (max(3 s, 4 s per metre)), stop. The
four log blocks are recorded at 100 Hz and the flight is saved like ``fly_hover_goto_land.py``;
on ``sim://`` the hidden truth (swing angle, payload position) is saved as well.

Examples (repository root):
    .venv/Scripts/python experiments/decision_closed_loop.py           # writes a GO flight plan
    .venv/Scripts/python experiments/flight_scripts/fly_route.py --uri sim://cf21bl \
        --plan docs/decision/flight_plan_example.json --payload-mass 0.0065 --cable-length 0.3
    python experiments/flight_scripts/fly_route.py --uri radio://0/80/2M/E7E7E7E7E7 \
        --plan flight_plan.json --out data/raw/route_001
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fly_hover_goto_land import BLOCKS, Logbook, save  # noqa: E402  (same folder)

MAX_PIECES = 31  # 4096-byte trajectory memory / 132 bytes per Poly4D piece
POLY4D_BYTES = 132
TRAJECTORY_ID = 1


def connect(uri: str, realtime: bool = False):
    """(SyncCrazyflie, LogConfig, sleep, MemoryElement, Poly4D) for the URI's back end."""
    if uri.startswith("sim://"):
        from twin_core.sim.cflib_facade import MemoryElement, Poly4D, open_sim_link

        return (*open_sim_link(uri, realtime=realtime), MemoryElement, Poly4D)
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.mem import MemoryElement, Poly4D
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    cflib.crtp.init_drivers()
    return SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache")), LogConfig, time.sleep, \
        MemoryElement, Poly4D


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    if plan.get("format") != "swingtwin.flight_plan/1":
        raise ValueError(f"{path}: not a swingtwin.flight_plan/1 file")
    if not plan["decision"].get("go"):
        raise SystemExit("refused: the decision for this payload is NO-GO: "
                         + "; ".join(plan["decision"].get("reasons", [])))
    pieces = plan["pieces"]
    if not 1 <= len(pieces) <= MAX_PIECES or len(pieces) * POLY4D_BYTES > 4096:
        raise ValueError(f"{len(pieces)} pieces do not fit the 4096-byte trajectory memory")
    return plan


def upload(cf, MemoryElement, Poly4D, plan: dict, book: Logbook) -> int:
    mem = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)[0]
    mem.trajectory = [Poly4D(p["duration"], Poly4D.Poly(p["x"]), Poly4D.Poly(p["y"]),
                             Poly4D.Poly(p["z"]), Poly4D.Poly(p["yaw"])) for p in plan["pieces"]]
    book.command("upload_trajectory", n_pieces=len(mem.trajectory),
                 bytes=len(mem.trajectory) * POLY4D_BYTES)
    if not mem.write_data_sync():
        raise RuntimeError("trajectory upload failed (memory write refused)")
    cf.high_level_commander.define_trajectory(TRAJECTORY_ID, 0, len(mem.trajectory))
    book.command("define_trajectory", trajectory_id=TRAJECTORY_ID, offset=0,
                 n_pieces=len(mem.trajectory))
    return len(mem.trajectory)


def fly(scf, LogConfig, sleep, MemoryElement, Poly4D, plan: dict, book: Logbook,
        hover_s: float = 8.0, hold_s: float = 6.0) -> None:
    cf = scf.cf
    route = plan["decision"]["route"]
    start, total = route["start"], route["total_duration_s"]
    configs = []
    for name, variables in BLOCKS.items():
        lc = LogConfig(name=name, period_in_ms=10)
        for var, ctype in variables:
            lc.add_variable(var, ctype)
        cf.log.add_config(lc)
        lc.data_received_cb.add_callback(book.callback(name))
        lc.start()
        configs.append(lc)
    hlc = cf.high_level_commander
    land_s = max(3.0, 4.0 * start[2])
    try:
        cf.param.set_value("stabilizer.controller", 1)  # PID, the controller the twin replicates
        upload(cf, MemoryElement, Poly4D, plan, book)  # on the ground, before arming
        sleep(0.5)
        book.command("arm")
        cf.supervisor.send_arming_request(True)
        sleep(1.0)
        book.command("takeoff", height=start[2], duration_s=2.5)
        hlc.takeoff(start[2], 2.5)
        sleep(3.5)
        book.command("go_to", x=start[0], y=start[1], z=start[2], yaw=0.0, duration_s=2.0)
        hlc.go_to(start[0], start[1], start[2], 0.0, 2.0)
        sleep(2.0 + hover_s)  # let the take-off and the swing settle before the route
        book.command("start_trajectory", trajectory_id=TRAJECTORY_ID, time_scale=1.0,
                     relative_position=False)
        hlc.start_trajectory(TRAJECTORY_ID, 1.0, relative_position=False)
        sleep(total + hold_s)
        book.command("land", height=0.0, duration_s=land_s)
        hlc.land(0.0, land_s)
        sleep(land_s + 1.0)
    except KeyboardInterrupt:
        book.command("land", height=0.0, duration_s=land_s, reason="interrupted")
        hlc.land(0.0, land_s)
        sleep(land_s + 1.0)
    finally:
        book.command("stop")
        hlc.stop()
        sleep(0.5)
        for lc in configs:
            lc.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--uri", default="sim://cf21bl")
    ap.add_argument("--plan", required=True, type=Path, help="swingtwin.flight_plan/1 JSON")
    ap.add_argument("--out", default=None, help="flight folder (default data/sim|raw/<timestamp>)")
    ap.add_argument("--hover", type=float, default=8.0, help="hover before the route (s)")
    ap.add_argument("--hold", type=float, default=6.0, help="hold at the goal (s)")
    ap.add_argument("--realtime", action="store_true", help="simulator: pace to the wall clock")
    sim = ap.add_argument_group("simulator only (the hidden truth of sim://)")
    sim.add_argument("--payload-mass", type=float, default=None, help="kg")
    sim.add_argument("--cable-length", type=float, default=None, help="m")
    sim.add_argument("--noise", default="none", help="noise preset (none, assumed_inflight)")
    args = ap.parse_args()

    plan = load_plan(args.plan)
    root = Path(__file__).resolve().parents[2]
    kind = "sim" if args.uri.startswith("sim://") else "raw"
    out = Path(args.out) if args.out else \
        root / "data" / kind / time.strftime("route_flight_%Y%m%d_%H%M%S")
    scf, LogConfig, sleep, MemoryElement, Poly4D = connect(args.uri, args.realtime)
    book = Logbook()
    truth_rows = []
    if kind == "sim":  # bench set-up of the virtual drone (not part of the cflib API)
        from dataclasses import replace

        from twin_core.sensors.models import NOISE_PRESETS

        s = scf.cf.sim
        if args.payload_mass is not None or args.cable_length is not None:
            p = s.config.payload
            s.set_payload(replace(p, mass=args.payload_mass or p.mass,
                                  cable_length=args.cable_length or p.cable_length))
        s.set_noise(NOISE_PRESETS[args.noise])
        s.listeners.append(lambda sim: truth_rows.append(sim.truth_row())
                           if sim.tick % 10 == 0 else None)
    with scf:
        fly(scf, LogConfig, sleep, MemoryElement, Poly4D, plan, book, args.hover, args.hold)
    meta = {"flight_plan": plan, "script_kind": "route"}
    if kind == "sim":
        import pandas as pd

        from twin_core.io_flight import save_flight

        meta.update({"source": "simulation", "uri": args.uri, "script": Path(__file__).name,
                     "protocol_t0_cf_s": 0.0, "commands": book.commands,
                     "protocol": {"name": "route", "commands": book.commands, "windows": {}},
                     "sim_payload": {"mass": scf.cf.sim.config.payload.mass,
                                     "cable_length": scf.cf.sim.config.payload.cable_length},
                     "noise": args.noise})
        logs = {name: pd.DataFrame(rows, columns=["t_cf_ms"] + [v for v, _ in BLOCKS[name]])
                for name, rows in book.rows.items()}
        path = save_flight(out, logs, meta, truth=pd.DataFrame(truth_rows))
    else:
        path = save(book, out, args.uri, meta_extra=meta)
    n = {k: len(v) for k, v in book.rows.items()}
    print(f"flight stored in {path}  (samples per block: {n})")
    started = [c for c in book.commands if c["type"] == "start_trajectory"]
    if kind == "sim" and started and truth_rows:
        import math

        import numpy as np

        t = np.array([r["t"] for r in truth_rows])
        sw = np.degrees(np.arctan(np.hypot(np.tan([r.get("theta_x", 0.0) for r in truth_rows]),
                                           np.tan([r.get("theta_y", 0.0) for r in truth_rows]))))
        t0 = started[0]["t_cf_ms"] / 1000.0
        sel = (t >= t0) & (t <= t0 + plan["decision"]["route"]["total_duration_s"] + 2.0)
        print(f"route started at t = {t0:.2f} s; peak swing during the route + 2 s: "
              f"{float(np.max(sw[sel])) if sel.any() else math.nan:.1f} deg "
              f"(forecast P(> limit) = {plan['decision'].get('p_exceed')})")


if __name__ == "__main__":
    main()
