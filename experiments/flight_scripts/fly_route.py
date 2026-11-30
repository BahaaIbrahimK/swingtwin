"""Fly the twin's decided route (the return arrow) on the simulator or on the real drone, with the
live twin, the swing guard and the dashboard (GOALS.md, steps 5-6).

The route comes from a flight plan (format ``swingtwin.flight_plan/1``) written by the decision
layer: a one-way move or the laboratory round trip (out to B, hold, back). A NO-GO plan is
refused. The plan is written around the take-off spot (start = (0, 0, height)); this script
moves it to wherever the drone actually stands, like ``fly_protocol.py``:

  1. log the four blocks at 100 Hz (rpm.m1 alias on the lab firmware), check the position
     estimate (steady, plausible) and take the take-off spot and the box height from it;
  2. shift the route to the take-off spot, check that it stays inside the safety zone, build the
     Poly4D pieces and upload them on the ground (cflib ``TrajectoryMemory``);
  3. supervisor check, arm, take off to the route height, settle (15 s), the live twin measures
     the ambient swing in the hover;
  4. start the uploaded trajectory; the live twin tracks the swing from the telemetry, compares
     it with its pre-flight forecast on the dashboard and, if |theta_hat| + 2 sigma exceeds the
     limit during a leg, the guard flies the rest of the trip slowly (HL go_to, the twin's action);
  5. hold, land on the take-off box, save the flight, the live twin's record and a dashboard
     snapshot.

Safety (from fly_protocol): the position estimate is watched every 50 ms (jump > 0.25 m, more
than 1.2 m from the take-off spot or 0.8 m above the target: motors cut), and a stop window
(LAND / EMERGENCY STOP, Space) runs during real flights. Ctrl-C lands.

    .venv/Scripts/python experiments/lab_loop.py prepare ...          # writes the flight plan
    .venv/Scripts/python experiments/flight_scripts/fly_route.py --plan plan.json \\
        --uri radio://0/80/2M/E7E7E7E703 --dashboard
    .venv/Scripts/python experiments/flight_scripts/fly_route.py --plan plan.json \\
        --uri sim://cf21bl --sim-payload 9,0.19 --sim-vehicle c1 --sim-noise measured_c1 \\
        --sim-wake 2.5 --realtime --dashboard                         # rehearsal
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fly_hover_goto_land import Logbook, land_duration, save  # noqa: E402
from fly_protocol import (SETTLE_S, TAKEOFF_S, PreflightRefused, SafetyStop,  # noqa: E402
                          StopPanel, _kin_xyz, check_supervisor, make_guarded_sleep,
                          reset_estimator_and_wait, scf_is_sim, start_logging, start_position)

from twin_core.decision.routes import RoundTripSpec, RouteSpec  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MAX_PIECES = 31  # 4096-byte trajectory memory / 132 bytes per Poly4D piece
POLY4D_BYTES = 132
TRAJECTORY_ID = 1
HOLD_AFTER_S = 4.0
SAFE_XY_M = 1.2  # as fly_protocol (the guarded sleep cuts the motors beyond it)
MIN_CLEARANCE_M = 0.3  # the route stays this far above the take-off box


# ------------------------------------------------------------------ the plan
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


def route_of(plan: dict, dx: float = 0.0, dy: float = 0.0):
    """The plan's route as a route object, moved by (dx, dy)."""
    r = plan["decision"]["route"]

    def mv(p):
        return (float(p[0]) + dx, float(p[1]) + dy, float(p[2]))

    common = dict(duration=float(r["duration_s"]), shaper=r["shaper"], omega_n=r["omega_n_rad_s"],
                  zeta=float(r["zeta"]), yaw_rad=float(r.get("yaw_rad", 0.0)))
    if r.get("kind", "one_way") == "round_trip":
        return RoundTripSpec(mv(r["start"]), mv(r["via"]), hold_s=float(r["hold_s"]), **common)
    return RouteSpec(mv(r["start"]), mv(r["goal"]), **common)


def check_inside(route, xs: float, ys: float, zs: float, samples: int = 400) -> dict:
    """Refuse a route that would leave the safety zone around the take-off spot or come closer
    than MIN_CLEARANCE_M to the take-off box."""
    worst_xy, low_z, high_z = 0.0, math.inf, -math.inf
    for k in range(samples + 1):
        p, _, _ = route.reference(route.total_duration * k / samples)
        worst_xy = max(worst_xy, math.hypot(p[0] - xs, p[1] - ys))
        low_z, high_z = min(low_z, p[2]), max(high_z, p[2])
    if worst_xy > SAFE_XY_M - 0.1:
        raise ValueError(f"the route goes {worst_xy:.2f} m from the take-off spot "
                         f"(limit {SAFE_XY_M - 0.1:.1f} m)")
    if low_z < zs + MIN_CLEARANCE_M:
        raise ValueError(f"the route comes down to {low_z:.2f} m, less than {MIN_CLEARANCE_M} m "
                         f"above the take-off surface ({zs:.2f} m)")
    if high_z > 2.2:
        raise ValueError(f"the route climbs to {high_z:.2f} m (limit 2.2 m, below the high anchors)")
    return {"max_xy_m": worst_xy, "min_z_m": low_z, "max_z_m": high_z}


def upload(cf, MemoryElement, Poly4D, pieces, book: Logbook) -> int:
    mem = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)[0]
    mem.trajectory = [Poly4D(p.duration, Poly4D.Poly(list(p.x)), Poly4D.Poly(list(p.y)),
                             Poly4D.Poly(list(p.z)), Poly4D.Poly(list(p.yaw))) for p in pieces]
    book.command("upload_trajectory", n_pieces=len(mem.trajectory),
                 bytes=len(mem.trajectory) * POLY4D_BYTES)
    if not mem.write_data_sync():
        raise RuntimeError("trajectory upload failed (memory write refused)")
    cf.high_level_commander.define_trajectory(TRAJECTORY_ID, 0, len(mem.trajectory))
    book.command("define_trajectory", trajectory_id=TRAJECTORY_ID, offset=0,
                 n_pieces=len(mem.trajectory))
    return len(mem.trajectory)


# ------------------------------------------------------------------ the flight
def fly(scf, LogConfig, sleep, MemoryElement, Poly4D, plan: dict, book: Logbook,
        settle_s: float = SETTLE_S, hold_after_s: float = HOLD_AFTER_S,
        panel: "StopPanel | None" = None, twin_factory=None) -> dict:
    """Fly the plan; returns what happened (origin, trip start, guard action, route).

    ``twin_factory(route, floor_z)`` builds the live twin (``TripTwin``) for the route in the
    drone's coordinates; it is fed every log row and may ask for a slow-down."""
    cf = scf.cf
    configs = start_logging(cf, LogConfig, book)
    hlc = cf.high_level_commander
    info = {"origin": None, "trip_t0_cf_s": math.nan, "guard_action": None}
    plain_sleep = sleep
    twin = None
    zs = 0.0
    z0 = float(plan["decision"]["route"]["start"][2])

    def raw_sleep(seconds: float) -> None:  # landing and clean-up: only EMERGENCY STOP interrupts
        left = seconds
        while left > 1e-9:
            dt = min(0.05, left)
            plain_sleep(dt)
            left -= dt
            if panel is not None and panel.emergency.is_set():
                cf.supervisor.send_emergency_stop()
                book.command("safety_stop", reason="operator: EMERGENCY STOP button (landing)")
                panel.emergency.clear()

    try:
        try:
            book.command("controller", value=str(cf.param.get_value("stabilizer.controller")))
        except Exception:  # noqa: BLE001
            pass
        sleep(0.5)
        if reset_estimator_and_wait(cf, book, sleep):
            book.command("estimate_checked", reset=False)
        xs, ys = start_position(book)
        pts = _kin_xyz(book, 50)
        zs = max(0.0, sum(p[2] for p in pts) / len(pts)) if pts and not scf_is_sim(cf) else 0.0
        book.command("origin", x=xs, y=ys, z=zs)
        info["origin"] = (xs, ys, zs)
        p0 = plan["decision"]["route"]["start"]
        route = route_of(plan, xs - float(p0[0]), ys - float(p0[1]))
        info["route"] = route
        info["inside"] = check_inside(route, xs, ys, zs)
        pieces = route.poly4d_pieces()
        if twin_factory is not None:
            twin = twin_factory(route, zs)
            book.listeners.append(twin.on_row)
        guarded = make_guarded_sleep(cf, book, sleep, xs, ys, z0, panel)
        upload(cf, MemoryElement, Poly4D, pieces, book)  # on the ground, before arming
        if panel is not None:
            panel.status(f"FLYING the decided route from ({xs:.2f}, {ys:.2f})")
        check_supervisor(cf, book, need_armed=False)
        book.command("arm")
        cf.supervisor.send_arming_request(True)
        guarded(1.0)
        check_supervisor(cf, book, need_armed=True)
        book.command("takeoff", height=z0, duration_s=TAKEOFF_S)
        hlc.takeoff(z0, TAKEOFF_S)
        guarded(TAKEOFF_S + min(5.0, settle_s / 2))
        if twin is not None:
            twin.mark_hover(book.last_ts / 1000.0)
        guarded(settle_s - min(5.0, settle_s / 2))
        t0 = book.last_ts / 1000.0
        info["trip_t0_cf_s"] = t0
        book.command("start_trajectory", trajectory_id=TRAJECTORY_ID, time_scale=1.0,
                     relative_position=False)
        hlc.start_trajectory(TRAJECTORY_ID, 1.0, relative_position=False)
        if twin is not None:
            twin.start_trip(t0)
        elapsed = 0.0
        action = None
        while elapsed < route.total_duration - 1e-9:
            step = min(0.05, route.total_duration - elapsed)
            guarded(step)
            elapsed += step
            if twin is not None:
                action = twin.take_action()
                if action is not None:
                    break
        if action is not None:  # the twin's in-flight return arrow: fly the rest slowly
            info["guard_action"] = _slow_rest(hlc, book, guarded, twin, route, action)
        guarded(hold_after_s)
        T = land_duration(z0 - zs)
        book.command("land", height=zs, duration_s=T)
        hlc.land(zs, T)
        guarded(T + 1.0)
    except SafetyStop as e:
        print(f"\n!!! SAFETY STOP: {e}. Motors cut. The flight data are saved.\n", flush=True)
        info["safety_stop"] = str(e)
    except PreflightRefused as e:
        cf.supervisor.send_arming_request(False)
        print(f"\n!!! NOT FLOWN: {e}.\n", flush=True)
        info["refused"] = str(e)
    except KeyboardInterrupt:
        T = land_duration(z0 - zs)
        book.command("land", height=zs, duration_s=T, reason="interrupted")
        hlc.land(zs, T)
        raw_sleep(T + 1.0)
        info["interrupted"] = True
    finally:
        book.command("stop")
        hlc.stop()
        raw_sleep(0.5)
        for lc in configs:
            lc.stop()
        if twin is not None and twin.on_row in book.listeners:
            book.listeners.remove(twin.on_row)
    info["twin"] = twin
    return info


def _slow_rest(hlc, book, guarded, twin, route, action) -> dict:
    """The guard fired during a leg: replace the rest of the uploaded trip by slow go_to moves
    (to the end of the current leg, the hold at B, then back), as SwingSim's guard re-plans a move
    to its own target with a longer duration."""
    g = twin.guard
    first = g.slow_duration(action["remaining_leg_s"])
    legs = getattr(route, "legs", None)
    if action["phase"] == "out":
        target = route.via if legs is not None else route.goal
    else:
        target = route.start
    book.command("go_to", x=target[0], y=target[1], z=target[2], yaw=route.yaw_rad,
                 duration_s=first, source="twin", reason="swing_guard", note=action)
    hlc.go_to(target[0], target[1], target[2], route.yaw_rad, first)
    guarded(first)
    done = {"action": "slow", **action, "first_duration_s": first}
    if legs is not None and action["phase"] == "out":
        guarded(route.hold_s)
        back = g.slow_duration(legs[1].total_duration)
        s = route.start
        book.command("go_to", x=s[0], y=s[1], z=s[2], yaw=route.yaw_rad, duration_s=back,
                     source="twin", reason="swing_guard_return")
        hlc.go_to(s[0], s[1], s[2], route.yaw_rad, back)
        guarded(back)
        done["back_duration_s"] = back
    return done


# ------------------------------------------------------------------ live twin from the plan
def live_twin_factory(plan: dict, publish=None, guard_enabled: bool = True):
    """``twin_factory`` for ``fly`` from the plan's ``live`` section (written by lab_loop.py):
    the identified live parameters, the swing limit and the pre-flight forecast band."""
    from twin_core.estimation import LiveParams
    from twin_core.live_trip import ForecastBand, TripGuard, TripTwin, axis_of

    live = plan.get("live")
    if not live:
        return None
    params = LiveParams.from_dict(live["params"])
    band = ForecastBand.from_dict(live["band"]) if live.get("band") else None
    # the guard watches the total swing: its own ceiling when the decision limits the added swing
    limit = float(live.get("guard_limit_deg") or plan["decision"]["settings"]["swing_limit_deg"])

    def factory(route, floor_z):
        twin = TripTwin(params, route, floor_z=floor_z,
                        guard=TripGuard(limit_deg=limit, enabled=guard_enabled), band=band,
                        publish=publish)
        if publish is not None:
            from twin_core.live_trip import TripTimeline
            tl = TripTimeline.of(route, 0.0)
            _, u = axis_of(route)
            d = plan["decision"]
            best = d.get("best_admissible") or {}
            metric = plan.get("twin", {}).get("swing_metric", "total")
            publish({"type": "setup", "limit_deg": limit, "axis_u": u.tolist(),
                     "limit_label": "Guard ceiling" if metric == "added" else "Limit",
                     "band": None if band is None else band.to_dict(),
                     "timeline": {"out_end": tl.out_end, "back_start": tl.back_start,
                                  "end": tl.end},
                     "subtitle": subtitle(d),
                     "decision": decision_card(d, best, live, metric)})
        return twin

    return factory


SHAPER_NAMES = {"none": "Plain", "zv": "ZV-shaped", "zvd": "ZVD-shaped"}


def subtitle(d: dict) -> str:
    r, b = d["route"], d.get("belief", {})
    far = r.get("via") or r["goal"]
    task = (f"round trip {math.dist(r['start'][:2], far[:2]):.2f} m, hold {r['hold_s']:g} s"
            if r.get("kind") == "round_trip" else
            f"move {math.dist(r['start'][:2], far[:2]):.2f} m")
    return (f"Crazyflie 2.1 Brushless  ·  identified bead {1e3 * b.get('mass', math.nan):.1f} g "
            f"on {b.get('length', math.nan):.3f} m  ·  {task}")


def decision_card(d: dict, best: dict, live: dict, metric: str = "total") -> dict:
    """What the dashboard's Decision card shows: the verdict and (label, value) rows."""
    r, s = d["route"], d["settings"]
    added = "added " if metric == "added" else ""
    rows = [("Route", f"{SHAPER_NAMES.get(r['shaper'], r['shaper'])} legs, {r['duration_s']:g} s"),
            (f"P({added}swing > {s['swing_limit_deg']:g}°)",
             f"{d.get('p_exceed', math.nan):.3f}  (≤ {1 - s['confidence']:.2f})"),
            ("Expected trip time", f"{d.get('expected_delivery_s', math.nan):.1f} s")]
    if best.get("release_swing_p50_deg") is not None:
        rows.append(("Swing at B, median", f"{best['release_swing_p50_deg']:.1f}°"))
    if live.get("wake_q") is not None:
        rows.append(("Rotor-wake forcing q", f"{live['wake_q']:.2f}"))
    rows.append(("Thrust-to-weight", f"{d.get('thrust_to_weight', math.nan):.2f}"))
    return {"go": bool(d.get("go")), "rows": rows}


# ------------------------------------------------------------------ main
def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--uri", default="sim://cf21bl")
    ap.add_argument("--plan", required=True, type=Path, help="swingtwin.flight_plan/1 JSON")
    ap.add_argument("--out", default=None, help="flight folder (default data/sim|raw/...)")
    ap.add_argument("--settle-s", type=float, default=SETTLE_S, help="hover before the trip (s)")
    ap.add_argument("--hold-after", type=float, default=HOLD_AFTER_S, help="hover after it (s)")
    ap.add_argument("--dashboard", action="store_true", help="show the live dashboard")
    ap.add_argument("--no-guard", action="store_true", help="live twin without the swing guard")
    ap.add_argument("--note", default="")
    ap.add_argument("--video", default="", help="camera file name of this flight")
    s = ap.add_argument_group("simulator (sim:// only): the hidden payload and conditions")
    s.add_argument("--sim-payload", default="config", help="config | none | MASS_G,LENGTH_M")
    s.add_argument("--sim-noise", default="measured_c1",
                   choices=("assumed_inflight", "none", "measured_c1"))
    s.add_argument("--sim-vehicle", default="c1", choices=("config", "c1"))
    s.add_argument("--sim-wake", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--realtime", action="store_true", help="pace to the wall clock")
    args = ap.parse_args(argv)

    plan = load_plan(args.plan)
    sim = args.uri.startswith("sim://")
    out = Path(args.out) if args.out else (
        REPO / "data" / "sim" / time.strftime("route_%Y%m%d_%H%M%S") if sim else
        REPO / "data" / "raw" / time.strftime("session_%Y-%m-%d") / time.strftime("route_%H%M%S"))
    meta = {"script": Path(__file__).name, "note": args.note, "video": args.video,
            "flight_plan": plan["decision"], "script_kind": "route"}
    rec = None
    if sim:
        from fly_protocol import sim_link
        scf, LogConfig, sleep, rec, sim_meta = sim_link(
            args.uri, "identify", args.sim_payload, args.sim_noise, args.seed, args.realtime,
            args.sim_vehicle, args.sim_wake)
        meta.update(sim_meta)
        from twin_core.sim.cflib_facade import MemoryElement, Poly4D
    else:
        from fly_hover_goto_land import connect
        scf, LogConfig, sleep = connect(args.uri)
        from cflib.crazyflie.mem import MemoryElement, Poly4D
    messages = []
    dash = None
    if args.dashboard:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from live_dashboard import Dashboard
        dash = Dashboard("SwingTwin  ·  live digital twin")

    def publish(msg):
        messages.append(msg)
        if dash is not None:
            dash.put(msg)

    factory = live_twin_factory(plan, publish, guard_enabled=not args.no_guard)
    book = Logbook()
    meta["host_takeoff_local"] = time.strftime("%H:%M:%S")
    meta["host_takeoff_epoch_s"] = time.time()
    if not sim:
        print(f"\n>>> START ROUTE at {meta['host_takeoff_local']} (laptop clock) -- camera "
              f"rolling?  Ctrl-C lands the drone.\n", flush=True)
    panel = None if sim else StopPanel("SwingTwin: decided route")
    try:
        with scf:
            info = fly(scf, LogConfig, sleep, MemoryElement, Poly4D, plan, book, args.settle_s,
                       args.hold_after, panel, factory)
    finally:
        if panel is not None:
            panel.close()
        if dash is not None:
            dash.close()
    truth = None
    if rec is not None:
        rec.stop()
        truth = rec.truth()
    route = info.get("route")
    t0 = info["trip_t0_cf_s"]
    windows = {}
    if route is not None:
        tl_out = route.legs[0].total_duration if hasattr(route, "legs") else route.total_duration
        windows = {"trip": [[0.0, route.total_duration]], "out": [[0.0, tl_out]]}
        if hasattr(route, "release_window"):
            windows["release"] = [list(route.release_window)]
            windows["back"] = [[route.back_start, route.total_duration]]
    meta.update({"protocol_t0_cf_s": t0 if math.isfinite(t0) else 0.0,
                 "protocol": {"name": "route", "commands": book.commands, "windows": windows},
                 "origin": info.get("origin"), "inside": info.get("inside"),
                 "guard_action": info.get("guard_action"),
                 **{k: info[k] for k in ("safety_stop", "refused", "interrupted") if k in info}})
    path = save(book, out, args.uri, meta, truth)
    twin = info.get("twin")
    if twin is not None:
        twin.frame().to_csv(Path(path) / "live_twin.csv")
        (Path(path) / "live_twin.json").write_text(json.dumps(twin.summary(), indent=1,
                                                              default=float))
        try:
            from live_dashboard import render_png
            render_png(messages, Path(path) / "dashboard.png")
        except Exception as e:  # noqa: BLE001  never lose a flight over a plot
            print(f"(dashboard snapshot failed: {e})")
    n = {k: len(v) for k, v in book.rows.items()}
    print(f"flight stored in {path}  (trip t0 = {t0:.3f} s on the Crazyflie clock; samples per "
          f"block: {n})")
    if info.get("guard_action"):
        print(f"swing guard acted: {info['guard_action']}")
    return Path(path)


if __name__ == "__main__":
    main()
