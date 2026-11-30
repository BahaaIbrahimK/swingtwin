"""Arm, take off, hover, go to a point, hover, land: on the simulator or on the real drone.

The flight code below uses only the cflib API (cflib 0.1.34): ``SyncCrazyflie``, ``LogConfig``,
``cf.supervisor.send_arming_request``, ``cf.high_level_commander.takeoff/go_to/land/stop`` and
``cf.param``. The URI picks the back end:

    sim://cf21bl                 the SwingSim virtual Crazyflie (twin_core.sim.cflib_facade)
    radio://0/80/2M/E7E7E7E7E7   the real Crazyflie through cflib 0.1.34 (installed in .venv)

Examples (repository root):
    .venv/Scripts/python experiments/flight_scripts/fly_hover_goto_land.py --uri sim://cf21bl
    python experiments/flight_scripts/fly_hover_goto_land.py --uri radio://0/80/2M/E7E7E7E7E7 \
        --out data/raw/flight_001

It logs the four blocks of ``twin_core.sensors.log_schema`` at 100 Hz (firmware names, raw units,
Crazyflie ms timestamps) and stores the flight in the ``twin_core.io_flight`` format, or as CSV
plus meta.json when twin_core is not importable (a cflib-only environment), for later conversion.

On the simulator, ``sleep`` advances simulated time (as fast as the CPU allows); on hardware it
is ``time.sleep`` while the drone flies itself. Ctrl-C during the flight lands the drone.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

# The log blocks, literally (same as twin_core.sensors.log_schema.BLOCKS, so the real-drone
# environment needs nothing but cflib). 24 / 12 / 16 / 24 bytes: each fits one log packet.
BLOCKS = {
    "imu": [("acc.x", "float"), ("acc.y", "float"), ("acc.z", "float"),
            ("gyro.x", "float"), ("gyro.y", "float"), ("gyro.z", "float")],
    "mot": [("motor.m1_rpm", "uint16_t"), ("motor.m2_rpm", "uint16_t"),
            ("motor.m3_rpm", "uint16_t"), ("motor.m4_rpm", "uint16_t"), ("pm.vbat", "float")],
    "att": [("stateEstimate.qx", "float"), ("stateEstimate.qy", "float"),
            ("stateEstimate.qz", "float"), ("stateEstimate.qw", "float")],
    "kin": [("stateEstimate.x", "float"), ("stateEstimate.y", "float"),
            ("stateEstimate.z", "float"), ("stateEstimate.vx", "float"),
            ("stateEstimate.vy", "float"), ("stateEstimate.vz", "float")],
}
TIME_COL = "t_cf_ms"


def connect(uri: str, realtime: bool = False):
    """(SyncCrazyflie, LogConfig class, sleep) for the URI's back end."""
    if uri.startswith("sim://"):
        from twin_core.sim.cflib_facade import open_sim_link

        return open_sim_link(uri, realtime=realtime)
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    cflib.crtp.init_drivers()
    return SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache")), LogConfig, time.sleep


class Logbook:
    """Collects the log blocks and the commands sent, with the Crazyflie clock."""

    def __init__(self):
        self.rows = {name: [] for name in BLOCKS}
        self.alias = {}  # stored name -> name logged on this firmware (e.g. motor.m1_rpm -> rpm.m1)
        self.last_ts = 0  # latest Crazyflie timestamp received (24-bit, unwrapped below)
        self.wraps = 0
        self.commands = []
        self.listeners = []  # f(block, row) per received row (row = [t_cf_ms, values...])

    def callback(self, block):
        names = [v for v, _ in BLOCKS[block]]

        def on_data(timestamp, data, logconf):
            if timestamp + self.wraps * (1 << 24) < self.last_ts - (1 << 23):
                self.wraps += 1  # the 24-bit ms counter rolled over
            ts = timestamp + self.wraps * (1 << 24)
            self.last_ts = max(self.last_ts, ts)
            row = [ts] + [data[self.alias.get(n, n)] for n in names]
            self.rows[block].append(row)
            for f in self.listeners:  # e.g. the live twin (radio thread: keep it short)
                f(block, row)

        return on_data

    def command(self, kind: str, **args):
        """The command's Crazyflie time is approximated by the newest log timestamp."""
        self.commands.append({"t_cf_ms": self.last_ts, "t_host_s": time.time(), "type": kind,
                              **args})


def land_duration(height: float) -> float:
    """Landing plan duration, as SwingSim's land: 4 s per metre, at least 3 s. The PID lags the
    land plan and the firmware cuts the motors when the plan ends; with the bead a 2.5 s landing
    from 1 m leaves the drone ~9 cm up at the cut, and the drop can trip the tumble detector
    (CRASHED); at 4 s/m the drop is ~1 cm (WORKLOG Step 5B)."""
    return max(3.0, 4.0 * height)


def fly(scf, LogConfig, sleep, book: Logbook, height=1.0, goal=(0.5, 0.0), hover_s=8.0,
        move_s=2.0):
    cf = scf.cf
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
    try:
        cf.param.set_value("stabilizer.controller", 1)  # PID, the controller the twin replicates
        sleep(0.5)
        book.command("arm")
        cf.supervisor.send_arming_request(True)
        sleep(1.0)
        book.command("takeoff", height=height, duration_s=2.5)
        hlc.takeoff(height, 2.5)
        sleep(2.5 + hover_s)  # hover: >= 6 s after a load change before any analysis window
        book.command("go_to", x=goal[0], y=goal[1], z=height, yaw=0.0, duration_s=move_s)
        hlc.go_to(goal[0], goal[1], height, 0.0, move_s)
        sleep(move_s + hover_s)
        T = land_duration(height)
        book.command("land", height=0.0, duration_s=T)
        hlc.land(0.0, T)
        sleep(T + 1.0)
    except KeyboardInterrupt:
        T = land_duration(height)
        book.command("land", height=0.0, duration_s=T, reason="interrupted")
        hlc.land(0.0, T)
        sleep(T + 1.0)
    finally:
        book.command("stop")
        hlc.stop()
        sleep(0.5)
        for lc in configs:
            lc.stop()


def save(book: Logbook, out: Path, uri: str, meta_extra: dict | None = None,
         truth=None) -> Path:
    """Store the flight (Parquet with twin_core, else CSV); ``truth`` is the simulator's hidden
    state (sim:// only)."""
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": "simulation" if uri.startswith("sim://") else "crazyflie", "uri": uri,
            "script": Path(__file__).name, "protocol_t0_cf_s": 0.0, "commands": book.commands,
            "protocol": {"name": "hover_goto_land", "commands": book.commands, "windows": {}},
            **(meta_extra or {})}
    try:
        import pandas as pd

        from twin_core.io_flight import save_flight
    except ImportError:  # cflib-only environment: plain CSV, converted to Parquet later
        for name, rows in book.rows.items():
            with open(out / f"{name}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow([TIME_COL] + [v for v, _ in BLOCKS[name]])
                w.writerows(rows)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        return out
    logs = {name: pd.DataFrame(rows, columns=[TIME_COL] + [v for v, _ in BLOCKS[name]])
            for name, rows in book.rows.items()}
    return save_flight(out, logs, meta, truth)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--uri", default="sim://cf21bl")
    ap.add_argument("--out", default=None, help="flight folder (default data/sim|raw/<timestamp>)")
    ap.add_argument("--height", type=float, default=1.0)
    ap.add_argument("--goal", type=float, nargs=2, default=(0.5, 0.0), metavar=("X", "Y"))
    ap.add_argument("--hover", type=float, default=8.0, help="hover time after each move (s)")
    ap.add_argument("--realtime", action="store_true", help="simulator: pace to the wall clock")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    kind = "sim" if args.uri.startswith("sim://") else "raw"
    out = Path(args.out) if args.out else \
        root / "data" / kind / time.strftime("script_flight_%Y%m%d_%H%M%S")
    scf, LogConfig, sleep = connect(args.uri, args.realtime)
    book = Logbook()
    with scf:
        fly(scf, LogConfig, sleep, book, args.height, tuple(args.goal), args.hover)
    path = save(book, out, args.uri)
    n = {k: len(v) for k, v in book.rows.items()}
    print(f"flight stored in {path}  (samples per block: {n})")


if __name__ == "__main__":
    main()
