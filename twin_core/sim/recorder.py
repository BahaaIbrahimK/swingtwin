"""Record a ``CrazyflieSim`` session in the flight storage format of ``twin_core.io_flight``.

What is stored is what the radio bridge stores for a real flight, plus the simulation-only truth:
  * one raw table per log block of ``sensors.log_schema`` (firmware variable names and units,
    Crazyflie clock in ms), each block sampled every 10 ms at the same phase offsets as the
    Step 2 ``FlightSimulator``;
  * ``truth.parquet``: hidden quantities at 100 Hz (swing, tension, contact, modes);
  * ``meta.json``: drone, payload, options, the commands with their Crazyflie timestamps.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from twin_core.io_flight import save_flight
from twin_core.sensors.log_schema import BLOCKS, TIME_COL
from twin_core.sim.simulator import LOG_PERIOD_MS, LOG_PHASE_MS


class FlightRecorder:
    def __init__(self, sim, blocks=tuple(BLOCKS), truth: bool = True, name: str = "free_flight"):
        self.sim = sim
        self.name = name
        self.blocks = tuple(blocks)
        self._vars = {b: [v.name for v in BLOCKS[b]] for b in self.blocks}
        self._phase = {b: LOG_PHASE_MS[b] for b in self.blocks}
        self.rows = {b: [] for b in self.blocks}
        self.truth_rows: list[dict] = []
        self.with_truth = truth
        self.start_tick = sim.tick
        self.stop_tick = None
        self._cmd0 = len(sim.command_log)
        self.active = True
        sim.listeners.append(self._on_tick)

    def _on_tick(self, sim) -> None:
        ms = sim.tick
        phase = ms % LOG_PERIOD_MS
        for b in self.blocks:
            if phase == self._phase[b]:
                self.rows[b].append([ms] + [sim.log_value(n) for n in self._vars[b]])
        if phase == 0 and self.with_truth:
            self.truth_rows.append(sim.truth_row())

    def stop(self) -> None:
        if self.active:
            self.sim.listeners.remove(self._on_tick)
            self.stop_tick = self.sim.tick
            self.active = False

    # ------------------------------------------------------------------ outputs
    def logs(self) -> dict[str, pd.DataFrame]:
        return {b: pd.DataFrame(rows, columns=[TIME_COL] + self._vars[b])
                for b, rows in self.rows.items()}

    def truth(self) -> pd.DataFrame:
        return pd.DataFrame(self.truth_rows).set_index("t")

    def commands(self) -> list[dict]:
        return list(self.sim.command_log[self._cmd0:])

    def meta(self, config_file: str | None = None) -> dict:
        sim = self.sim
        cfg = sim.config
        return {
            "source": "swingsim",
            "protocol_t0_cf_s": 0.0,  # the Crazyflie clock is the time base (ms since boot)
            "config_file": config_file,
            "vehicle": asdict(cfg.vehicle),
            "payload": asdict(cfg.payload) if cfg.payload else None,
            "ground": asdict(cfg.ground) if cfg.ground else None,
            "options": asdict(sim.opt),
            "recorded_cf_ms": [self.start_tick, self.stop_tick if self.stop_tick is not None
                               else sim.tick],
            "commands": self.commands(),
            "protocol": {"name": self.name, "commands": self.commands(), "windows": {}},
        }

    def save(self, flight_dir, config_file: str | None = None, windows: dict | None = None) -> Path:
        meta = self.meta(config_file)
        if windows:
            meta["protocol"]["windows"] = windows
        return save_flight(flight_dir, self.logs(), meta,
                           self.truth() if self.with_truth and self.truth_rows else None)
