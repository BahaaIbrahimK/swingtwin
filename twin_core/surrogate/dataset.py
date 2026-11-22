"""Training data for the surrogate: run ``simulate_outcome`` (the shared ground truth) for a list
of cases in a small process pool, with resumable Parquet checkpoints.

A *case* is a dict with ``case_id``, ``shaper``, the input columns of ``domain.input_names`` and
optionally ``settle_s``, ``noise`` (a ``NOISE_PRESETS`` name), ``seed`` and ``direction_rad``
(heading of the move in the x-y plane; the design itself is along +x). Every result row repeats
the case and adds the outcome, the route timing and the wall-clock cost of the simulation.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core.decision.routes import RouteSpec
from twin_core.decision.simulate import LEAD_S, simulate_outcome
from twin_core.models.params import ModelConfig, load_config
from twin_core.sensors.models import NOISE_PRESETS

from .domain import input_names, omega_true, route_from_inputs

DATA_SETTLE_S = 8.0  # hold after the route in the training data (delivery times up to +8 s)
_CONFIG: ModelConfig | None = None


def _init_worker(config_path: str) -> None:
    global _CONFIG
    _CONFIG = load_config(config_path)


def rotate_route(route: RouteSpec, direction_rad: float) -> RouteSpec:
    """The same move turned by ``direction_rad`` about the vertical through its start."""
    if direction_rad == 0.0:
        return route
    c, s = math.cos(direction_rad), math.sin(direction_rad)
    dx, dy = route.goal[0] - route.start[0], route.goal[1] - route.start[1]
    goal = (route.start[0] + c * dx - s * dy, route.start[1] + s * dx + c * dy, route.goal[2])
    return RouteSpec(route.start, goal, route.duration, route.shaper, route.omega_n, route.zeta)


def run_case(case: dict, config: ModelConfig | None = None) -> dict:
    config = config or _CONFIG
    if config is None:
        raise RuntimeError("no model config: pass one or run inside the worker pool")
    shaper = case["shaper"]
    x = [case[n] for n in input_names(shaper)]
    route = rotate_route(route_from_inputs(shaper, x, config.vehicle.mass),
                         float(case.get("direction_rad", 0.0)))
    settle_s = float(case.get("settle_s", DATA_SETTLE_S))
    noise_name = case.get("noise", "none")
    t0 = time.perf_counter()
    out = simulate_outcome(config, route, case["mass_kg"], case["length_m"], case["damping_per_s"],
                           noise=NOISE_PRESETS[noise_name], seed=int(case.get("seed", 0)),
                           settle_s=settle_s)
    wall = time.perf_counter() - t0
    row = dict(case)
    row.update(
        settle_s=settle_s, noise=noise_name,
        peak_swing_deg=out.peak_swing_deg, delivery_time_s=out.delivery_time_s,
        censored=not math.isfinite(out.delivery_time_s),
        min_tension_n=out.min_tension_n, capped_ticks=out.capped_ticks,
        total_duration_s=route.total_duration,
        omega_true=float(omega_true(case["mass_kg"], case["length_m"], config.vehicle.mass)),
        sim_seconds=LEAD_S + route.total_duration + settle_s, wall_s=wall, pid=os.getpid(),
    )
    return row


def _write(rows: list[dict], path: Path) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def generate(cases: list[dict], config_path: str | Path, out_path: str | Path, workers: int = 4,
             checkpoint_every: int = 25, log=print, worker=None) -> pd.DataFrame:
    """Run every case not already in ``out_path`` (resumable) and return all rows.
    ``worker(case)`` defaults to ``run_case``; it may return one row or a list of rows."""
    worker = worker or run_case
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(out_path).to_dict("records") if out_path.exists() else []
    done = {r["case_id"] for r in rows}
    todo = [c for c in cases if c["case_id"] not in done]
    log(f"{out_path.name}: {len(done)} done, {len(todo)} to run on {workers} workers")
    if not todo:
        return pd.DataFrame(rows)
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(config_path),)) as pool:
        futures = [pool.submit(worker, c) for c in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            rows.extend(res if isinstance(res, list) else [res])
            if k % checkpoint_every == 0 or k == len(todo):
                _write(rows, out_path)
                el = time.perf_counter() - t_start
                log(f"  {k}/{len(todo)}  {el / 60:.1f} min elapsed, "
                    f"{el / k:.2f} s per case (wall, {workers} workers)")
    return pd.DataFrame(rows)


def design_cases(shaper: str, X: np.ndarray, prefix: str, **extra) -> list[dict]:
    names = input_names(shaper)
    return [{"case_id": f"{prefix}-{shaper}-{i:04d}", "shaper": shaper,
             **{n: float(v) for n, v in zip(names, x)}, **extra} for i, x in enumerate(X)]
