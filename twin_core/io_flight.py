"""Storage format for one flight, shared by the radio bridge (real) and the simulator.

    <flight_dir>/
        imu.parquet, mot.parquet, att.parquet, kin.parquet   raw log blocks (firmware names/units)
        truth.parquet                                       simulation only: hidden ground truth
        meta.json                                           drone, payload, protocol, options

Ground truth from the lab (scale, ruler, camera) is stored separately and is never read by the
identification code.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pandas as pd

from twin_core.sensors.log_schema import BLOCKS, raw_columns


def _jsonable(obj):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (tuple, set)):
        return list(obj)
    return str(obj)


def save_flight(flight_dir: str | Path, logs: dict[str, pd.DataFrame], meta: dict,
                truth: pd.DataFrame | None = None) -> Path:
    d = Path(flight_dir)
    d.mkdir(parents=True, exist_ok=True)
    for name, df in logs.items():
        if name not in BLOCKS:
            raise KeyError(f"unknown log block '{name}'")
        if list(df.columns) != raw_columns(name):
            raise ValueError(f"block '{name}' does not have the raw log columns")
        df.to_parquet(d / f"{name}.parquet", index=False)
    if truth is not None:
        truth.to_parquet(d / "truth.parquet")
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")
    return d


def load_flight(flight_dir: str | Path, with_truth: bool = False):
    """Return (logs, meta) or (logs, meta, truth). Truth is None for real flights."""
    d = Path(flight_dir)
    logs = {name: pd.read_parquet(d / f"{name}.parquet")
            for name in BLOCKS if (d / f"{name}.parquet").exists()}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if not with_truth:
        return logs, meta
    truth_path = d / "truth.parquet"
    truth = pd.read_parquet(truth_path) if truth_path.exists() else None
    return logs, meta, truth
