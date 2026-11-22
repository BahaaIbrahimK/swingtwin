"""The telemetry format shared by real flights and simulated flights.

The Crazyflie streams *log blocks*: groups of firmware variables sampled together, each block
at most 26 bytes, each sample stamped with the Crazyflie's own clock (ms since boot). The radio
bridge stores every block as its own table with the firmware variable names and raw units. The
simulator writes exactly the same tables. Everything downstream reads them through ``to_si`` and
``merge_blocks``, so real and simulated data take the same path.

Raw units follow the firmware: acc in g (body frame, gravity included), gyro in deg/s (body),
motor speed in mechanical rpm (65535 = invalid), position in m, quaternion body -> world.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

G_FIRMWARE = 9.81  # m/s^2 per g, as used by the firmware
MAX_BLOCK_BYTES = 26
MAX_BLOCKS = 16
TYPE_SIZE = {"float": 4, "uint32_t": 4, "int32_t": 4, "uint16_t": 2, "int16_t": 2,
             "uint8_t": 1, "int8_t": 1}
TIME_COL = "t_cf_ms"  # Crazyflie clock, ms since boot (unwrapped)
RPM_TO_RAD_S = 2.0 * np.pi / 60.0


@dataclass(frozen=True)
class LogVar:
    name: str  # firmware log variable, e.g. "acc.x"
    ctype: str  # firmware storage type requested in the log block
    raw_unit: str
    si_name: str  # column name after conversion to SI
    si_scale: float  # SI value = raw * si_scale
    invalid: int | None = None  # raw sentinel meaning "no measurement"


BLOCKS: dict[str, tuple[LogVar, ...]] = {
    "imu": (
        LogVar("acc.x", "float", "g", "f_bx", G_FIRMWARE),
        LogVar("acc.y", "float", "g", "f_by", G_FIRMWARE),
        LogVar("acc.z", "float", "g", "f_bz", G_FIRMWARE),
        LogVar("gyro.x", "float", "deg/s", "w_bx", np.pi / 180.0),
        LogVar("gyro.y", "float", "deg/s", "w_by", np.pi / 180.0),
        LogVar("gyro.z", "float", "deg/s", "w_bz", np.pi / 180.0),
    ),
    "mot": (
        LogVar("motor.m1_rpm", "uint16_t", "rpm", "omega_1", RPM_TO_RAD_S, 65535),
        LogVar("motor.m2_rpm", "uint16_t", "rpm", "omega_2", RPM_TO_RAD_S, 65535),
        LogVar("motor.m3_rpm", "uint16_t", "rpm", "omega_3", RPM_TO_RAD_S, 65535),
        LogVar("motor.m4_rpm", "uint16_t", "rpm", "omega_4", RPM_TO_RAD_S, 65535),
        LogVar("pm.vbat", "float", "V", "vbat", 1.0),
    ),
    "att": (
        LogVar("stateEstimate.qx", "float", "-", "qx", 1.0),
        LogVar("stateEstimate.qy", "float", "-", "qy", 1.0),
        LogVar("stateEstimate.qz", "float", "-", "qz", 1.0),
        LogVar("stateEstimate.qw", "float", "-", "qw", 1.0),
    ),
    "kin": (
        LogVar("stateEstimate.x", "float", "m", "x", 1.0),
        LogVar("stateEstimate.y", "float", "m", "y", 1.0),
        LogVar("stateEstimate.z", "float", "m", "z", 1.0),
        LogVar("stateEstimate.vx", "float", "m/s", "vx", 1.0),
        LogVar("stateEstimate.vy", "float", "m/s", "vy", 1.0),
        LogVar("stateEstimate.vz", "float", "m/s", "vz", 1.0),
    ),
}


def block_bytes(block: str) -> int:
    return sum(TYPE_SIZE[v.ctype] for v in BLOCKS[block])


def raw_columns(block: str) -> list[str]:
    return [TIME_COL] + [v.name for v in BLOCKS[block]]


def unwrap_time(t_ms: np.ndarray, bits: int = 32) -> np.ndarray:
    """Remove counter roll-over from Crazyflie timestamps (monotonic int64 ms)."""
    t = np.asarray(t_ms, dtype=np.int64)
    period = 1 << bits
    jumps = np.concatenate([[0], np.cumsum(np.diff(t) < -(period // 2))])
    return t + jumps * period


def to_si(block: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Convert one raw block table to SI columns indexed by time in seconds.

    Sentinel values (e.g. rpm = 65535) become NaN; they are dropped, never averaged.
    """
    missing = set(raw_columns(block)) - set(raw.columns)
    if missing:
        raise KeyError(f"block '{block}' is missing columns {sorted(missing)}")
    out = pd.DataFrame(index=pd.Index(unwrap_time(raw[TIME_COL].to_numpy()) / 1000.0, name="t"))
    for var in BLOCKS[block]:
        col = raw[var.name].to_numpy(dtype=float)
        if var.invalid is not None:
            col = np.where(col == var.invalid, np.nan, col)
        out[var.si_name] = col * var.si_scale
    return out


def merge_blocks(blocks_si: dict[str, pd.DataFrame], rate_hz: float = 100.0,
                 tolerance_s: float = 0.006) -> pd.DataFrame:
    """Put several SI block tables on one uniform time grid.

    Each block is matched to the nearest grid time within ``tolerance_s``; grid points with no
    sample from a block get NaN for that block (a dropped packet stays visible as a gap).
    """
    t0 = max(df.index.min() for df in blocks_si.values())
    t1 = min(df.index.max() for df in blocks_si.values())
    grid = pd.DataFrame(index=pd.Index(np.arange(t0, t1 + 1e-9, 1.0 / rate_hz), name="t"))
    merged = grid
    for df in blocks_si.values():
        merged = pd.merge_asof(merged.reset_index(), df.sort_index().reset_index(), on="t",
                               direction="nearest", tolerance=tolerance_s).set_index("t")
    return merged
