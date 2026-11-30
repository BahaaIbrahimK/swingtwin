"""The twin of drone C1 in the laboratory: measured values, lab geometry and the in-loop
calibration of the rotor-wake forcing, in one place.

Measured on 2026-11-29 (``data/raw/session_2026-11-29``, ``experiments/real_flights.py``):

* C1 weighs 42 g with battery, guards and Loco deck (the configuration file says 47 g);
* the calibration hover needs 0.943 x the thrust of the nominal rotor curve (``THRUST_SCALE``);
* the sensor noise is the ``measured_c1`` preset (static + hover recordings);
* the bead is buffeted by the rotor wake: a horizontal white force whose intensity
  (``payload_turbulence_q``) is calibrated so that the simulated ambient swing equals the ambient
  swing the twin reconstructs from the identification flight (``calibrate_wake``).

Lab geometry: take-off and landing box with its top at 0.9 m, hover at 1.5 m, the round-trip task
to point B 0.75 m away with a 2 s hold, everything relative to the take-off spot (the room origin
is the centre of the anchor box; the box is wherever the drone stands).
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core.decision.metrics import total_swing_deg
from twin_core.decision.simulate import pivot_damping_from_rate
from twin_core.models.params import ModelConfig, load_config
from twin_core.sensors.models import NOISE_PRESETS, SensorNoise

REPO = Path(__file__).resolve().parents[1]
CONFIG_FILE = REPO / "configs" / "cf21bl_swingtwin.yaml"

VEHICLE_KG = 0.042                      # C1 on the scale (1 g resolution)
THRUST_SCALE = 0.9428508814270399       # calibration_162600: real thrust / nominal rotor curve
NOISE_PRESET = "measured_c1"
HOVER_HEIGHT_M = 1.5
BOX_TOP_M = 0.9
TRIP_DISTANCE_M = 0.75
TRIP_HOLD_S = 2.0
SAFE_XY_M = 1.2                         # fly_protocol's safety zone around the take-off spot

WAKE_GRID = (0.0, 0.5, 1.5, 3.0)        # simulator wake intensities (rad^2/s^3)
WAKE_SEEDS = (21, 22)
WAKE_HOVER_S = 30.0
WAKE_BUILD_UP_S = 6.0                   # swing statistics start after this


def c1_config(thrust_scale: float | None = THRUST_SCALE) -> ModelConfig:
    """The C1 model: weighed mass and, unless ``thrust_scale`` is None, the rotor thrust curve
    scaled to the calibration hover (as the updated model "v2" of the real-flight analysis)."""
    cfg = load_config(CONFIG_FILE).with_vehicle(mass=VEHICLE_KG)
    if thrust_scale is not None:
        cfg = cfg.with_vehicle(thrust_coeffs=tuple(thrust_scale * c
                                                   for c in cfg.vehicle.thrust_coeffs))
    return cfg


def c1_noise() -> SensorNoise:
    return NOISE_PRESETS[NOISE_PRESET]


def with_bead(config: ModelConfig, mass: float, length: float, damping_rate: float) -> ModelConfig:
    """``config`` carrying a bead of ``mass`` (kg) on ``length`` (m) with swing damping rate
    ``damping_rate`` (1/s, converted to the simulator's pivot damping)."""
    return config.with_payload(replace(config.payload, mass=mass, cable_length=length,
                                       pivot_damping=pivot_damping_from_rate(damping_rate, mass,
                                                                             length)))


def trip_points(origin_xy=(0.0, 0.0), distance: float = TRIP_DISTANCE_M, direction=(1.0, 0.0),
                height: float = HOVER_HEIGHT_M):
    """(start, B) of the round trip: start above the take-off spot, B ``distance`` away along
    ``direction`` (normalised), both at ``height``."""
    d = np.asarray(direction, float)
    if np.linalg.norm(d) == 0 or d.shape != (2,):
        raise ValueError("direction must be a non-zero (x, y) vector")
    if not 0.0 < distance <= SAFE_XY_M - 0.2:
        raise ValueError(f"distance must be in (0, {SAFE_XY_M - 0.2:.1f}] m (safety zone)")
    d = d / np.linalg.norm(d)
    x0, y0 = map(float, origin_xy)
    return ((x0, y0, float(height)),
            (x0 + distance * float(d[0]), y0 + distance * float(d[1]), float(height)))


# ------------------------------------------------------------------ ambient swing of a flight
def ambient_windows(meta: dict, tail_s: float = 3.0) -> list[tuple[float, float]]:
    """Protocol-time windows without commanded motion: the mass (hover) window and the last
    ``tail_s`` of each free swing (the move transient has decayed by then)."""
    w = meta["protocol"]["windows"]
    return [tuple(w["mass"][0])] + [(b - tail_s, b) for _, b in w["free_swing"]]


def swing_rms_windows(reconstruction: pd.DataFrame, t0: float, windows) -> float:
    """RMS of the total swing angle (deg) inside protocol-time ``windows`` (``t0`` = protocol
    start on the reconstruction's clock)."""
    t = reconstruction.index.to_numpy() - t0
    sel = np.zeros(len(t), bool)
    for a, b in windows:
        sel |= (t >= a) & (t < b)
    if not sel.any():
        raise ValueError("no reconstruction samples inside the ambient windows")
    return float(np.sqrt(np.mean(total_swing_deg(reconstruction)[sel] ** 2)))


def ambient_swing_rms(reconstruction: pd.DataFrame, meta: dict) -> float:
    """The ambient swing (deg RMS) the twin reconstructs from an identification flight."""
    return swing_rms_windows(reconstruction, float(meta.get("protocol_t0_cf_s", 0.0)),
                             ambient_windows(meta))


# ------------------------------------------------------------------ wake calibration
def _hover_swing_rms(job) -> float:
    """RMS total swing (deg, truth) of a simulated hover with the measured noise and wake q."""
    from twin_core.protocol import FlightProtocol, HoldFor
    from twin_core.sim.simulator import SimOptions
    from twin_core.virtual_lab import run_protocol

    thrust_scale, mass, length, damping, q, seed, hover_s, height = job
    cfg = with_bead(c1_config(thrust_scale), mass, length, damping)
    proto = FlightProtocol("hover", [0.0, 0.0, height], [HoldFor(hover_s, "hover")])
    res = run_protocol(cfg, proto, SimOptions(noise=c1_noise(), seed=seed,
                                              payload_turbulence_q=q))
    sel = res.truth.index.to_numpy() >= WAKE_BUILD_UP_S
    return float(np.sqrt(np.mean(total_swing_deg(res.truth)[sel] ** 2)))


@dataclass(frozen=True)
class WakeCalibration:
    q_in: float                 # simulator wake intensity that reproduces the target
    target_rms_deg: float       # ambient swing reconstructed from the real flight
    var_intercept_deg2: float   # simulated ambient variance = intercept + slope * q
    var_slope_deg2_per_q: float
    grid_q: tuple[float, ...]
    grid_rms_deg: tuple[float, ...]
    saturated: bool             # the target lies below the no-wake level (q_in clipped to 0)

    def to_dict(self) -> dict:
        return asdict(self)


def fit_wake(grid_q, grid_rms_deg, target_rms_deg: float) -> WakeCalibration:
    """Ambient variance is linear in the wake intensity (white forcing of a linear swing mode):
    fit var = a + c q by least squares and solve for the target."""
    qs = np.asarray(grid_q, float)
    var = np.asarray(grid_rms_deg, float) ** 2
    if len(np.unique(qs)) < 2:
        raise ValueError("the wake grid needs at least two different intensities")
    c, a = np.polyfit(qs, var, 1)
    if c <= 0:
        raise ValueError("the simulated swing does not grow with the wake intensity")
    q = (target_rms_deg ** 2 - a) / c
    return WakeCalibration(float(max(q, 0.0)), float(target_rms_deg), float(a), float(c),
                           tuple(map(float, qs)), tuple(map(float, grid_rms_deg)), bool(q < 0))


def calibrate_wake(mass: float, length: float, damping: float, target_rms_deg: float,
                   workers: int = 4, grid=WAKE_GRID, seeds=WAKE_SEEDS,
                   hover_s: float = WAKE_HOVER_S, height: float = HOVER_HEIGHT_M,
                   thrust_scale: float | None = THRUST_SCALE) -> WakeCalibration:
    """The wake intensity for this bead (identified ``mass`` kg, ``length`` m, ``damping`` 1/s)
    that makes the simulated hover swing equal the real ambient swing ``target_rms_deg``."""
    if not math.isfinite(target_rms_deg) or target_rms_deg <= 0:
        raise ValueError("target_rms_deg must be a positive number")
    jobs = [(thrust_scale, mass, length, damping, float(q), int(s), hover_s, height)
            for q in grid for s in seeds]
    if workers <= 1:
        rms = [_hover_swing_rms(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rms = list(pool.map(_hover_swing_rms, jobs))
    return fit_wake([j[4] for j in jobs], rms, target_rms_deg)
