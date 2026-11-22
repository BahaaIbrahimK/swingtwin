"""Validation of the identification chain against hidden truth, in simulation.

One *case* = calibration hover without payload + identification flight with payload, both flown on
the closed-loop model with sensor noise, then ``identify_flight``. The "real" drone used to fly
can differ from the twin's config (e.g. a thrust-curve error), which is how model error is tested.
Repeating cases over seeds gives accuracy and the empirical coverage of the uncertainty intervals.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from twin_core.models.params import load_config
from twin_core.protocol import calibration_protocol, nudge_protocol
from twin_core.sensors.models import SensorNoise
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import meta_for, run_protocol

from .mass import calibrate_thrust
from .pipeline import identify_flight

SCALE_STD_KG = 1e-5  # 0.01 g digital scale


def run_case(config_path, seed: int, noise: SensorNoise, thrust_curve_error: float = 0.0,
             distance: float = 0.25, move_time: float = 1.2) -> dict:
    twin_cfg = load_config(config_path)
    true_cfg = twin_cfg
    if thrust_curve_error:
        coeffs = tuple(c * (1.0 + thrust_curve_error) for c in twin_cfg.vehicle.thrust_coeffs)
        true_cfg = twin_cfg.with_vehicle(thrust_coeffs=coeffs)

    cal_proto = calibration_protocol()
    cal = run_protocol(true_cfg.with_payload(None), cal_proto,
                       SimOptions(noise=noise, seed=10_000 + seed))
    calibration = calibrate_thrust(cal.logs["mot"], cal_proto.windows("mass")[0],
                                   twin_cfg.vehicle, twin_cfg.vehicle.mass, SCALE_STD_KG)

    proto = nudge_protocol(distance, move_time)
    options = SimOptions(noise=noise, seed=seed)
    flight = run_protocol(true_cfg, proto, options)
    meta = meta_for(true_cfg, proto, options, config_path)
    result = identify_flight(flight.logs, meta, twin_cfg, calibration)

    m_true, L_true = true_cfg.payload.mass, true_cfg.payload.cable_length
    lo, hi = result.length_interval()
    m_lo, m_hi = result.mass.interval()
    rec = result.reconstruction
    th_true = np.interp(rec.index, flight.truth.index, flight.truth.theta_x)
    err = rec.theta_x.to_numpy() - th_true
    return {
        "seed": seed,
        "thrust_curve_error": thrust_curve_error,
        "mass_g": 1e3 * result.mass.value,
        "mass_std_g": 1e3 * result.mass.std,
        "mass_error_g": 1e3 * (result.mass.value - m_true),
        "mass_covered_95": bool(m_lo <= m_true <= m_hi),
        "length_m": result.swing.length,
        "length_std_m": result.length_std_total,
        "length_error_pct": 100 * (result.swing.length / L_true - 1),
        "length_covered_95": bool(lo <= L_true <= hi),
        "theta_rms_deg": float(np.degrees(np.sqrt(np.mean(err**2)))),
        "theta_within_2sigma": float(np.mean(np.abs(err) < 2 * rec.theta_x_std.to_numpy())),
        "true_peak_swing_deg": float(np.degrees(np.abs(flight.truth.theta_x).max())),
        "kappa": calibration.kappa,
    }


def _case(args):
    return run_case(*args)


def monte_carlo(config_path, seeds, noise: SensorNoise, thrust_curve_error: float = 0.0,
                workers=None) -> pd.DataFrame:
    jobs = [(str(config_path), int(s), noise, thrust_curve_error) for s in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(_case, jobs)))
