"""Data for the showcase page: the replayed flight, the twin's estimates and the validation results,
all read from the stored experiment outputs (nothing is typed in by hand)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from twin_core.identification.mass import calibrate_thrust
from twin_core.identification.pipeline import identify_flight
from twin_core.identification.validation import SCALE_STD_KG
from twin_core.io_flight import load_flight
from twin_core.models.params import GRAVITY, ModelConfig
from twin_core.sensors.log_schema import to_si

RATE_HZ = 50  # replay rate (the simulation logs at 100 Hz; every second sample is plenty)


def _clean(values, digits=4):
    """Round and turn NaN into None so the result is valid JSON."""
    return [None if (v is None or not math.isfinite(v)) else round(float(v), digits) for v in values]


def build_showcase_data(flight_dir, calibration_dir, monte_carlo_dir, config: ModelConfig) -> dict:
    flight_dir, calibration_dir = Path(flight_dir), Path(calibration_dir)
    logs, meta, truth = load_flight(flight_dir, with_truth=True)
    cal_logs, cal_meta = load_flight(calibration_dir)
    (w0, w1), = cal_meta["protocol"]["windows"]["mass"]
    calibration = calibrate_thrust(cal_logs["mot"], (w0, w1), config.vehicle, config.vehicle.mass,
                                   SCALE_STD_KG)
    result = identify_flight(logs, meta, config, calibration)
    rec = result.reconstruction

    t = np.arange(0.0, truth.index.max() + 1e-9, 1.0 / RATE_HZ)

    def at(series_index, series_values):
        return np.interp(t, series_index, series_values, left=np.nan, right=np.nan)

    imu = to_si("imu", logs["imu"])
    mot = to_si("mot", logs["mot"])
    rpm = mot[["omega_1", "omega_2", "omega_3", "omega_4"]].mean(axis=1) * 60 / (2 * np.pi)
    covered = (t >= rec.index.min()) & (t <= rec.index.max())
    th_hat = np.where(covered, at(rec.index, rec.theta_x), np.nan)
    th_sd = np.where(covered, at(rec.index, rec.theta_x_std), np.nan)

    flight = {
        "t": _clean(t, 3),
        "x": _clean(at(truth.index, truth.x)),
        "z": _clean(at(truth.index, truth.z)),
        "pitch_deg": _clean(np.degrees(at(truth.index, truth.pitch)), 3),
        "setpoint_x": _clean(at(truth.index, truth.setpoint_x)),
        "payload_x": _clean(at(truth.index, truth.payload_x)),
        "payload_z": _clean(at(truth.index, truth.payload_z)),
        "theta_true_deg": _clean(np.degrees(at(truth.index, truth.theta_x)), 3),
        "theta_twin_deg": _clean(np.degrees(th_hat), 3),
        "theta_twin_std_deg": _clean(np.degrees(th_sd), 3),
        "acc_x_g": _clean(at(imu.index, imu.f_bx / GRAVITY), 4),
        "rpm_mean": _clean(at(mot.index, rpm), 0),
        "segments": [{"t0": a, "t1": b, "purpose": p}
                     for p, ws in meta["protocol"]["windows"].items() for a, b in ws],
        "commands": meta["protocol"]["commands"],
        "attach_offset_z": config.vehicle.attach_offset[2],
        "arm_length": 0.05,
    }

    s = result.summary()
    L_true = meta["payload"]["cable_length"]
    m_true = meta["payload"]["mass"]
    err = rec.theta_x.to_numpy() - np.interp(rec.index, truth.index, truth.theta_x)
    f_twin = s["free_support_frequency_hz"]
    identification = {
        "mass_g": s["payload_mass_g"], "mass_std_g": s["payload_mass_std_g"],
        "mass_true_g": 1e3 * m_true,
        "length_m": s["length_m"], "length_95_m": s["length_95_m"], "length_true_m": L_true,
        "theta_rms_error_deg": float(np.degrees(np.sqrt(np.mean(err**2)))),
        "acc_noise_g": s["accelerometer_noise_std_g"],
        "kappa": calibration.kappa,
        "vehicle_mass_g": 1e3 * calibration.vehicle_mass,
        "damping_rel_std": s["swing_damping_std_per_s"] / s["swing_damping_per_s"],
        # why a ruler is not enough: the swing is faster than the textbook pendulum
        "f_ruler_hz": math.sqrt(GRAVITY / L_true) / (2 * math.pi),
        "f_twin_hz": f_twin,
        "length_textbook_from_frequency_m": GRAVITY / (2 * math.pi * f_twin) ** 2,
    }

    mc_dir = Path(monte_carlo_dir)
    cases = pd.read_csv(mc_dir / "cases.csv")
    mc_summary = json.loads((mc_dir / "summary.json").read_text())
    monte_carlo = {
        "summary": mc_summary,
        "mass_error_g": _clean(cases.mass_error_g, 3),
        "length_error_pct": _clean(cases.length_error_pct, 3),
        "theta_rms_deg": _clean(cases.theta_rms_deg, 3),
        "mass_covered": [bool(v) for v in cases.mass_covered_95],
        "length_covered": [bool(v) for v in cases.length_covered_95],
    }

    sweep = pd.read_csv(flight_dir / "design_sweep.csv")
    robust = pd.read_csv(flight_dir / "robust_stats.csv")
    merged = robust.merge(sweep, on=["distance_m", "move_time_s"], how="left")
    chosen = (meta["protocol"]["commands"][2]["x"], meta["protocol"]["commands"][2]["duration_s"])
    design = [{
        "distance_m": float(r.distance_m), "move_time_s": float(r.move_time_s),
        "accel": float(r.peak_cmd_accel), "nominal_swing_deg": float(r.peak_swing_deg),
        "p95_swing_deg": float(r.p_swing), "chosen": bool(
            math.isclose(r.distance_m, chosen[0]) and math.isclose(r.move_time_s, chosen[1])),
    } for r in merged.itertuples()]

    return {"flight": flight, "identification": identification, "monte_carlo": monte_carlo,
            "design": design, "source": {"flight_dir": flight_dir.name,
                                         "noise": meta["options"]["noise"]}}


def render_page(template: str, data: dict, token: str = "__SHOWCASE_DATA__") -> str:
    if template.count(token) != 1:
        raise ValueError(f"template must contain the data token exactly once ({token})")
    return template.replace(token, json.dumps(data, separators=(",", ":")))
