"""Post-processing of the real flights of lab session 2 (2026-11-29, Crazyflie 2.1 Brushless "C1").

Four steps, written to docs/real_flights/ (results_real.json + CSV tables) for the report:

  identify    the twin's identification of every real payload flight against the scale and the
              ruler: mass, effective length, damping, swing excitation (process noise q), hover
              swing level, and the spectrum of the measured body specific force (an
              independent look at the swing frequency).
  turbulence  simulator-only calibration of the bead-turbulence term: hover flights at a grid of
              turbulence intensities give the ambient swing level as a function of q (variance
              linear in q); the intensity that reproduces each real flight's ambient swing
              (hover + the last 3 s of each free swing, from the twin's reconstruction, which
              the camera validates) is that flight's turbulence. Matching the identified
              process noise q instead gives only ~60 % of the real swing amplitude (the linear
              filter's damping estimate absorbs part of the forcing).
  simcompare  the real flights re-flown in the simulator (same protocol, bead, measured C1 sensor
              noise, 3 seeds) and identified by the same pipeline, with three models:
                v1       the model before the lab (nominal rotor thrust curve, no bead turbulence,
                         hanging length),
                v2_hang  updated from the real data: rotor thrust curve scaled by the calibration
                         hover (kappa), bead turbulence calibrated to the ambient swing, hanging
                         length,
                v2_eff   as v2_hang with the identified effective length.
              Compared with the real flights: hover rotor speed, identified q, ambient swing
              level, identified length and damping, spectral peak.
  forecast    held-out forecast test: the belief (m, L, b and q) identified on one flight
              (with the partner's turbulence intensity in v2) forecasts the peak swing of the
              moves of the other flight with the same bead
              (move start to 2 s after the reference stops, as in the decision layer); the real
              peak reconstructed by the twin is placed in the forecast distribution. Done with
              the v1 model (no turbulence) and with the updated v2 model.

    .venv/Scripts/python experiments/real_flights.py all
    .venv/Scripts/python experiments/real_flights.py forecast --samples 100 --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import welch

from twin_core.decision.api import PayloadBelief
from twin_core.decision.forecast import SWING_WINDOW_S, SimulationForecaster
from twin_core.decision.metrics import total_swing_deg
from twin_core.decision.routes import RouteSpec
from twin_core.decision.simulate import pivot_damping_from_rate
from twin_core.identification.mass import calibrate_thrust, estimate_payload_mass
from twin_core.identification.pipeline import identify_flight
from twin_core.identification.swing import prepare_swing_data
from twin_core.identification.validation import SCALE_STD_KG
from twin_core.io_flight import load_flight
from twin_core.models.params import load_config
from twin_core.protocol import FlightProtocol, HoldFor, calibration_protocol, nudge_protocol
from twin_core.sensors.models import NOISE_PRESETS
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import run_protocol

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "cf21bl_swingtwin.yaml"
SESSION = REPO / "data" / "raw" / "session_2026-11-29"
OUT = REPO / "docs" / "real_flights"
G = 9.81

VEHICLE_KG = 0.042  # C1 weighed with battery and Loco deck
CALIBRATION = "calibration_162600"  # battery 1, no payload
HEIGHT_M = 1.5
NOISE = "measured_c1"
SEEDS = (1, 2, 3)
FORECAST_LEAD_S = 6.0  # long enough for the noise- and turbulence-driven swing to be stationary
PSD_GRID = np.round(np.arange(0.2, 4.0001, 0.02), 4)  # Hz, common grid for stored spectra
# flight, bead (g), hanging length (m), nudge distance (m), nudge time (s), held-out partner
FLIGHTS = [
    ("identify_163742", 4.0, 0.18, 0.25, 1.2, "identify_164616"),
    ("identify_164616", 4.0, 0.18, 0.25, 1.2, "identify_163742"),
    ("identify_170358", 9.0, 0.19, 0.25, 1.2, "identify_172024"),
    ("identify_172024", 9.0, 0.19, 0.50, 1.4, "identify_170358"),
]
MASS_ONLY = [("calibration_170006", 9.0)]  # battery-2 hover flown with the 9 g bead attached


# ------------------------------------------------------------------ configuration
def c1_config(kappa: float | None = None):
    """The twin's configuration for C1: weighed mass; with ``kappa`` the rotor thrust curve is
    scaled so that the calibration hover is reproduced (real thrust = kappa x nominal curve)."""
    cfg = load_config(CONFIG).with_vehicle(mass=VEHICLE_KG)
    if kappa is not None:
        cfg = cfg.with_vehicle(thrust_coeffs=tuple(kappa * c for c in cfg.vehicle.thrust_coeffs))
    return cfg


def windows_meta(proto) -> dict:
    """meta['protocol'] of a simulated flight (protocol time = Crazyflie time)."""
    return {"protocol_t0_cf_s": 0.0, "protocol": {"windows": {
        k: [list(w) for w in proto.windows(k)] for k in ("settle", "mass", "nudge", "free_swing")}}}


def mass_window_cf(meta) -> tuple[float, float]:
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    (w0, w1), = meta["protocol"]["windows"]["mass"]
    return w0 + t0, w1 + t0


def mean_rpm(mot: pd.DataFrame, window) -> float:
    """Mean rotor speed over the four motors inside ``window`` (Crazyflie clock, s)."""
    t = mot["t_cf_ms"].to_numpy() / 1e3
    sel = (t >= window[0]) & (t < window[1])
    cols = [c for c in mot.columns if c.endswith("_rpm")]
    v = mot.loc[sel, cols].to_numpy(dtype=float)
    return float(v[(v > 0) & (v < 65535)].mean())


# ------------------------------------------------------------------ spectra and swing level
def acc_spectrum(logs, meta) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD of the measured body specific force (x + y summed) from the mass window to the
    end of the last free swing, on PSD_GRID ((m/s^2)^2/Hz)."""
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    a = meta["protocol"]["windows"]["mass"][0][0]
    b = meta["protocol"]["windows"]["free_swing"][-1][1]
    d = prepare_swing_data(logs, (a + t0, b + t0))
    total = 0.0
    for ax in ("x", "y"):
        y = d.y[ax]
        y = pd.Series(y).interpolate(limit_direction="both").to_numpy()
        f, p = welch(y - y.mean(), fs=1.0 / d.dt, nperseg=512, noverlap=384, nfft=4096)
        total = total + p
    return PSD_GRID, np.interp(PSD_GRID, f, total)


def resonance_fit(f, p, band=(0.4, 3.5)) -> dict:
    """Fit log PSD ~ log(A / ((w0^2 - w^2)^2 + (b w)^2) + floor): peak frequency f0 (Hz) and the
    damping rate b (1/s) of a second-order resonance."""
    sel = (f > band[0]) & (f < band[1])
    fs, ps = f[sel], p[sel]
    k = int(np.argmax(np.where((fs > 0.5) & (fs < 3.0), ps, 0)))

    def res(z):
        A, f0, b, floor = math.exp(z[0]), z[1], z[2], math.exp(z[3])
        w, w0 = 2 * np.pi * fs, 2 * np.pi * f0
        return np.log(A / ((w0**2 - w**2) ** 2 + (b * w) ** 2) + floor) - np.log(ps)

    w_k = 2 * np.pi * fs[k]
    r = least_squares(res, [math.log(ps[k] * w_k**2), fs[k], 1.0, math.log(np.median(ps) * 0.1)],
                      bounds=([-np.inf, 0.3, 0.01, -np.inf], [np.inf, 3.5, 10.0, np.inf]))
    return {"peak_hz": float(fs[k]), "f0_hz": float(r.x[1]), "b_per_s": float(r.x[2])}


def swing_rms(reconstruction: pd.DataFrame, t0: float, window) -> float:
    """RMS of the total swing angle (deg) of a reconstruction inside a protocol-time window."""
    t = reconstruction.index.to_numpy() - t0
    sel = (t >= window[0]) & (t < window[1])
    return float(np.sqrt(np.mean(total_swing_deg(reconstruction)[sel] ** 2)))


def ambient_windows(meta, tail_s: float = 3.0) -> list[tuple[float, float]]:
    """Protocol-time windows without commanded motion: the mass (hover) window and the last
    ``tail_s`` of each free swing (the move transient has decayed by then)."""
    w = meta["protocol"]["windows"]
    return [tuple(w["mass"][0])] + [(b - tail_s, b) for _, b in w["free_swing"]]


def swing_rms_windows(reconstruction: pd.DataFrame, t0: float, windows) -> float:
    t = reconstruction.index.to_numpy() - t0
    sel = np.zeros(len(t), bool)
    for a, b in windows:
        sel |= (t >= a) & (t < b)
    return float(np.sqrt(np.mean(total_swing_deg(reconstruction)[sel] ** 2)))


def move_peaks(reconstruction: pd.DataFrame, meta, window_s=SWING_WINDOW_S) -> list[dict]:
    """Peak total swing (deg) from each move start to window_s after the reference stops."""
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    t = reconstruction.index.to_numpy()
    swing = total_swing_deg(reconstruction)
    sd = np.degrees(np.hypot(reconstruction["theta_x_std"].to_numpy(),
                             reconstruction["theta_y_std"].to_numpy()))
    out = []
    for a, b in meta["protocol"]["windows"]["nudge"]:
        sel = (t >= a + t0) & (t <= b + t0 + window_s)
        k = int(np.argmax(np.where(sel, swing, -np.inf)))
        pre = (t >= a + t0 - 3.0) & (t < a + t0)
        out.append({"t_start_protocol_s": a, "t_stop_protocol_s": b,
                    "t_peak_protocol_s": float(t[k] - t0), "peak_deg": float(swing[k]),
                    "peak_std_deg": float(sd[k]),
                    "pre_move_rms_deg": float(np.sqrt(np.mean(swing[pre] ** 2)))})
    return out


def identify_one(logs, meta, config, cal) -> dict:
    """Identification plus the derived quantities compared between real and simulated flights."""
    res = identify_flight(logs, meta, config, cal)
    s = res.summary()
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    mass_w = meta["protocol"]["windows"]["mass"][0]
    end = meta["protocol"]["windows"]["free_swing"][-1][1]
    f, p = acc_spectrum(logs, meta)
    return {"summary": s, "q": float(res.swing.process_noise), "result": res,
            "hover_swing_rms_deg": swing_rms(res.reconstruction, t0, mass_w),
            "flight_swing_rms_deg": swing_rms(res.reconstruction, t0, (mass_w[0], end)),
            "ambient_swing_rms_deg": swing_rms_windows(res.reconstruction, t0, ambient_windows(meta)),
            "psd": p, "resonance": resonance_fit(f, p),
            "moves": move_peaks(res.reconstruction, meta),
            "hover_rpm": mean_rpm(logs["mot"], mass_window_cf(meta))}


# ------------------------------------------------------------------ 1. identification
def run_identify() -> dict:
    config = c1_config()
    cal_logs, cal_meta = load_flight(SESSION / CALIBRATION)
    cal = calibrate_thrust(cal_logs["mot"], mass_window_cf(cal_meta), config.vehicle, VEHICLE_KG,
                           SCALE_STD_KG)
    rows, psd, moves = [], {}, {}
    for name, bead_g, hang_m, dist, move_t, _ in FLIGHTS:
        logs, meta = load_flight(SESSION / name)
        r = identify_one(logs, meta, config, cal)
        s = r["summary"]
        mu = s["payload_mass_g"] / 1e3 / VEHICLE_KG
        lo, hi = s["length_95_m"]
        half = 1.96 * s["payload_mass_std_g"]
        rows.append({
            "flight": name, "bead_g": bead_g, "hanging_length_m": hang_m,
            "nudge_m": dist, "nudge_s": move_t,
            "mass_g": s["payload_mass_g"], "mass_std_g": s["payload_mass_std_g"],
            "mass_error_g": s["payload_mass_g"] - bead_g,
            "mass_covered_95": bool(abs(s["payload_mass_g"] - bead_g) <= half),
            "length_eff_m": s["length_m"], "length_std_m": s["length_std_m"],
            "length_95_lo_m": lo, "length_95_hi_m": hi, "length_ratio": s["length_m"] / hang_m,
            "damping_per_s": s["swing_damping_per_s"],
            "damping_std_per_s": s["swing_damping_std_per_s"],
            "q": r["q"], "f_free_support_hz": s["free_support_frequency_hz"],
            "f_free_support_hanging_hz": math.sqrt(G * (1 + mu) / hang_m) / (2 * math.pi),
            "f_fixed_pivot_hanging_hz": math.sqrt(G / hang_m) / (2 * math.pi),
            "f_fixed_pivot_eff_hz": math.sqrt(G / s["length_m"]) / (2 * math.pi),
            "psd_peak_hz": r["resonance"]["peak_hz"], "psd_f0_hz": r["resonance"]["f0_hz"],
            "psd_b_per_s": r["resonance"]["b_per_s"],
            "hover_swing_rms_deg": r["hover_swing_rms_deg"],
            "flight_swing_rms_deg": r["flight_swing_rms_deg"],
            "ambient_swing_rms_deg": r["ambient_swing_rms_deg"],
            "acc_noise_g": s["accelerometer_noise_std_g"],
            "innovation_lag1_x": s["innovation_lag1_autocorrelation"]["x"],
            "innovation_lag1_y": s["innovation_lag1_autocorrelation"]["y"],
            "variance_inflation": s["variance_inflation"], "hover_rpm": r["hover_rpm"],
        })
        psd[name] = r["psd"].tolist()
        moves[name] = r["moves"]
        r["result"].reconstruction.to_csv(OUT / f"reconstruction_{name}.csv")
    mass_only = []
    for name, bead_g in MASS_ONLY:
        logs, meta = load_flight(SESSION / name)
        m = estimate_payload_mass(logs["mot"], mass_window_cf(meta), config.vehicle, cal)
        mass_only.append({"flight": name, "bead_g": bead_g, "mass_g": 1e3 * m.value,
                          "mass_std_g": 1e3 * m.std, "mass_error_g": 1e3 * m.value - bead_g,
                          "mass_covered_95": bool(abs(1e3 * m.value - bead_g) <= 1.96e3 * m.std),
                          "hover_rpm": mean_rpm(logs["mot"], mass_window_cf(meta))})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "identification_real.csv", index=False)
    both = rows + mass_only
    return {"calibration": {"flight": CALIBRATION, **cal.to_dict(),
                            "hover_rpm": mean_rpm(cal_logs["mot"], mass_window_cf(cal_meta))},
            "flights": rows, "mass_only": mass_only, "psd_grid_hz": PSD_GRID.tolist(),
            "psd": psd, "move_peaks": moves,
            "summary": {
                "mass_rms_error_g": float(np.sqrt(np.mean([r["mass_error_g"] ** 2 for r in both]))),
                "mass_covered_95": int(sum(r["mass_covered_95"] for r in both)),
                "mass_n": len(both),
                "length_ratio_4g": float(table[table.bead_g == 4.0].length_ratio.mean()),
                "length_ratio_9g": float(table[table.bead_g == 9.0].length_ratio.mean()),
                "q_mean": float(table.q.mean()),
            }}


# ------------------------------------------------------------------ simulated flights
def payload_for(config, mass_kg, length_m, damping_rate):
    return replace(config.payload, mass=mass_kg, cable_length=length_m,
                   pivot_damping=pivot_damping_from_rate(damping_rate, mass_kg, length_m))


def _sim_flight(job) -> dict:
    """Simulated calibration hover + identification flight, identified like the real ones."""
    tag, kappa, mass_kg, length_m, damping, dist, move_t, turb_q, seed = job
    config = c1_config(kappa)  # the simulated drone (kappa None = nominal thrust curve)
    twin_cfg = c1_config()  # the twin identifies with the nominal curve, as on the real flights
    noise = NOISE_PRESETS[NOISE]
    cal_proto = calibration_protocol(HEIGHT_M)
    cal_res = run_protocol(config.with_payload(None), cal_proto, SimOptions(noise=noise, seed=seed))
    cal_meta = {"protocol_t0_cf_s": 0.0,
                "protocol": {"windows": {"mass": [list(w) for w in cal_proto.windows("mass")]}}}
    cal = calibrate_thrust(cal_res.logs["mot"], mass_window_cf(cal_meta), twin_cfg.vehicle,
                           VEHICLE_KG, SCALE_STD_KG)
    proto = nudge_protocol(dist, move_t, HEIGHT_M)
    res = run_protocol(config.with_payload(payload_for(config, mass_kg, length_m, damping)), proto,
                       SimOptions(noise=noise, seed=seed + 1000, payload_turbulence_q=turb_q))
    meta = windows_meta(proto)
    r = identify_one(res.logs, meta, twin_cfg, cal)
    s = r["summary"]
    truth = res.truth
    tt = truth.index.to_numpy()
    sw = total_swing_deg(truth)
    peaks = [float(sw[(tt >= a) & (tt <= b + SWING_WINDOW_S)].max())
             for a, b in proto.windows("nudge")]
    return {"tag": tag, "seed": seed, "kappa_model": kappa, "turbulence_q_in": turb_q,
            "mass_true_g": 1e3 * mass_kg, "length_true_m": length_m, "damping_true_per_s": damping,
            "calibration_hover_rpm": mean_rpm(cal_res.logs["mot"], mass_window_cf(cal_meta)),
            "hover_rpm": r["hover_rpm"], "kappa_identified": cal.kappa,
            "mass_g": s["payload_mass_g"], "mass_std_g": s["payload_mass_std_g"],
            "length_m": s["length_m"], "length_std_m": s["length_std_m"],
            "damping_per_s": s["swing_damping_per_s"], "q": r["q"],
            "f_free_support_hz": s["free_support_frequency_hz"],
            "psd_peak_hz": r["resonance"]["peak_hz"], "psd_f0_hz": r["resonance"]["f0_hz"],
            "psd_b_per_s": r["resonance"]["b_per_s"],
            "hover_swing_rms_deg": r["hover_swing_rms_deg"],
            "flight_swing_rms_deg": r["flight_swing_rms_deg"],
            "ambient_swing_rms_deg": r["ambient_swing_rms_deg"],
            "hover_swing_rms_truth_deg": float(np.sqrt(np.mean(sw[(tt >= 6) & (tt < 10)] ** 2))),
            "move_peaks_truth_deg": peaks,
            "move_peaks_twin_deg": [m["peak_deg"] for m in r["moves"]],
            "psd": r["psd"].tolist()}


def _pool_map(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, jobs))


# ------------------------------------------------------------------ 2. turbulence calibration
TURB_GRID = (0.0, 0.5, 1.5, 3.0)  # rad^2/s^3, simulator input intensities
TURB_SEEDS = (21, 22)
TURB_HOVER_S = 30.0


def _sim_hover_swing(job) -> float:
    """RMS total swing (deg, truth) of a hover with measured noise and bead turbulence q."""
    kappa, mass_kg, length_m, damping, q, seed = job
    config = c1_config(kappa)
    proto = FlightProtocol("hover", [0.0, 0.0, HEIGHT_M], [HoldFor(TURB_HOVER_S, "hover")])
    res = run_protocol(config.with_payload(payload_for(config, mass_kg, length_m, damping)), proto,
                       SimOptions(noise=NOISE_PRESETS[NOISE], seed=seed, payload_turbulence_q=q))
    sel = res.truth.index.to_numpy() >= 6.0  # after the swing has built up
    return float(np.sqrt(np.mean(total_swing_deg(res.truth)[sel] ** 2)))


def run_turbulence(ident: dict, workers=4) -> dict:
    """Per flight: ambient swing variance = a + c q over TURB_GRID (least squares); the q that
    gives the real ambient swing level is the flight's bead turbulence."""
    kappa = ident["calibration"]["kappa"]
    jobs, keys = [], []
    for r in ident["flights"]:
        for q in TURB_GRID:
            for seed in TURB_SEEDS:
                jobs.append((kappa, r["bead_g"] / 1e3, r["length_eff_m"], r["damping_per_s"], q,
                             seed))
                keys.append((r["flight"], q))
    rms = _pool_map(_sim_hover_swing, jobs, workers)
    out = {}
    for r in ident["flights"]:
        pts = [(q, v) for (f, q), v in zip(keys, rms) if f == r["flight"]]
        qs = np.array([q for q, _ in pts])
        var = np.array([v ** 2 for _, v in pts])
        c, a = np.polyfit(qs, var, 1)
        target = r["ambient_swing_rms_deg"] ** 2
        out[r["flight"]] = {"grid_q": qs.tolist(), "grid_rms_deg": [v for _, v in pts],
                            "var_intercept_deg2": float(a), "var_slope_deg2_per_q": float(c),
                            "target_rms_deg": r["ambient_swing_rms_deg"],
                            "q_in": float(max((target - a) / c, 0.0)),
                            "q_identified_real": r["q"]}
    return {"flights": out, "grid": list(TURB_GRID), "seeds": list(TURB_SEEDS),
            "hover_s": TURB_HOVER_S}


# ------------------------------------------------------------------ 3. sim vs real
def run_simcompare(ident: dict, turb: dict, workers=4) -> dict:
    kappa = ident["calibration"]["kappa"]
    jobs = []
    for i, r in enumerate(ident["flights"]):
        q_in = turb["flights"][r["flight"]]["q_in"]
        variants = (("v1", None, r["hanging_length_m"], 0.0),
                    ("v2_hang", kappa, r["hanging_length_m"], q_in),
                    ("v2_eff", kappa, r["length_eff_m"], q_in))
        for tag, kap, L, q in variants:
            for seed in SEEDS:
                jobs.append((f"{r['flight']}|{tag}", kap, r["bead_g"] / 1e3, L, r["damping_per_s"],
                             r["nudge_m"], r["nudge_s"], q, 100 * i + seed))
    runs = _pool_map(_sim_flight, jobs, workers)
    pd.DataFrame([{k: v for k, v in x.items() if k != "psd"} for x in runs]).to_csv(
        OUT / "simulation_twins.csv", index=False)
    # mean over seeds per flight and model
    agg = {}
    for x in runs:
        flight, tag = x["tag"].split("|")
        agg.setdefault(flight, {}).setdefault(tag, []).append(x)
    keys = ["hover_rpm", "calibration_hover_rpm", "mass_g", "length_m", "damping_per_s", "q",
            "psd_peak_hz", "psd_f0_hz", "hover_swing_rms_deg", "flight_swing_rms_deg",
            "ambient_swing_rms_deg"]
    means = {f: {t: {k: float(np.mean([x[k] for x in xs])) for k in keys}
                 | {k + "_sd": float(np.std([x[k] for x in xs], ddof=1)) for k in keys}
                 | {"psd": np.mean([x["psd"] for x in xs], axis=0).tolist()}
                 for t, xs in tags.items()} for f, tags in agg.items()}
    return {"runs": [{k: v for k, v in x.items() if k != "psd"} for x in runs], "means": means}


# ------------------------------------------------------------------ 4. forecast
def run_forecast(ident: dict, turb: dict, n_samples=100, workers=4, seed=2026) -> dict:
    kappa = ident["calibration"]["kappa"]
    by_name = {r["flight"]: r for r in ident["flights"]}
    results = []
    for model, cfg in (("v1", c1_config()), ("v2", c1_config(kappa))):
        for name, _, _, dist, move_t, partner in FLIGHTS:
            p = by_name[partner]
            q_in = turb["flights"][partner]["q_in"] if model == "v2" else 0.0
            belief = PayloadBelief(mass=p["mass_g"] / 1e3, mass_std=p["mass_std_g"] / 1e3,
                                   length=p["length_eff_m"], length_std=p["length_std_m"],
                                   damping=p["damping_per_s"], damping_std=p["damping_std_per_s"])
            route = RouteSpec((0.0, 0.0, HEIGHT_M), (dist, 0.0, HEIGHT_M), move_t)
            t = time.time()
            with SimulationForecaster(cfg, NOISE_PRESETS[NOISE], workers=workers,
                                      lead_s=FORECAST_LEAD_S, delivery_samples=4,
                                      payload_turbulence_q=q_in) as fc:
                f = fc.forecast(route, belief, n_samples, np.random.default_rng(seed))
            peaks = np.asarray(f.peak_swing_deg)
            real = ident["move_peaks"][name]
            q = {f"q{int(round(100 * k)):02d}": float(np.quantile(peaks, k))
                 for k in (0.05, 0.25, 0.5, 0.75, 0.95)}
            results.append({
                "model": model, "flight": name, "belief_from": partner,
                "turbulence_q_in": q_in, "distance_m": dist, "duration_s": move_t,
                "n_samples": n_samples, "forecast_peaks_deg": peaks.tolist(), **q,
                "nominal_peak_deg": float(np.median(f.nominal_peak_swing_deg)),
                "peak_accel_mps2": float(f.peak_accel_mps2),
                "real_peaks_deg": [m["peak_deg"] for m in real],
                "real_peaks_std_deg": [m["peak_std_deg"] for m in real],
                "real_percentiles": [float(np.mean(peaks <= m["peak_deg"])) for m in real],
                "real_inside_90": [bool(q["q05"] <= m["peak_deg"] <= q["q95"]) for m in real],
                "seconds": time.time() - t})
            print(f"{model} {name}: forecast median {q['q50']:.1f} deg "
                  f"[{q['q05']:.1f}, {q['q95']:.1f}], real "
                  f"{[round(m['peak_deg'], 1) for m in real]}", flush=True)
    summary = {}
    for model in ("v1", "v2"):
        rs = [r for r in results if r["model"] == model]
        pct = [x for r in rs for x in r["real_percentiles"]]
        summary[model] = {"n_real_moves": len(pct),
                          "inside_90": int(sum(x for r in rs for x in r["real_inside_90"])),
                          "real_percentiles": pct,
                          "median_ratio_real_over_forecast": float(np.median(
                              [x / r["q50"] for r in rs for x in r["real_peaks_deg"]]))}
    return {"cases": results, "summary": summary}


def _json(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["identify", "turbulence", "simcompare", "forecast", "all"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results_real.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for old in ("replay", "gain"):  # steps of earlier versions of this script
        results.pop(old, None)
    steps = (["identify", "turbulence", "simcompare", "forecast"] if args.step == "all"
             else [args.step])
    for step in steps:
        t = time.time()
        if step == "identify":
            results["identify"] = run_identify()
        elif step == "turbulence":
            results["turbulence"] = run_turbulence(results["identify"], args.workers)
        elif step == "simcompare":
            results["simcompare"] = run_simcompare(results["identify"], results["turbulence"],
                                                   args.workers)
        elif step == "forecast":
            results["forecast"] = run_forecast(results["identify"], results["turbulence"],
                                               args.samples, args.workers)
        results.setdefault("seconds", {})[step] = time.time() - t
        path.write_text(json.dumps(results, indent=2, default=_json))
        print(f"{step} done in {time.time() - t:.0f} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
