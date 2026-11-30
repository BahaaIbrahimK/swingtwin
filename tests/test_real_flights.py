"""Helpers of experiments/real_flights.py (the real-flight post-processing)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("real_flights", REPO / "experiments" / "real_flights.py")
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)


def test_resonance_fit_recovers_frequency_and_damping():
    f = rf.PSD_GRID
    w, w0, b = 2 * np.pi * f, 2 * np.pi * 1.25, 0.9
    p = 0.02 / ((w0**2 - w**2) ** 2 + (b * w) ** 2) + 1e-6
    p = p * np.exp(np.random.default_rng(0).normal(0, 0.05, len(f)))  # 5 % scatter
    r = rf.resonance_fit(f, p)
    assert r["f0_hz"] == pytest.approx(1.25, abs=0.01)
    assert r["b_per_s"] == pytest.approx(0.9, rel=0.15)
    assert abs(r["peak_hz"] - 1.25) <= 0.03


def test_move_peaks_use_move_start_to_two_seconds_after_the_stop():
    t = np.arange(0.0, 30.0, 0.01) + 100.0  # Crazyflie clock, protocol t0 = 100 s
    theta = np.zeros_like(t)
    theta[(t > 111.0) & (t < 111.1)] = math.radians(12.0)  # inside move 1 + window (10-13.2)
    theta[(t > 113.5) & (t < 113.6)] = math.radians(30.0)  # after the window: not counted
    theta[(t > 19.0 + 100) & (t < 19.1 + 100)] = math.radians(7.0)  # inside move 2 window
    rec = pd.DataFrame({"theta_x": theta, "theta_y": 0 * t, "theta_x_std": 0.01 + 0 * t,
                        "theta_y_std": 0.01 + 0 * t}, index=t)
    meta = {"protocol_t0_cf_s": 100.0,
            "protocol": {"windows": {"nudge": [[10.0, 11.2], [17.2, 18.4]]}}}
    m = rf.move_peaks(rec, meta)
    assert [round(x["peak_deg"], 3) for x in m] == [12.0, 7.0]
    assert m[0]["t_peak_protocol_s"] == pytest.approx(11.0, abs=0.02)
    assert m[0]["peak_std_deg"] == pytest.approx(math.degrees(math.hypot(0.01, 0.01)))


def test_c1_config_scales_the_rotor_thrust_curve_by_kappa():
    nominal, scaled = rf.c1_config(), rf.c1_config(0.94)
    assert nominal.vehicle.mass == scaled.vehicle.mass == rf.VEHICLE_KG
    omega = np.array([1500.0, 2000.0, 2500.0])
    assert scaled.vehicle.rotor_thrust(omega) == pytest.approx(0.94 * nominal.vehicle.rotor_thrust(omega))


def test_mean_rpm_ignores_invalid_telemetry():
    mot = pd.DataFrame({"t_cf_ms": [1000, 1010, 1020, 5000],
                        **{f"motor.m{i}_rpm": [16000, 65535, 16200, 9000] for i in range(1, 5)}})
    assert rf.mean_rpm(mot, (1.0, 2.0)) == pytest.approx(16100.0)


def test_ambient_windows_are_hover_plus_free_swing_tails():
    meta = {"protocol": {"windows": {"mass": [[6.0, 10.0]],
                                     "free_swing": [[11.2, 17.2], [18.4, 24.4]]}}}
    assert rf.ambient_windows(meta) == [(6.0, 10.0), (14.2, 17.2), (21.4, 24.4)]


_vspec = importlib.util.spec_from_file_location("video_swing", REPO / "experiments" / "video_swing.py")
vs = importlib.util.module_from_spec(_vspec)
_vspec.loader.exec_module(vs)


def test_video_sync_finds_offset_view_and_gain():
    t = np.arange(0.0, 18.0, 0.01)  # twin (protocol) time
    thx = 10 * np.sin(2 * np.pi * 1.2 * t) * np.exp(-0.05 * t)
    thy = 6 * np.sin(2 * np.pi * 0.7 * t + 1.0)
    tv = np.arange(0.0, 40.0, 1 / 60)  # video clock: video t = twin t + 17.31
    tt = tv - 17.31
    ang = 0.87 * np.interp(tt, t, thx) - 0.12 * np.interp(tt, t, thy) + 0.5
    video = pd.DataFrame({"t_video_s": tv, "angle_deg": ang})
    r = vs.search_offset(video, t, thx, thy, np.arange(17.0, 17.6, 0.002))
    assert r["offset_s"] == pytest.approx(17.31, abs=0.004)
    assert r["r"] > 0.999 and r["a"] == pytest.approx(0.87, abs=0.01)
    assert r["gain"] == pytest.approx(np.hypot(0.87, 0.12), abs=0.01)
