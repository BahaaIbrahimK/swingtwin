"""Lab step P0.3 analysis (experiments/lab_noise_analysis.py), checked on the simulator, where the
noise is known. Recordings made with the lab script itself (fly_protocol.py, sim://):
* a static recording and a hover with the assumed noise give the assumed values back;
* noise-free recordings give (almost) zero, i.e. real motion is not taken for noise;
* the high-pass share used to scale the hover values equals the filter's own response."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from twin_core.io_flight import load_flight

REPO = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fp = load("fly_protocol", REPO / "experiments" / "flight_scripts" / "fly_protocol.py")
lna = load("lab_noise_analysis", REPO / "experiments" / "lab_noise_analysis.py")


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    d = tmp_path_factory.mktemp("noise")
    return {
        "static": fp.main(["static", "--hover-s", "120", "--seed", "7", "--out", str(d / "s")]),
        "hover": fp.main(["hover", "--hover-s", "30", "--seed", "8", "--out", str(d / "h")]),
        "static0": fp.main(["static", "--hover-s", "20", "--sim-noise", "none",
                            "--out", str(d / "s0")]),
        "hover0": fp.main(["hover", "--hover-s", "20", "--sim-noise", "none",
                           "--out", str(d / "h0")]),
    }


def analyse(path, kind):
    logs, meta = load_flight(path)
    return (lna.static_noise if kind == "static" else lna.hover_noise)(logs, meta)


def test_static_recording_gives_back_the_estimate_and_imu_noise(recordings):
    """Tolerances ~3 sd of the estimators' scatter over 12 simulated 120 s recordings (ratio to
    the truth, mean +/- sd): acc 1.000 +/- 0.005, gyro 1.000 +/- 0.006, velocity 1.004 +/- 0.004,
    battery 1.005 +/- 0.006, position 0.990 +/- 0.026, correlation time 0.971 +/- 0.046."""
    meas = analyse(recordings["static"], "static")["values"]
    true = lna.assumed_logged()
    for k, tol in (("acc_g", 0.02), ("gyro_dps", 0.02), ("velocity_mps", 0.02),
                   ("vbat_v", 0.02), ("position_m", 0.08), ("position_tau_s", 0.15)):
        assert meas[k] / true[k] == pytest.approx(1.0, abs=tol), k


def test_hover_values_are_upper_bounds_close_to_the_assumed_noise(recordings):
    meas = analyse(recordings["hover"], "hover")["values"]
    true = lna.assumed_logged()
    assert 0.94 <= meas["acc_g"] / true["acc_g"] <= 1.10
    assert 0.94 <= meas["gyro_dps"] / true["gyro_dps"] <= 1.30  # + real rate motion > 10 Hz
    assert 0.94 <= meas["rpm_fraction"] / true["rpm_fraction"] <= 1.35  # + quantisation, control


def test_noise_free_recordings_give_almost_zero(recordings):
    true = lna.assumed_logged()
    s = analyse(recordings["static0"], "static")["values"]
    for k in ("acc_g", "gyro_dps", "position_m", "velocity_mps", "vbat_v"):
        assert s[k] < 1e-3 * true[k], k
    assert math.isnan(s["position_tau_s"])
    h = analyse(recordings["hover0"], "hover")["values"]
    for k in ("acc_g", "gyro_dps", "rpm_fraction"):
        assert h[k] < 0.02 * true[k], k  # the hover's real motion is not taken for noise


def logged_noise_spectrum(cutoff_hz: float | None, n: int = 100_000) -> np.ndarray:
    """Power spectrum of the logged noise on the 100 Hz log's frequency grid (two-sided, n/10
    bins over [0, 100) Hz): white 1 kHz noise through the firmware's lpf2p, then every 10th sample,
    which folds the 1 kHz spectrum onto [0, 100) Hz (aliasing; there is no anti-alias filter)."""
    if cutoff_hz is None:
        return np.ones(n // 10)
    f = lna.Lpf2p(1000.0, cutoff_hz)
    h = np.array([f.apply(1.0)] + [f.apply(0.0) for _ in range(3999)])
    p = np.abs(np.fft.fft(h, n)) ** 2  # bins at k * 1000 / n Hz
    return p.reshape(10, n // 10).sum(axis=0)


@pytest.mark.parametrize("kind, cutoff", [("white", None), ("acc", 30.0), ("gyro", 80.0)])
def test_highpass_share_equals_the_filter_response(kind, cutoff):
    """The Monte Carlo share in lab_noise_analysis equals the analytic one: the logged noise
    spectrum through the zero-phase 10 Hz high-pass (filtfilt applies |H|^2)."""
    sos = signal.butter(4, lna.HP_HZ, "highpass", fs=lna.LOG_HZ, output="sos")
    p = logged_noise_spectrum(cutoff)
    freqs = np.arange(len(p)) * lna.LOG_HZ / len(p)
    _, h = signal.sosfreqz(sos, worN=freqs, fs=lna.LOG_HZ)
    expected = math.sqrt(np.sum(p * np.abs(h) ** 4) / np.sum(p))
    assert lna.highpass_share(kind) == pytest.approx(expected, rel=0.01)


def test_windows_come_from_the_protocol(recordings):
    logs, meta = load_flight(recordings["static"])
    rows = lna.window_rows(logs["imu"], meta, "static")
    assert len(rows) == pytest.approx(120 * lna.LOG_HZ, abs=2)
    with pytest.raises(ValueError):
        lna.window_rows(logs["imu"], meta, "hover")


def test_cli_writes_the_analysis_and_the_line_to_paste(recordings, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["lab_noise_analysis.py", "--static",
                                      str(recordings["static"]), "--hover",
                                      str(recordings["hover"])])
    lna.main()
    out = capsys.readouterr().out
    assert "SensorNoise.from_logged(acc_g=" in out and "rpm_fraction=" in out
    report = json.loads((Path(recordings["static"]) / "noise_analysis.json").read_text())
    assert set(report["measured_logged"]) == set(report["assumed_logged"])
