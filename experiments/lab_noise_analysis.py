"""Lab step P0.3: measure the drone's sensor noise in the form the simulator's noise model takes.

The twin's conclusions depend on the noise regime (report Sec. 10), and every noise value in the
project so far is ASSUMED (twin_core/sensors/models.py: ASSUMED_INFLIGHT_NOISE). Two recordings,
both made with experiments/flight_scripts/fly_protocol.py, give the real values:

  static   the drone still on the floor, motors off (``fly_protocol.py static --hover-s 120``;
           two minutes keep the correlation-time scatter near 8 %). Nothing moves,
           so every fluctuation of the log is noise: the position-estimate error (std and
           correlation time; in flight the controller follows the estimate and hides it), the
           velocity-estimate noise, the battery reading, and the IMU noise at rest.
  hover    a hover without payload (``fly_protocol.py hover``). The IMU noise in flight includes
           the propeller vibration; the rotor-speed jitter needs spinning motors. The drone also
           moves, so only the content above 10 Hz is used, scaled by the share of the logged
           noise that lies above 10 Hz (computed for the firmware's filter and the 100 Hz log).
           Real motion above 10 Hz would add to it: the hover values are upper bounds.

Checked on the simulator, where the noise is known (12 static recordings of 120 s; ratio to the
truth, mean +/- sd): IMU, velocity and battery 1.00 +/- 0.01, position std 0.99 +/- 0.03,
correlation time 0.97 +/- 0.05. On a 30 s hover the IMU and rotor values come out 0-20 % high
(real motion above 10 Hz, rpm quantisation), as upper bounds should (tests/test_lab_noise_analysis.py).

Logged std is what ``SensorNoise.from_logged`` takes, so the output is the line to paste:

    .venv/Scripts/python experiments/lab_noise_analysis.py --static data/raw/static_001 \
        --hover data/raw/hover_001
Writes noise_analysis.json into the static flight folder and prints the comparison with the
assumed values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from twin_core.firmware.filters import Lpf2p  # noqa: E402
from twin_core.io_flight import load_flight  # noqa: E402
from twin_core.sensors.log_schema import TIME_COL, unwrap_time  # noqa: E402
from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE, lpf_white_noise_gain  # noqa: E402

LOG_HZ = 100.0
HP_HZ = 10.0  # hover: only the content above this frequency is used
ACC = ["acc.x", "acc.y", "acc.z"]
GYRO = ["gyro.x", "gyro.y", "gyro.z"]
POS = ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"]
VEL = ["stateEstimate.vx", "stateEstimate.vy", "stateEstimate.vz"]
RPM = ["motor.m1_rpm", "motor.m2_rpm", "motor.m3_rpm", "motor.m4_rpm"]


def window_rows(raw, meta: dict, purpose: str):
    """Rows of a raw log block inside the protocol's ``purpose`` windows (Crazyflie clock)."""
    t = unwrap_time(raw[TIME_COL].to_numpy()) / 1000.0
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    spans = meta["protocol"]["windows"].get(purpose) or []
    if not spans:
        raise ValueError(f"the flight has no '{purpose}' window")
    keep = np.zeros(len(t), bool)
    for a, b in spans:
        keep |= (t >= t0 + a) & (t <= t0 + b)
    return raw[keep]


def detrended_std(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.std(signal.detrend(x), ddof=1))


def autocorrelation(x) -> np.ndarray | None:
    """Normalised autocorrelation of the detrended series (None if it does not vary)."""
    x = signal.detrend(np.asarray(x, float))
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    return acf / acf[0] if acf[0] > 1e-20 else None


def correlation_time(*series, dt: float = 1.0 / LOG_HZ, floor: float = np.exp(-1.5)) -> float:
    """Correlation time (s) from the autocorrelation averaged over the series: a least-squares
    fit of log(acf) = -lag / tau over the initial decay (lags 1 .. first acf below ``floor``).

    For a first-order Gauss-Markov error it is the time constant. The first lag below 1/e is
    biased early (noise on the acf crosses the threshold first); the fit uses the whole decay.
    Pooling the three axes cuts the scatter."""
    acfs = [a for a in (autocorrelation(x) for x in series) if a is not None]
    if not acfs:
        return float("nan")
    acf = np.mean([a[:min(map(len, acfs))] for a in acfs], axis=0)
    below = np.where(acf < floor)[0]
    if not len(below) or below[0] < 3:
        return float("nan")
    k = np.arange(1, below[0])
    slope = np.sum(k * np.log(acf[k])) / np.sum(k * k)
    return float(-dt / slope)


def static_noise(logs: dict, meta: dict) -> dict:
    imu = window_rows(logs["imu"], meta, "static")
    kin = window_rows(logs["kin"], meta, "static")
    mot = window_rows(logs["mot"], meta, "static")
    per_axis = {
        "acc_g": [detrended_std(imu[c]) for c in ACC],
        "gyro_dps": [detrended_std(imu[c]) for c in GYRO],
        "position_m": [detrended_std(kin[c]) for c in POS],
        "position_tau_s": [correlation_time(kin[c]) for c in POS],
        "velocity_mps": [detrended_std(kin[c]) for c in VEL],
    }
    out = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in per_axis.items()
           if k != "position_tau_s"}  # RMS over the axes
    out["position_tau_s"] = correlation_time(*(kin[c] for c in POS))  # pooled over the axes
    out["vbat_v"] = detrended_std(mot["pm.vbat"])
    return {"values": out, "per_axis": per_axis, "duration_s": float(len(imu) / LOG_HZ),
            "samples": int(len(imu))}


def _highpass(x):
    sos = signal.butter(4, HP_HZ, "highpass", fs=LOG_HZ, output="sos")
    return signal.sosfiltfilt(sos, x)


def highpass_share(kind: str, n: int = 400_000, seed: int = 0) -> float:
    """std after the 10 Hz high-pass / std of the logged noise, for the noise as it is logged.

    ``acc`` / ``gyro``: white noise at 1 kHz through the firmware's lpf2p (30 / 80 Hz), logged at
    100 Hz; ``white``: noise that is white at the 100 Hz log rate (rotor-speed jitter)."""
    rng = np.random.default_rng(seed)
    if kind == "white":
        x = rng.normal(size=n // 10)
    else:
        f = Lpf2p(1000.0, {"acc": 30.0, "gyro": 80.0}[kind])
        x = np.array([f.apply(v) for v in rng.normal(size=n)])[::10]
    x = x[1000:]  # filter start-up
    return float(np.std(_highpass(x)) / np.std(x))


def hover_noise(logs: dict, meta: dict) -> dict:
    imu = window_rows(logs["imu"], meta, "hover")
    mot = window_rows(logs["mot"], meta, "hover")
    acc = [float(np.std(_highpass(imu[c].to_numpy(float)))) / highpass_share("acc") for c in ACC]
    gyro = [float(np.std(_highpass(imu[c].to_numpy(float)))) / highpass_share("gyro")
            for c in GYRO]
    white = highpass_share("white")
    rpm_rel, rpm_mean = [], []
    for c in RPM:
        r = mot[c].to_numpy(float)
        r = r[np.isfinite(r) & (r > 0) & (r < 65535)]
        rpm_mean.append(float(np.mean(r)))
        rpm_rel.append(float(np.std(_highpass(r / np.mean(r)))) / white)
    rms = (lambda v: float(np.sqrt(np.mean(np.square(v)))))
    return {"values": {"acc_g": rms(acc), "gyro_dps": rms(gyro), "rpm_fraction": rms(rpm_rel)},
            "per_axis": {"acc_g": acc, "gyro_dps": gyro, "rpm_fraction": rpm_rel},
            "hover_rpm_mean": rpm_mean, "duration_s": float(len(imu) / LOG_HZ),
            "highpass_hz": HP_HZ}


def assumed_logged() -> dict:
    """The assumed noise in logged units (as passed to SensorNoise.from_logged)."""
    a = ASSUMED_INFLIGHT_NOISE
    return {"acc_g": a.acc_g * lpf_white_noise_gain(1000.0, 30.0),
            "gyro_dps": a.gyro_dps * lpf_white_noise_gain(1000.0, 80.0),
            "rpm_fraction": a.rpm_fraction, "position_m": a.position_m,
            "position_tau_s": a.position_tau_s, "velocity_mps": a.velocity_mps,
            "vbat_v": a.vbat_v}


def suggest(static: dict, hover: dict | None) -> dict:
    """The measured noise for SensorNoise.from_logged: estimate noise from the static recording,
    IMU noise and rotor jitter from the hover (at rest, without vibration, if there is none)."""
    s = dict(static["values"])
    if hover is not None:
        s.update(hover["values"])
    else:
        s["rpm_fraction"] = None
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--static", type=Path, required=True)
    ap.add_argument("--hover", type=Path, default=None)
    args = ap.parse_args()
    s_logs, s_meta = load_flight(args.static)
    static = static_noise(s_logs, s_meta)
    hover = None
    if args.hover is not None:
        h_logs, h_meta = load_flight(args.hover)
        hover = hover_noise(h_logs, h_meta)
    measured = suggest(static, hover)
    assumed = assumed_logged()
    report = {"static_flight": str(args.static), "hover_flight": str(args.hover or ""),
              "static": static, "hover": hover, "measured_logged": measured,
              "assumed_logged": assumed}
    (args.static / "noise_analysis.json").write_text(json.dumps(report, indent=2))
    print(f"{'quantity':16s} {'measured':>10s} {'assumed':>10s}  ratio")
    for k, v in measured.items():
        if v is None:
            print(f"{k:16s} {'(no hover)':>10s} {assumed[k]:10.4g}")
            continue
        print(f"{k:16s} {v:10.4g} {assumed[k]:10.4g}  {v / assumed[k]:5.2f}")
    kw = ", ".join(f"{k}={v:.4g}" for k, v in measured.items() if v is not None)
    print(f"\nmeasured noise:\n    SensorNoise.from_logged({kw})")
    if hover is None:
        print("(IMU values at rest: fly a hover too, the propellers add vibration)")


if __name__ == "__main__":
    main()
