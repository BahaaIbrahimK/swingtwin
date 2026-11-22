"""Step 3: flight storage, noise calibration, manoeuvre design and the full virtual flight."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from twin_core.io_flight import load_flight, save_flight
from twin_core.models.params import GRAVITY, load_config
from twin_core.models.trajectory import Hold
from twin_core.protocol import nudge_protocol
from twin_core.sensors.log_schema import to_si
from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE, SensorNoise, lpf_white_noise_gain
from twin_core.sim.simulator import FlightSimulator, SimOptions
from twin_core.virtual_lab import (
    choose_design,
    meta_for,
    plot_expected,
    run_protocol,
    select_robust,
    summarize,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def noisy_flight(config):
    # the design chosen by the robust Monte Carlo check in Step 3 (data/sim/.../robust_stats.csv)
    protocol = nudge_protocol(0.25, 1.2)
    options = SimOptions(noise=ASSUMED_INFLIGHT_NOISE, seed=3)
    return protocol, options, run_protocol(config, protocol, options)


# ---------------------------------------------------------------- storage
def test_flight_round_trip(tmp_path, config, noisy_flight):
    protocol, options, res = noisy_flight
    save_flight(tmp_path, res.logs, meta_for(config, protocol, options, CONFIG), res.truth)
    logs, meta, truth = load_flight(tmp_path, with_truth=True)
    for name, df in res.logs.items():
        pd.testing.assert_frame_equal(logs[name], df)
    pd.testing.assert_frame_equal(truth, res.truth)
    assert meta["protocol"]["windows"]["mass"] == [[6.0, 10.0]]
    assert meta["payload"]["mass"] == config.payload.mass


def test_save_rejects_blocks_without_the_raw_columns(tmp_path, noisy_flight):
    _, _, res = noisy_flight
    bad = {"imu": res.logs["imu"].rename(columns={"acc.x": "ax"})}
    with pytest.raises(ValueError):
        save_flight(tmp_path, bad, {})


def test_real_flights_have_no_truth(tmp_path, noisy_flight):
    _, _, res = noisy_flight
    save_flight(tmp_path, res.logs, {"source": "real"})
    _, _, truth = load_flight(tmp_path, with_truth=True)
    assert truth is None


# ---------------------------------------------------------------- noise
def test_lpf_noise_gain_matches_theory():
    """White-noise std gain of a 2nd-order Butterworth ~ sqrt(ENBW/(fs/2)), ENBW ~ 1.11 fc."""
    assert lpf_white_noise_gain(1000.0, 30.0) == pytest.approx(np.sqrt(1.11 * 30 / 500), rel=0.05)


def test_noise_is_specified_as_logged_std(config):
    """A hover with the preset logs acc.x with the std we asked for (0.03 g)."""
    sim = FlightSimulator(config, SimOptions(noise=SensorNoise.from_logged(acc_g=0.03), seed=7))
    sim.reset()
    res = sim.run(Hold((0.0, 0.0, 1.0)), 3.0)
    assert res.logs["imu"]["acc.x"].std() == pytest.approx(0.03, rel=0.15)


# ---------------------------------------------------------------- design choice
def test_choose_design_respects_every_limit():
    table = pd.DataFrame([
        dict(distance_m=0.3, move_time_s=1.0, peak_cmd_accel=2.3, peak_swing_deg=14,
             min_tension_ratio=0.8, capped_ticks=0),  # too much acceleration
        dict(distance_m=0.3, move_time_s=1.2, peak_cmd_accel=1.6, peak_swing_deg=16,
             min_tension_ratio=0.8, capped_ticks=0),  # swing above the ceiling
        dict(distance_m=0.25, move_time_s=1.2, peak_cmd_accel=1.3, peak_swing_deg=10,
             min_tension_ratio=0.8, capped_ticks=0),
        dict(distance_m=0.25, move_time_s=1.0, peak_cmd_accel=1.9, peak_swing_deg=12,
             min_tension_ratio=0.8, capped_ticks=3),  # motors saturated
    ])
    best = choose_design(table)
    assert (best.distance_m, best.move_time_s) == (0.25, 1.2)
    with pytest.raises(ValueError):
        choose_design(table.iloc[[0, 1]])


def test_robust_selection_uses_the_noise_quantile_not_the_nominal_swing():
    stats = pd.DataFrame([  # screen order: largest nominal swing first
        dict(distance_m=0.25, move_time_s=1.0, p_swing=16.1, max_swing=16.5,
             min_tension_ratio=0.9, capped=0),  # nominal fine, but noise pushes it over 15 deg
        dict(distance_m=0.30, move_time_s=1.2, p_swing=14.2, max_swing=14.9,
             min_tension_ratio=0.2, capped=0),  # cable nearly slack in some run
        dict(distance_m=0.20, move_time_s=1.0, p_swing=13.4, max_swing=13.9,
             min_tension_ratio=0.9, capped=0),
    ])
    best = select_robust(stats)
    assert (best.distance_m, best.move_time_s) == (0.20, 1.0)
    with pytest.raises(ValueError):
        select_robust(stats.iloc[[0, 1]])


# ---------------------------------------------------------------- the virtual flight itself
def test_virtual_identification_flight_is_safe_and_informative(config, noisy_flight):
    protocol, _, res = noisy_flight
    s = summarize(res, protocol, config)
    assert s["peak_cmd_accel_mps2"] <= 2.0
    assert 5.0 < s["true_peak_swing_deg"] < 15.0
    assert s["capped_ticks"] == 0 and s["min_tension_N"] > 0.3 * s["payload_weight_N"]
    # the swing signal stands well above the logged noise floor
    assert s["logged_peak_acc_x_after_nudge_g"] > 2 * s["logged_acc_x_std_in_mass_window_g"]
    # the hover rpm in the mass window is what the weight requires
    veh = config.vehicle
    expected = veh.hover_rotor_speed(veh.mass + config.payload.mass) * 60 / (2 * np.pi)
    assert s["hover_rpm_mean"] == pytest.approx(expected, rel=0.01)


def test_expected_figure_is_written(tmp_path, noisy_flight):
    protocol, _, res = noisy_flight
    path = plot_expected(res, protocol, tmp_path / "expected.png")
    assert path.exists() and path.stat().st_size > 20_000
