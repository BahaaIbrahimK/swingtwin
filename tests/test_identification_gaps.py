"""Real radio links drop packets. One missing log row must not ruin an identification
(found by the SysML review: a single NaN input used to turn the rest of the filter into NaN)."""

from pathlib import Path

import numpy as np
import pytest

from twin_core.identification.swing import SwingIdentifier, kalman_filter, prepare_swing_data
from twin_core.models.params import load_config
from twin_core.models.pendulum import SwingModel
from twin_core.protocol import nudge_protocol
from twin_core.sensors.models import ASSUMED_INFLIGHT_NOISE
from twin_core.sim.simulator import SimOptions
from twin_core.virtual_lab import run_protocol

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml")


@pytest.fixture(scope="module")
def flight():
    return run_protocol(CONFIG, nudge_protocol(0.25, 1.2),
                        SimOptions(noise=ASSUMED_INFLIGHT_NOISE, seed=41)).logs


def _drop(logs, block, fraction, seed):
    rng = np.random.default_rng(seed)
    out = dict(logs)
    df = logs[block]
    keep = rng.random(len(df)) >= fraction
    out[block] = df[keep].reset_index(drop=True)
    return out


@pytest.mark.parametrize("block", ["imu", "att", "kin"])
def test_filter_survives_dropped_packets(flight, block):
    data = prepare_swing_data(_drop(flight, block, 0.02, seed=1), (6.0, 24.4))
    assert np.isnan(data.tilt["x"]).any() or np.isnan(data.y["x"]).any() or np.isnan(data.vel["x"]).any()
    veh = CONFIG.vehicle
    m = SwingModel(0.25, 0.13, 0.012 / veh.mass, veh.body_drag[0] / veh.mass)
    out = kalman_filter(m, data.tilt["x"], data.vel["x"], data.y["x"], 0.0, 6e-5, 0.09, data.dt,
                        store=True)
    assert np.isfinite(out.nll)
    assert np.isfinite(out.x_filt).all()


def test_identification_with_two_percent_packet_loss_matches_the_clean_result(flight):
    mu = 0.012 / CONFIG.vehicle.mass
    drag = {"x": CONFIG.vehicle.body_drag[0] / CONFIG.vehicle.mass,
            "y": CONFIG.vehicle.body_drag[1] / CONFIG.vehicle.mass}
    clean = SwingIdentifier(mu, drag).fit(prepare_swing_data(flight, (6.0, 24.4)))
    lossy_logs = flight
    for i, block in enumerate(("imu", "att", "kin")):
        lossy_logs = _drop(lossy_logs, block, 0.02, seed=10 + i)
    lossy = SwingIdentifier(mu, drag).fit(prepare_swing_data(lossy_logs, (6.0, 24.4)))
    assert lossy.length == pytest.approx(clean.length, rel=0.02)
    assert lossy.length == pytest.approx(0.25, rel=0.05)
