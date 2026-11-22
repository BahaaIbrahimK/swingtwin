"""The shared route simulator: scoring a flown route on the closed-loop model."""

import math
from pathlib import Path

import pytest

from twin_core.decision.routes import RouteSpec
from twin_core.decision.simulate import pivot_damping_from_rate, simulate_outcome
from twin_core.models.params import GRAVITY, load_config

CONFIG = load_config(Path(__file__).resolve().parents[1] / "configs" / "cf21bl_swingtwin.yaml")
M, L = 0.012, 0.25
W_FREE = math.sqrt(GRAVITY * (1 + M / CONFIG.vehicle.mass) / L)


@pytest.fixture(scope="module")
def outcomes():
    plain = RouteSpec((0, 0, 1), (1, 0, 1), 1.5)
    zv = RouteSpec((0, 0, 1), (1, 0, 1), 1.5, shaper="zv", omega_n=W_FREE)
    return {name: simulate_outcome(CONFIG, r, M, L, damping_rate=0.13) for name, r in
            (("plain", plain), ("zv", zv))}


def test_damping_mapping():
    assert pivot_damping_from_rate(0.13, M, L) == pytest.approx(0.13 * M * L**2)


def test_route_is_flown_safely_and_scored(outcomes):
    o = outcomes["plain"]
    assert 5.0 < o.peak_swing_deg < 40.0
    assert math.isfinite(o.delivery_time_s) and o.delivery_time_s > 1.5
    assert o.min_tension_n > 0.0 and o.capped_ticks == 0


def test_shaping_with_the_right_frequency_reduces_swing(outcomes):
    """A ZV shaper designed for the free-support swing frequency must cut the swing of the same
    1 m move, even though the closed-loop mode differs slightly from free support."""
    assert outcomes["zv"].peak_swing_deg < 0.75 * outcomes["plain"].peak_swing_deg


def test_noise_free_simulation_is_deterministic():
    r = RouteSpec((0, 0, 1), (0.5, 0, 1), 1.2)
    a = simulate_outcome(CONFIG, r, M, L, settle_s=2.0)
    b = simulate_outcome(CONFIG, r, M, L, settle_s=2.0)
    assert a == b
