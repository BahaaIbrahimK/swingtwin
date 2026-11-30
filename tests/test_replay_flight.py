"""The expo replay: a real flight fed packet by packet through a fresh live twin reproduces what
the twin did live in the lab (its guard decision at the same moment, the same estimates)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT / "data" / "raw" / "session_2026-11-30"
needs_lab_data = pytest.mark.skipif(not (SESSION / "route_193335").exists(),
                                    reason="lab data of 2026-11-30 not present")


def _mod():
    spec = importlib.util.spec_from_file_location(
        "replay_flight", ROOT / "experiments" / "flight_scripts" / "replay_flight.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@needs_lab_data
@pytest.mark.parametrize("flight", ["route_193335", "route_173142"])
def test_replay_reproduces_the_live_twin_of_the_real_flight(flight):
    m = _mod()
    plan = json.loads((SESSION / m.PLANS[flight]).read_text())
    msgs = []
    twin = m.replay(SESSION / flight, plan, msgs.append, speed=0)
    recorded = json.loads((SESSION / flight / "live_twin.json").read_text())["guard"]["fired"]
    if recorded is None:
        assert twin.guard.fired is None
    else:
        assert twin.guard.fired["t"] == pytest.approx(recorded["t"], abs=0.02)
        assert twin.guard.fired["metric_deg"] == pytest.approx(recorded["metric_deg"], abs=0.05)
    live = pd.read_csv(SESSION / flight / "live_twin.csv", index_col=0)
    rep = twin.frame()
    # the lab's 10 ms grid started at the first packet after connecting, the replay's at the first
    # logged packet: the grids can be offset by a few ms, so compare at the live times
    lv = live.dropna(subset=["swing_deg"])
    rp = rep.dropna(subset=["swing_deg"])
    a = lv.swing_deg.to_numpy(float)
    b = np.interp(lv.index.to_numpy(), rp.index.to_numpy(), rp.swing_deg.to_numpy(float))
    assert len(a) > 1000
    # same filter, same packets; the grid offset pairs slightly different samples per row
    assert np.corrcoef(a, b)[0, 1] > 0.995 and np.median(np.abs(a - b)) < 0.25
    kinds = {x["type"] for x in msgs}
    assert {"setup", "trip_start", "sample"} <= kinds


def test_replay_of_the_shipped_sample_reproduces_the_guard_action():
    """The demo flight shipped in data/sample (no lab data needed) replays with its guard action."""
    m = _mod()
    sample = ROOT / "data" / "sample"
    plan = json.loads((sample / "plan_demo_4g_loiter.json").read_text())
    twin = m.replay(sample / "route_193335", plan, lambda msg: None, speed=0)
    recorded = json.loads((sample / "route_193335" / "live_twin.json").read_text())["guard"]["fired"]
    assert twin.guard.fired["t"] == pytest.approx(recorded["t"], abs=0.02)
    assert twin.guard.fired["metric_deg"] == pytest.approx(recorded["metric_deg"], abs=0.05)
