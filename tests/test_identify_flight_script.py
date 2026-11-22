"""The after-flight identification script must write everything the live twin needs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from twin_core.estimation import LiveParams

REPO = Path(__file__).resolve().parents[1]
FLIGHT = REPO / "data" / "sim" / "virtual_nudge_001"
CAL = REPO / "data" / "sim" / "calibration_001"

pytestmark = pytest.mark.skipif(not (FLIGHT / "meta.json").exists() or not (CAL / "meta.json").exists(),
                                reason="run the Step 3 and Step 4 experiment scripts first")


def test_identification_json_carries_live_params(tmp_path):
    flight = tmp_path / "flight"
    shutil.copytree(FLIGHT, flight)
    run = subprocess.run([sys.executable, str(REPO / "experiments" / "identify_flight.py"),
                          "--flight", str(flight), "--calibration", str(CAL)],
                         cwd=REPO, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    summary = json.loads((flight / "identification.json").read_text())
    params = LiveParams.from_dict(summary["live_params"])  # the live twin can load it
    assert params.to_dict()["length"] == pytest.approx(summary["length_m"])
    assert summary["length_m"] == pytest.approx(0.25, rel=0.05)
