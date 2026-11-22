"""The showcase page must show exactly what the stored experiments produced."""

import json
import math
from pathlib import Path

import pytest

from twin_core.models.params import GRAVITY, load_config
from twin_core.showcase import build_showcase_data, render_page

REPO = Path(__file__).resolve().parents[1]
FLIGHT = REPO / "data" / "sim" / "virtual_nudge_001"
CAL = REPO / "data" / "sim" / "calibration_001"
MC = REPO / "data" / "sim" / "identification_monte_carlo"

pytestmark = pytest.mark.skipif(not (FLIGHT / "identification.json").exists()
                                or not (MC / "cases.csv").exists(),
                                reason="run the Step 3 and Step 4 experiment scripts first")


@pytest.fixture(scope="module")
def data():
    return build_showcase_data(FLIGHT, CAL, MC, load_config(REPO / "configs" / "cf21bl_swingtwin.yaml"))


def test_replay_arrays_are_aligned_and_json_safe(data):
    f = data["flight"]
    n = len(f["t"])
    keys = ["x", "z", "pitch_deg", "setpoint_x", "payload_x", "payload_z", "theta_true_deg",
            "theta_twin_deg", "theta_twin_std_deg", "acc_x_g", "rpm_mean"]
    assert all(len(f[k]) == n for k in keys)
    json.dumps(data, allow_nan=False)  # NaN would break the page
    assert f["t"][1] - f["t"][0] == pytest.approx(0.02)


def test_numbers_match_the_stored_identification(data):
    stored = json.loads((FLIGHT / "identification.json").read_text())
    ident = data["identification"]
    assert ident["length_m"] == pytest.approx(stored["length_m"], rel=1e-9)
    assert ident["mass_g"] == pytest.approx(stored["payload_mass_g"], rel=1e-9)
    assert ident["f_ruler_hz"] == pytest.approx(math.sqrt(GRAVITY / 0.25) / (2 * math.pi))
    assert ident["length_textbook_from_frequency_m"] < 0.9 * ident["length_true_m"]


def test_monte_carlo_and_design_tables(data):
    mc = data["monte_carlo"]
    assert len(mc["mass_error_g"]) == mc["summary"]["n_cases"]
    assert sum(d["chosen"] for d in data["design"]) == 1


def test_template_injection():
    assert render_page("<script>const D=__SHOWCASE_DATA__;</script>", {"a": 1}) == \
        '<script>const D={"a":1};</script>'
    with pytest.raises(ValueError):
        render_page("no token", {})
