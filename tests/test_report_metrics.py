"""The consolidated accuracy table (experiments/report_metrics.py) computes its metrics correctly
and agrees with every stored source it summarises: the identification Monte Carlo summary, the
surrogate model comparison and the offline swing reconstruction of the identification figure."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "data" / "sim"
EXP = REPO / "experiments"

_spec = importlib.util.spec_from_file_location("report_metrics", EXP / "report_metrics.py")
rm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rm)

needs_mc = pytest.mark.skipif(not rm.MC_CASES.exists(), reason="run identify_flight.py --monte-carlo first")
needs_bench = pytest.mark.skipif(not rm.TEST_PRED.exists(), reason="run surrogate_benchmark.py first")


def test_point_metrics_known_values():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    perfect = rm.point_metrics(y, y, sd=np.full(4, 0.1))
    assert perfect["rmse"] == 0 and perfect["max_abs"] == 0 and perfect["r2"] == 1.0
    assert perfect["coverage"] == 1.0
    # a constant offset: bias = RMSE = MAE = MaxAE = offset; R^2 = 1 - n c^2 / SS_tot
    off = rm.point_metrics(y, y + 0.5)
    assert off["bias"] == pytest.approx(0.5) and off["rmse"] == pytest.approx(0.5)
    assert off["mae"] == pytest.approx(0.5) and off["max_abs"] == pytest.approx(0.5)
    assert off["r2"] == pytest.approx(1 - 4 * 0.25 / 5.0)
    # predicting the mean explains nothing
    assert rm.point_metrics(y, np.full(4, y.mean()))["r2"] == pytest.approx(0.0)
    # errors (-1, 0, 0, 3): RMSE sqrt(10/4), MAE 1, MaxAE 3; coverage at 2 sigma = 1 with |e| <= 2 sd
    m = rm.point_metrics(y, y + np.array([-1.0, 0, 0, 3.0]), sd=np.array([0.5, 1, 1, 1.0]))
    assert m["rmse"] == pytest.approx(math.sqrt(2.5)) and m["mae"] == pytest.approx(1.0)
    assert m["max_abs"] == pytest.approx(3.0) and m["coverage"] == pytest.approx(0.75)
    # one true value for every case: R^2 is undefined, not a huge negative number
    assert math.isnan(rm.point_metrics(np.full(5, 12.0), np.arange(5.0))["r2"])


@needs_mc
def test_identification_rows_equal_the_monte_carlo_summary():
    s = json.loads((SIM / "identification_monte_carlo" / "summary.json").read_text())
    mass, length = rm.identification_rows()
    assert mass["n"] == length["n"] == s["n_cases"]
    assert mass["rmse"] == pytest.approx(s["mass_error_g_rms"], rel=1e-12)
    assert mass["bias"] == pytest.approx(s["mass_error_g_mean"], rel=1e-12)
    assert mass["coverage"] == pytest.approx(s["mass_coverage_95"])
    assert length["rmse"] == pytest.approx(s["length_error_pct_rms"], rel=1e-12)
    assert length["bias"] == pytest.approx(s["length_error_pct_mean"], rel=1e-12)
    assert length["coverage"] == pytest.approx(s["length_coverage_95"])
    assert math.isnan(mass["r2"]) and math.isnan(length["r2"])
    assert length["true_length_m"] == pytest.approx(0.25, rel=1e-9)


@needs_bench
def test_surrogate_pairs_reproduce_the_model_comparison_per_shaper():
    """The deployed GP's test predictions give exactly the GP rows of the stored comparison."""
    mc = pd.read_csv(REPO / "docs" / "surrogate" / "results" / "model_comparison.csv")
    sur = rm.surrogate_pairs()
    for output in ("peak", "delivery"):
        d = sur[("deployed_gp", output)]
        assert len(d["y"]) == 420
        for shaper in ("none", "zv", "zvd"):
            sel = d["shaper"] == shaper
            m = rm.point_metrics(d["y"][sel], d["y_hat"][sel])
            ref = mc[(mc.shaper == shaper) & (mc.output == output) & (mc.model == "gp")].iloc[0]
            assert m["rmse"] == pytest.approx(ref.rmse, rel=1e-9)
            assert m["mae"] == pytest.approx(ref.mae, rel=1e-9)
            assert m["max_abs"] == pytest.approx(ref.maxae, rel=1e-9)
            assert m["r2"] == pytest.approx(ref.r2, rel=1e-9)


@needs_bench
def test_table_has_one_complete_row_per_model(tmp_path):
    rows = rm.identification_rows() if rm.MC_CASES.exists() else []
    sur = rm.surrogate_pairs()
    for (fam, output), d in sur.items():
        rows.append({"model": fam, "quantity": output, "unit": "deg" if output == "peak" else "s",
                     **rm.point_metrics(d["y"], d["y_hat"], d["sd"])})
    path = rm.write_table(rows, tmp_path / "t.tex")
    body = [ln for ln in path.read_text().splitlines() if ln.endswith("\\\\")][1:]  # skip header
    assert len(body) == len(rows)
    assert all(ln.count("&") == 8 for ln in body)


@pytest.mark.skipif(not (SIM / "virtual_nudge_001").exists(), reason="run the Step 3 experiment first")
def test_reconstruction_pairs_match_the_identification_figure():
    """Pooling both axes gives the RMS of the figure's per-axis errors, and the same 2-sigma share."""
    import sys
    sys.path.insert(0, str(EXP))
    import report_figures_twin as rft

    result, meta, truth, _ = rft.identify_virtual()
    per_axis = rft.reconstruction_metrics(result.reconstruction, truth)
    d = rm.reconstruction_pairs()
    m = rm.point_metrics(**d)
    pooled_rms = math.sqrt((per_axis["x"]["rms_deg"] ** 2 + per_axis["y"]["rms_deg"] ** 2) / 2)
    assert m["rmse"] == pytest.approx(pooled_rms, rel=1e-9)
    inside = (per_axis["x"]["inside_2sigma"] + per_axis["y"]["inside_2sigma"]) / 2
    assert m["coverage"] == pytest.approx(inside, abs=1e-9)
    assert 0.9 < m["r2"] <= 1.0  # the hidden swing is reconstructed, not just its mean
