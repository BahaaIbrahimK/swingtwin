"""The numbers drawn by experiments/report_figures_surrogate.py equal their stored sources."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUR = ROOT / "data" / "sim" / "surrogate"
RES = ROOT / "docs" / "surrogate" / "results"
needs_design = pytest.mark.skipif(not (SUR / "design.parquet").exists(),
                                  reason="run experiments/surrogate_generate_data.py first")
needs_model = pytest.mark.skipif(not (SUR / "forecaster.pkl").exists(),
                                 reason="run experiments/surrogate_study.py first")


def _mod():
    spec = importlib.util.spec_from_file_location(
        "report_figures_surrogate", ROOT / "experiments" / "report_figures_surrogate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_design
def test_flown_designs_are_latin_hypercubes_with_the_reported_maximin_distance():
    from twin_core.surrogate.doe import is_latin, min_pairwise_distance

    m = _mod()
    for shaper, n, phi in (("none", 500, 0.092), ("zv", 800, 0.177)):
        U = m.unit_design(shaper)
        assert U.shape[0] == n and is_latin(U)
        assert 0.0 <= U.min() and U.max() <= 1.0
        assert min_pairwise_distance(U) == pytest.approx(phi, abs=5e-4)  # surrogate_report.md §3
    assert len(m.unit_design("zv", "test")) == 160 and len(m.unit_design("zv", "train")) == 640


def test_learning_curves_end_at_the_reported_test_errors():
    m = _mod()
    d = m.learning_data()
    c = d["curves"]
    gp = c[c.family == "gp"]
    at_max = gp.loc[gp.groupby(["shaper", "output"]).n_eff.idxmax()].set_index(["shaper", "output"])
    mc = pd.read_csv(RES / "model_comparison.csv")
    for _, row in mc[mc.model == "gp"].iterrows():
        # with all training rows every repetition is the deployed model's test error, up to the
        # optimiser of each refit (differences of a few 1e-6 relative)
        assert at_max.loc[(row.shaper, row.output), "median"] == pytest.approx(row.rmse, rel=1e-4)
    raw = pd.read_csv(RES / "learning_curves.csv")
    sel = raw[(raw.shaper == "zv") & (raw.output == "peak") & (raw.family == "poly") & (raw.n == 200)]
    row = c[(c.shaper == "zv") & (c.output == "peak") & (c.family == "poly") & (c.n_eff == 200)].iloc[0]
    assert row["median"] == pytest.approx(np.median(sel.rmse)) and row["count"] == d["n_reps"] == 3


@needs_model
def test_ard_length_scales_are_those_of_the_deployed_gps():
    d = _mod().ard_data()
    ls = {k: dict(zip(v["names"], v["length_scales"])) for k, v in d.items()}
    # values quoted in docs/surrogate/surrogate_report.md (ARD table)
    assert ls[("none", "peak")]["distance_m"] == pytest.approx(1.5, abs=0.05)
    assert ls[("zvd", "peak")]["design_zeta"] == pytest.approx(543, abs=0.5)
    assert ls[("zvd", "delivery")]["distance_m"] == pytest.approx(0.8, abs=0.05)
    for v in d.values():
        assert np.all(v["length_scales"] > 0) and len(v["length_scales"]) == len(v["names"])


def test_operating_characteristic_is_the_binomial_test_of_decide():
    m = _mod()
    d = m.oc_data([0.05, 0.10])

    def cdf(k, n, p):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

    assert (d["k_select"], d["k_confirm"]) == (2, 5)  # floor(0.05 n) exceedances allowed
    assert d["select"][1] == pytest.approx(cdf(2, 40, 0.10))
    assert d["both"][0] == pytest.approx(cdf(2, 40, 0.05) * cdf(5, 100, 0.05))
    assert d["se_at_5pct"][40] == pytest.approx(math.sqrt(0.05 * 0.95 / 40))


def test_gaussian_crps_matches_its_closed_form_and_a_numerical_integral():
    from scipy.integrate import quad
    from scipy.stats import norm

    m = _mod()
    assert m._crps_gauss(0.0, 0.0, 1.0) == pytest.approx(2 * norm.pdf(0) - 1 / math.sqrt(math.pi))
    y, mu, sd = 0.7, 0.2, 0.5  # CRPS = integral of (F(x) - 1{x >= y})^2 dx
    num = quad(lambda x: norm.cdf(x, mu, sd) ** 2, -10, y)[0] + quad(
        lambda x: (1 - norm.cdf(x, mu, sd)) ** 2, y, 10)[0]
    assert m._crps_gauss(y, mu, sd) == pytest.approx(num, rel=1e-6)


def test_metrics_table_holds_every_model_and_marks_the_best_of_each_metric(tmp_path):
    m = _mod()
    df = m.metrics_table_data()
    assert set(df.model) == {"mean baseline", "poly", "rbf", "mlp", "gp"} and len(df) == 30
    tex = m.write_metrics_table(df, tmp_path / "t.tex").read_text(encoding="utf-8")
    zvd_peak = df[(df.shaper == "zvd") & (df.output == "peak") & (df.model != "mean baseline")]
    best_rmse = zvd_peak.set_index("model").rmse.idxmin()
    assert best_rmse == "mlp"  # the one output where the MLP beats the GP (surrogate_report.md §5)
    assert "\\textbf{" + f"{zvd_peak.set_index('model').loc['mlp', 'rmse']:.3f}" + "}" in tex


@needs_design
@needs_model
def test_gp_uncertainty_scores_agree_with_the_stored_test_errors():
    m = _mod()
    d = m.gp_uncertainty_data()
    t = d["table"].set_index(["shaper", "output"])
    mc = pd.read_csv(RES / "model_comparison.csv")
    for _, row in mc[mc.model == "gp"].iterrows():
        assert t.loc[(row.shaper, row.output), "rmse"] == pytest.approx(row.rmse, rel=1e-9)
    # surrogate_report.md: 89-97 % of the test errors within 2 sigma
    assert t.cover2.min() == pytest.approx(0.8875, abs=1e-3) and t.cover2.max() == pytest.approx(0.97)
    assert np.all(t.crps < t.rmse)  # CRPS of a calibrated forecast lies below its RMSE
