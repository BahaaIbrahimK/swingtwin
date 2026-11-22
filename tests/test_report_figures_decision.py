"""The numbers the decision/surrogate report figures show equal their stored sources.

``experiments/report_figures_decision.py`` reads (or re-flies) every number it draws; these tests
check its data extraction against independent reads of the stored results and against the values
quoted in docs/decision/trade_study.md and docs/surrogate/surrogate_report.md. No pixels are
compared. The raw data are git-ignored, so a test skips when its source is missing.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "data" / "sim"
TS, TS_HALF, CL = (SIM / "decision_trade_study", SIM / "decision_trade_study_noise0.5",
                   SIM / "decision_closed_loop")
SUR_RES = ROOT / "docs" / "surrogate" / "results"


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"source data missing: {missing}")


@pytest.fixture(scope="module")
def rf():
    spec = importlib.util.spec_from_file_location(
        "report_figures_decision", ROOT / "experiments" / "report_figures_decision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cands():
    _need(TS / "all_candidates.csv")
    return pd.read_csv(TS / "all_candidates.csv")


def _row(df, case, strategy, T):
    g = df[(df.case == case) & (df.strategy == strategy) & np.isclose(df.duration_s, T)]
    assert len(g) == 1
    return g.iloc[0]


# ----------------------------------------------------------------------------- B9 design residual
def test_design_residual_numbers(rf, cands):
    d = rf.design_residual_data()
    assert d["T_s"] == 2.0 and len(d["cases"]) == 9
    for c in d["cases"]:
        for k in ("zv_cl", "zv_formula", "zv_ruler"):
            assert c["residual_deg"][k] == _row(cands, c["case"], k, 2.0).nominal_residual_deg
    by = {c["case"]: c for c in d["cases"]}
    # trade_study.md section 4.5
    r = by["m6.5g_L0.4m_D1m"]["residual_deg"]
    assert [round(r[k], 2) for k in ("zv_cl", "zv_formula", "zv_ruler")] == [0.67, 2.14, 1.77]
    pct = [round(by[f"m{m}g_L{L}m_D1m"]["cl_vs_ruler_pct"]) for m in (4, 6.5, 12)
           for L in (0.2, 0.3, 0.4)]
    assert pct == [-10, -40, -63, -5, -35, -62, 2, -7, -27]
    assert [c["go_thrust"] for c in d["cases"]] == [True] * 6 + [False] * 3


# ----------------------------------------------------------------------------- B7 delivery
def test_trade_delivery_numbers(rf):
    _need(TS / "trade_study_results.csv", TS_HALF / "trade_study_results.csv",
          ROOT / "docs" / "decision" / "trade_study_headline.csv")
    d = rf.trade_delivery_data()
    head = pd.read_csv(ROOT / "docs" / "decision" / "trade_study_headline.csv")
    verdict = {c["case"]: c["verdict"] for c in d["assumed"]}
    assert verdict == {
        "m4g_L0.2m_D1m": "GO", "m4g_L0.3m_D1m": "no admissible route",
        "m4g_L0.4m_D1m": "no admissible route", "m6.5g_L0.2m_D1m": "GO",
        "m6.5g_L0.3m_D1m": "GO", "m6.5g_L0.4m_D1m": "GO", "m12g_L0.2m_D1m": "thrust NO-GO",
        "m12g_L0.3m_D1m": "thrust NO-GO", "m12g_L0.4m_D1m": "thrust NO-GO"}
    # no fixed duration at the assumed noise (summary.json: noisy limit NaN), 2.5 s at half noise
    assert math.isnan(json.loads((TS / "summary.json").read_text())
                      ["limits_grid_at_1m_s"]["go"]["noisy"])
    assert all(math.isnan(c["delivery_s"]["fixed"]) for c in d["assumed"])
    assert {c["fixed_T_s"] for c in d["half"]} == {
        json.loads((TS_HALF / "summary.json").read_text())["limits_grid_at_1m_s"]["go"]["noisy"]}
    for noise, label in (("assumed", "assumed"), ("half", "0.5 x position noise")):
        h = head[head.noise == label].set_index("case")
        res = pd.read_csv((TS if noise == "assumed" else TS_HALF) / "trade_study_results.csv")
        for c in d[noise]:
            for k, v in c["delivery_s"].items():  # every bar is the stored expected delivery
                stored = res[(res.case == c["case"]) & (res.strategy == k)].expected_delivery_s
                assert (math.isnan(v) and stored.isna().all()) or v == stored.iloc[0]
            if c["verdict"] != "GO":
                continue
            hr = h.loc[c["case"]]
            assert c["twin_choice"] == hr.noisy_twin_strategy
            assert c["twin_delivery_s"] == pytest.approx(hr.noisy_twin_delivery_s, abs=1e-12)
            if noise == "half":
                assert c["gain_vs_fixed_pct"] == pytest.approx(hr.noisy_gain_vs_fixed_pct,
                                                               abs=1e-9)
    assert [round(c["gain_vs_fixed_pct"], 1) for c in d["half"]] == [13.2, 22.9, 35.6]
    a = {c["case"]: c for c in d["assumed"]}
    assert round(a["m6.5g_L0.3m_D1m"]["twin_delivery_s"], 2) == 3.58
    assert round(a["m6.5g_L0.4m_D1m"]["twin_delivery_s"], 2) == 3.76
    assert all(c["spread_pct"] < 3.0 for c in d["assumed"] if c["verdict"] == "GO")


# ----------------------------------------------------------------------------- B8 noise floor
def test_noise_floor_numbers(rf, cands):
    _need(TS_HALF / "all_candidates.csv", TS_HALF / "extra_forecasts.json")
    d = rf.noise_floor_data()
    case = "m6.5g_L0.3m_D1m"
    for T, y in zip(d["nominal"]["duration_s"], d["nominal"]["peak_deg"]):
        assert y == _row(cands, case, "unshaped", T).nominal_peak_swing_deg
    a = d["assumed"]
    for T, p50, p95, se in zip(a["duration_s"], a["p50_deg"], a["p95_deg"], a["stopped_early"]):
        r = _row(cands, case, "unshaped", T)
        assert (p50, p95, se) == (r.swing_p50_deg, r.swing_p95_deg, bool(r.stopped_early))
    assert a["duration_s"].tolist() == [2.25, 2.5, 2.75, 3.0, 3.25, 3.5]
    assert a["stopped_early"].tolist() == [True, True, False, False, True, False]
    # half noise: one fully forecast candidate + the status quo's selection forecasts
    h = d["half"]
    assert h["duration_s"].tolist() == [2.0, 2.25, 2.5, 2.75]
    extra = json.loads((TS_HALF / "extra_forecasts.json").read_text())
    for T, p95 in zip(h["duration_s"][:3], h["p95_deg"][:3]):
        assert p95 == extra[f"{case}|{float(T)}|select"]["swing_p95_deg"]
    assert h["stopped_early"].tolist() == [True, True, False, False]
    # the early-stop inference (p_exceed > 0.05 <=> stopped) holds on every stored candidate
    for df in (cands, pd.read_csv(TS_HALF / "all_candidates.csv")):
        ev = df[df.evaluated & df.monte_carlo.astype(bool)]
        assert ((ev.p_exceed > 0.05 + 1e-12) == ev.stopped_early.astype(bool)).all()
    # the annotated gap at the longest fully forecast move (trade_study.md: median 10.3-11.9)
    ok = ~a["stopped_early"]
    T = a["duration_s"][ok].max()
    assert T == 3.5
    gap = a["p50_deg"][a["duration_s"] == T][0] - d["nominal"]["peak_deg"][
        d["nominal"]["duration_s"] == T][0]
    assert round(gap, 1) == 6.5


# ----------------------------------------------------------------------------- B6 frontier
def test_trade_frontier_numbers(rf, cands):
    d = rf.trade_frontier_data()
    assert set(d) == {"m6.5g_L0.3m_D1m", "m6.5g_L0.4m_D1m"}
    for cid, per in d.items():
        for k, r in per.items():
            g = cands[(cands.case == cid) & (cands.strategy == k) & cands.accel_ok
                      & cands.nominal_peak_swing_deg.notna()].sort_values("duration_s")
            assert np.array_equal(r["delivery_s"], g.nominal_delivery_s.to_numpy())
            assert np.array_equal(r["peak_deg"], g.nominal_peak_swing_deg.to_numpy())
            full = cands[(cands.case == cid) & (cands.strategy == k) & cands.evaluated
                         & ~cands.stopped_early.astype(bool)]
            assert sorted(r["noisy_p95_deg"]) == sorted(full.swing_p95_deg)
            assert r["chosen"].sum() == 1  # every twin strategy found a route in these cases
    # every strategy's choice sits just under the limit (trade_study.md 4.2)
    for per in d.values():
        for r in per.values():
            assert 13.5 < r["noisy_p95_deg"][r["chosen"]][0] <= 15.0


# ----------------------------------------------------------------------------- B4 decision example
def test_decision_example_numbers(rf):
    _need(CL / "decision_candidates.csv", CL / "closed_loop_validation.json")
    d = rf.decision_example_data()
    v = json.loads((CL / "closed_loop_validation.json").read_text())
    assert (d["chosen_shaper"], d["chosen_duration_s"]) == ("none", 3.25)
    assert d["chosen_p_confirm"] == v["decision"]["p_exceed"] == 0.05
    assert d["chosen_expected_delivery_s"] == v["decision"]["expected_delivery_s"]
    assert round(d["chosen_expected_delivery_s"], 2) == 3.42
    assert d["n_candidates"] == v["decision"]["n_candidates"] == 42
    assert d["n_forecast"] == v["decision"]["n_forecast"] == 18
    assert (d["n_samples"], d["confirm_samples"]) == (40, 100)
    f = d["failed_confirmation"]
    # trade_study.md 6: five faster candidates passed 40 samples and failed at 12.5-25 %
    assert len(f) == 5
    assert (f.p_exceed == 0.05).all()
    assert f.confirm_p_exceed.min() == 0.125 and f.confirm_p_exceed.max() == 0.25
    assert (f.expected_delivery_s < d["chosen_expected_delivery_s"]).all()


# ----------------------------------------------------------------------------- B5 closed loop
def test_closed_loop_numbers(rf):
    _need(CL / "closed_loop_validation.json",
          CL / "closed_loop_validation_unconfirmed_120runs.json")
    d = rf.closed_loop_data()
    c, u = d["confirmed"], d["unconfirmed"]
    assert (c["realised_k"], c["realised_n"], c["realised_p"]) == (9, 120, 0.075)
    assert c["realised_p"] == c["stored_realised_p"]
    assert c["realised_ci"] == pytest.approx(c["stored_ci"], abs=1e-12)
    assert [round(x, 3) for x in c["realised_ci"]] == [0.035, 0.138]
    assert (u["realised_k"], u["realised_n"], u["realised_p"]) == (18, 120, 0.15)
    assert u["realised_ci"] == pytest.approx(u["stored_ci"], abs=1e-12)
    assert (c["route"], u["route"]) == ("plain 3.25 s", "ZVD 1.75 s")
    assert c["forecast_p_exceed"] == u["forecast_p_exceed"] == 0.05
    assert (c["selection_k"], c["selection_n"]) == (2, 40)
    assert d["realised_delivery_s"] == 3.42


def test_closed_loop_rerun_cache_matches_stored(rf):
    """The cached re-flight (same seeds) reproduces what closed_loop_validation.json stores."""
    path = rf.CACHE / "closed_loop_recomputed.json"
    _need(CL / "closed_loop_validation.json", path)
    v = json.loads((CL / "closed_loop_validation.json").read_text())
    rc = rf.closed_loop_data(json.loads(path.read_text()))["recomputed"]
    assert (rc["confirm_k"], rc["confirm_n"]) == (5, 100)
    assert rc["confirm_p_exceed"] == v["forecast"]["p_exceed"]
    assert rc["confirm_p95_deg"] == pytest.approx(v["forecast"]["confirm_swing_p95_deg"],
                                                  abs=1e-9)
    assert rc["forecast_expected_delivery_s"] == pytest.approx(
        v["forecast"]["expected_delivery_s"], abs=1e-12)
    assert [rc["forecast_delivery_s"].min(), rc["forecast_delivery_s"].max()] == \
        pytest.approx(v["forecast"]["delivery_range_s"], abs=1e-12)
    assert rc["realised_delivery_s"] == v["realised"]["delivery_time_noise_free_s"]


# ----------------------------------------------------------------------------- B3 / B2 surrogate
def test_surrogate_pareto_numbers(rf):
    _need(SUR_RES / "speed_accuracy.csv", SUR_RES / "summary.json")
    d = rf.surrogate_pareto_data()
    op = json.loads((SUR_RES / "summary.json").read_text())["operating_point"]
    assert (d["chosen_family"], d["chosen_n"]) == (op["family"], op["n_train"]) == ("gp", 640)
    assert d["chosen_rmse_peak"] == pytest.approx(op["rmse_peak"], rel=1e-12)
    assert d["chosen_decision_s"] == pytest.approx(op["decision_s"], rel=1e-12)
    assert (round(d["chosen_rmse_peak"], 2), round(d["chosen_decision_s"], 2)) == (0.32, 0.44)
    assert round(d["exact_decision_s_1core"]) == 22615
    assert set(d["table"].family) == {"poly", "rbf", "gp", "mlp"}


def test_surrogate_parity_numbers(rf):
    _need(SIM / "surrogate" / "design.parquet", SIM / "surrogate" / "forecaster.pkl",
          SUR_RES / "model_comparison.csv", SUR_RES / "speed_accuracy.csv")
    d = rf.surrogate_parity_data()
    mc = pd.read_csv(SUR_RES / "model_comparison.csv")
    gp = mc[mc.model == "gp"].set_index(["shaper", "output"]).rmse
    for s, r in d["shapers"].items():
        assert r["n"] == {"none": 100, "zv": 160, "zvd": 160}[s]
        for o in ("peak", "delivery"):
            assert r[f"rmse_{o}"] == pytest.approx(gp[(s, o)], rel=1e-12)
    sa = pd.read_csv(SUR_RES / "speed_accuracy.csv")
    g640 = sa[(sa.family == "gp") & (sa.n_train == 640)].iloc[0]
    assert d["pooled_rmse_peak"] == pytest.approx(g640.rmse_peak, abs=1e-5)
    assert d["pooled_rmse_delivery"] == pytest.approx(g640.rmse_delivery, abs=1e-5)


# ----------------------------------------------------------------------------- B1 shaping example
def test_shaping_example_equals_trade_study_screen(rf, cands):
    """The three noise-free flights flown for the figure score exactly like the trade study's
    noise-free screen of the same candidates (6.5 g on 0.30 m, 1 m in 2 s)."""
    _need(TS / "cases" / "m6.5g_L0.3m_D1m.json")
    case = json.loads((TS / "cases" / "m6.5g_L0.3m_D1m.json").read_text())
    d = rf.shaping_example_data()
    assert d["omega_n"] == pytest.approx(case["designs"]["closed_loop"]["omega_n_rad_s"],
                                         rel=1e-12)
    assert d["zeta"] == pytest.approx(case["designs"]["closed_loop"]["zeta"], rel=1e-12)
    for shaper, key in (("none", "unshaped"), ("zv", "zv_cl"), ("zvd", "zvd_cl")):
        r, row = d["routes"][shaper], _row(cands, "m6.5g_L0.3m_D1m", key, 2.0)
        assert r["peak_swing_deg"] == pytest.approx(row.nominal_peak_swing_deg, rel=1e-9)
        assert r["delivery_s"] == pytest.approx(row.nominal_delivery_s, abs=1e-9)
        assert r["total_duration_s"] == pytest.approx(row.total_duration_s, rel=1e-12)
        assert r["peak_accel_mps2"] == pytest.approx(row.peak_accel_mps2, rel=1e-3)
        # the plotted signed in-plane swing carries the whole swing (straight move along x)
        assert r["out_of_plane_max_deg"] < 1e-6
    shown = [(round(d["routes"][s]["peak_swing_deg"], 1), round(d["routes"][s]["delivery_s"], 2))
             for s in ("none", "zv", "zvd")]
    assert shown == [(17.0, 3.46), (9.3, 2.73), (6.1, 3.05)]


# ----------------------------------------------------------------------------- the figures draw
def test_figures_draw_from_stored_data(rf, tmp_path, monkeypatch):
    """Smoke test: the stored-data figures render (into a temporary folder)."""
    _need(TS / "trade_study_results.csv", TS_HALF / "trade_study_results.csv",
          CL / "decision_candidates.csv", SUR_RES / "speed_accuracy.csv")
    import report_style

    monkeypatch.setattr(report_style, "OUT", tmp_path)
    report_style.apply()
    nums = rf.fig_trade_delivery()
    assert [round(c["gain_vs_fixed_pct"], 1) for c in nums["half"]] == [13.2, 22.9, 35.6]
    rf.fig_design_residual()
    rf.fig_noise_floor()
    rf.fig_trade_frontier()
    rf.fig_decision_example()
    rf.fig_surrogate_pareto()
    rf.fig_closed_loop_validation(rf.closed_loop_data())  # without the re-flown runs
    names = {p.stem for p in tmp_path.glob("*.pdf")}
    assert names == {"fig_trade_delivery", "fig_design_residual", "fig_noise_floor",
                     "fig_trade_frontier", "fig_decision_example", "fig_surrogate_pareto",
                     "fig_closed_loop_validation"}
