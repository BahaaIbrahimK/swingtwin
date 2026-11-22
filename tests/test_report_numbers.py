"""The report's derived numbers (criteria 3 and 4) recomputed from the stored results."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sim"
CLV = DATA / "decision_closed_loop" / "closed_loop_validation.json"
TRADE = DATA / "decision_trade_study" / "trade_study_results.csv"
HALF = DATA / "decision_trade_study_noise0.5" / "trade_study_results.csv"


def _mod():
    spec = importlib.util.spec_from_file_location("report_numbers",
                                                  ROOT / "experiments" / "report_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_clopper_pearson_known_values():
    m = _mod()
    lo, hi = m.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-4)  # textbook value
    lo, hi = m.clopper_pearson(5, 10)
    assert lo == pytest.approx(0.1871, abs=1e-4) and hi == pytest.approx(0.8129, abs=1e-4)


@pytest.mark.skipif(not CLV.exists(), reason="run experiments/decision_closed_loop.py first")
def test_criterion3_on_the_closed_loop_validation():
    c = _mod().criterion3(CLV)
    assert c["forecast_samples"] == 40 and c["realised_runs"] == 120
    assert c["inside"] + c["below"] + c["above"] == 120
    assert c["inside"] == 106 and c["passes_85_percent"]
    assert c["blocks_of_20_inside"] == [19, 18, 17, 18, 18, 16]


@pytest.mark.skipif(not (TRADE.exists() and HALF.exists()), reason="run the trade studies first")
def test_criterion4_matches_the_trade_study_write_up():
    m = _mod()
    met = {r["case"]: r["met"] for r in m.criterion4(TRADE)}
    assert met == {"m4g_L0.2m_D1m": False, "m6.5g_L0.2m_D1m": False, "m6.5g_L0.3m_D1m": False,
                   "m6.5g_L0.4m_D1m": True, "m6.5g_L0.3m_D0.5m": True, "m6.5g_L0.3m_D1.5m": False}
    half = {r["case"]: r["met"] for r in m.criterion4(HALF)}
    assert half == {"m6.5g_L0.2m_D1m": False, "m6.5g_L0.3m_D1m": True, "m6.5g_L0.4m_D1m": True}
