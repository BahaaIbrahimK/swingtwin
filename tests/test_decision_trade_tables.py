"""The trade-study tables must give the right reason for a NO-GO (thrust vs no admissible route)."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _study():
    spec = importlib.util.spec_from_file_location(
        "decision_trade_study", ROOT / "experiments" / "decision_trade_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(case, t_w, go_by_strategy):
    return [{"case": case, "mass_g": 4.0, "length_m": 0.3, "distance_m": 1.0, "strategy": s,
             "go": go, "thrust_to_weight": t_w, "monte_carlo": False,
             "nominal_duration_s": 2.5, "nominal_delivery_s": 2.8, "nominal_peak_swing_deg": 8.0}
            for s, go in go_by_strategy.items()]


def test_case_verdict_separates_thrust_from_no_admissible_route(tmp_path):
    study = _study()
    # the fixed row's "go" is the thrust check, the twin rows' "go" is their decision
    results = pd.DataFrame(
        _rows("ok", 1.58, {"fixed": True, "unshaped": False, "zv_cl": True, "zvd_cl": False})
        + _rows("none", 1.58, {"fixed": True, "unshaped": False, "zv_cl": False, "zvd_cl": False})
        + _rows("heavy", 1.37, {"fixed": False, "unshaped": False, "zv_cl": False, "zvd_cl": False}))
    summary = {"n_samples": 40, "delivery_samples": 8, "confirm_samples": 100,
               "limits_grid_at_1m_s": {}}
    path = tmp_path / "tables.md"
    study.write_tables(results, summary, path)
    heads = {line.split(":")[0][3:]: line for line in path.read_text(encoding="utf-8").splitlines()
             if line.startswith("## ")}
    assert heads["ok"].endswith("(T/W 1.580, GO)")
    assert heads["none"].endswith("(T/W 1.580, NO-GO: no admissible route)")
    assert heads["heavy"].endswith("(T/W 1.370, NO-GO on thrust)")


def test_headline_choice_names_the_no_go_reason():
    spec = importlib.util.spec_from_file_location(
        "decision_trade_report", ROOT / "experiments" / "decision_trade_report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    row = {"noisy_twin_strategy": None, "noisy_twin_T_s": None}
    assert report.choice_label({**row, "thrust_to_weight": 1.368}) == "NO-GO on thrust"
    assert report.choice_label({**row, "thrust_to_weight": 1.58}) == "NO-GO: no admissible route"
    assert report.choice_label({"noisy_twin_strategy": "zvd_cl", "noisy_twin_T_s": 3.0,
                                "thrust_to_weight": 1.5}) == "zvd_cl 3.00 s"
