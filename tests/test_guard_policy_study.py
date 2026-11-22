"""The swing-guard policy study: its scores and paired statistics, and the report's figure data
and table, which must equal the stored summary (experiments/guard_policy_study.py,
experiments/report_figures_twin.py)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "data" / "sim" / "guard_policy_study"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gps = load("guard_policy_study", REPO / "experiments" / "guard_policy_study.py")
rf = load("report_figures_twin", REPO / "experiments" / "report_figures_twin.py")
needs = pytest.mark.skipif(not (STUDY / "summary.json").exists(),
                           reason="run experiments/guard_policy_study.py first")


def test_total_swing_combines_both_axes_and_is_nan_when_slack():
    assert gps.total_swing((0.0, 0.0)) == 0.0
    assert gps.total_swing((10.0, 0.0)) == pytest.approx(10.0)
    t = math.tan(math.radians(10.0))
    assert gps.total_swing((10.0, 10.0)) == pytest.approx(math.degrees(math.atan(math.hypot(t, t))))
    assert math.isnan(gps.total_swing((None, None))) and math.isnan(gps.total_swing(None))


def test_arrival_is_the_time_from_which_the_drone_stays_near_the_target():
    t = np.arange(6) * 0.5
    assert gps.arrival_time(t, np.array([0.5, 0.3, 0.05, 0.2, 0.05, 0.0])) == 2.0  # left, came back
    assert gps.arrival_time(t, np.zeros(6)) == 0.0
    assert gps.arrival_time(t, np.array([0.5, 0.05, 0.05, 0.05, 0.05, 0.3])) == math.inf


def synthetic_runs():
    """Two move times, 8 seeds: hold adds 10 deg and never arrives; slow removes 1 deg in 6 seeds."""
    rows = []
    for move_s in (1.5, 2.0):
        for seed in range(8):
            base = 20.0 + seed
            for policy, peak, arrive, acts in (
                    ("none", base, 1.8, 0), ("hold", base + 10.0, math.inf, 1),
                    ("slow", base - (1.0 if seed < 6 else 0.0), 1.8, int(seed < 6))):
                rows.append({"policy": policy, "seed": seed, "move_s": move_s,
                             "peak_swing_deg": peak, "time_above_limit_s": 0.5, "arrive_s": arrive,
                             "final_error_m": 0.02, "guard_actions": acts,
                             "first_action_s": 1.0 if acts else math.nan,
                             "ambient_at_move_deg": 9.0, "ambient_end_deg": 9.5,
                             "slack_fraction": 0.0})
    return pd.DataFrame(rows)


def test_summary_handles_runs_that_never_arrive():
    s = gps.summarize(synthetic_runs())
    assert s["1.5s/hold"]["arrived_fraction"] == 0.0
    assert s["1.5s/hold"]["arrive_s_median"] == math.inf
    assert s["1.5s/none"]["arrived_fraction"] == 1.0 and s["1.5s/none"]["arrive_s_median"] == 1.8
    assert s["2s/slow"]["guard_actions_mean"] == pytest.approx(0.75)


def test_paired_differences_are_per_seed():
    p = gps.paired(synthetic_runs())
    hold, slow = p["1.5s/hold-none"], p["1.5s/slow-none"]
    assert hold["peak_swing_diff_deg_median"] == pytest.approx(10.0)
    assert hold["peak_swing_diff_deg_ci95"] == pytest.approx([10.0, 10.0])
    assert (hold["seeds_higher_peak"], hold["seeds_lower_peak"]) == (8, 0)
    assert hold["arrived_policy"] == 0 and hold["arrived_none"] == 8
    assert slow["n_acted"] == 6 and slow["seeds_lower_peak"] == 6
    assert slow["peak_swing_diff_deg_median"] == pytest.approx(-1.0)
    assert slow["peak_swing_diff_deg_median_acted"] == pytest.approx(-1.0)
    assert slow["wilcoxon_p"] == pytest.approx(2 / 2**6)  # exact two-sided, 6 of 6 lower
    assert slow["arrive_diff_s_median_both_arrived"] == 0.0


@needs
def test_stored_study_is_complete_and_its_paired_statistics_reproduce():
    summary = json.loads((STUDY / "summary.json").read_text())
    runs = pd.read_csv(STUDY / "runs.csv")
    assert len(runs) == summary["seeds"] * len(summary["move_times_s"]) * len(gps.POLICIES)
    assert set(runs.policy) == set(gps.POLICIES)
    # the same seed is the same flight until the guard acts: identical hover for every policy
    hover = runs.pivot_table(index=["move_s", "seed"], columns="policy",
                             values="hover_peak_swing_deg")
    assert np.allclose(hover.to_numpy(), hover[["none"]].to_numpy())
    again = gps.paired(runs)
    for key, v in summary["paired"].items():
        assert again[key]["peak_swing_diff_deg_median"] == pytest.approx(
            v["peak_swing_diff_deg_median"])
        assert again[key]["seeds_lower_peak"] == v["seeds_lower_peak"]
    # the guard never acts with the policy 'none', and the ambient stays below the limit
    assert (runs[runs.policy == "none"].guard_actions == 0).all()
    assert runs.ambient_end_deg.max() < summary["limit_deg"]


@needs
def test_report_figure_data_and_table_equal_the_summary(tmp_path):
    d = rf.guard_policy_data()
    s = d["summary"]
    for (move_s, policy), diffs in d["diffs"].items():
        pr = s["paired"][f"{move_s:g}s/{policy}-none"]
        assert len(diffs) == s["seeds"]
        assert np.median(diffs) == pytest.approx(pr["peak_swing_diff_deg_median"])
    table = rf.guard_policy_table(s, tmp_path / "tab.tex").read_text(encoding="utf-8")
    slow = s["paired"]["1.5s/slow-none"]
    assert f"${slow['peak_swing_diff_deg_median']:+.1f}^\\circ$" in table
    assert f"{slow['seeds_lower_peak']}/{slow['seeds_higher_peak']}" in table
    assert f"{s['results']['1.5s/none']['peak_swing_deg_median']:.1f}$^\\circ$" in table
    assert table.count(r"\\") == 1 + 3 * len(s["move_times_s"])  # header + one row per policy
