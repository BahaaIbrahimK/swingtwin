"""The numbers the twin's report figures compute and annotate equal their stored sources.

These test the data extraction of experiments/report_figures_twin.py (no figure is drawn):
protocol windows, hover rotor speeds, the trade-study shaper designs, the Monte Carlo coverage and
errors, the thrust margin, and the in-process identification against identification.json."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "data" / "sim"

_spec = importlib.util.spec_from_file_location("report_figures_twin",
                                               REPO / "experiments" / "report_figures_twin.py")
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)

needs = pytest.mark.skipif(
    not all((SIM / d).exists() for d in ("virtual_nudge_001", "calibration_001",
                                         "identification_monte_carlo", "decision_trade_study")),
    reason="run the Step 3/4 and decision experiment scripts first")


@needs
def test_flight_phases_and_hover_rotor_speeds():
    d = rf.flight_overview_data()
    meta = d["meta"]
    t0 = float(meta.get("protocol_t0_cf_s", 0.0))
    expected = sorted((p, a + t0, b + t0) for p, ws in meta["protocol"]["windows"].items()
                      for a, b in ws)
    assert sorted(d["phases"]) == expected
    starts = [a for _, a, _ in d["phases"]]
    assert starts == sorted(starts) and d["phases"][0][0] == "settle"
    # hover rotor speed straight from the raw firmware columns (rpm, Crazyflie clock in ms)
    for flight, rpm in (("virtual_nudge_001", d["hover_rpm_payload"]),
                        ("calibration_001", d["hover_rpm_no_payload"])):
        m = json.loads((SIM / flight / "meta.json").read_text())
        (w0, w1), = m["protocol"]["windows"]["mass"]
        mot = pd.read_parquet(SIM / flight / "mot.parquet")
        t = mot.t_cf_ms / 1000.0 - float(m.get("protocol_t0_cf_s", 0.0))
        cols = [f"motor.m{i}_rpm" for i in range(1, 5)]
        raw = mot.loc[(t >= w0) & (t < w1), cols].replace(65535, np.nan).to_numpy(float)
        assert rpm == pytest.approx(np.nanmean(raw), rel=1e-9)
    assert d["hover_rpm_payload"] > d["hover_rpm_no_payload"]  # the payload's fingerprint


@needs
def test_frequency_ratios_are_the_stored_shaper_designs():
    t = rf.frequency_table()
    assert len(t) == 9
    assert sorted(t.mass_g.unique()) == [4.0, 6.5, 12.0]
    assert sorted(t.length_m.unique()) == [0.2, 0.3, 0.4]
    m_q = rf.load_config(rf.CONFIG).vehicle.mass
    for r in t.itertuples():
        d = json.loads((rf.CASES_DIR / f"{r.case}.json").read_text())["designs"]
        w = math.sqrt(rf.GRAVITY / r.length_m)
        assert r.ratio_closed_loop == pytest.approx(d["closed_loop"]["omega_n_rad_s"] / w, rel=1e-12)
        assert r.zeta_closed_loop == d["closed_loop"]["zeta"]
        assert r.ratio_ruler == pytest.approx(1.0, abs=1e-12)  # the ruler design is sqrt(g/L)
        # free support is sqrt(g (1 + mu) / L) with mu = m_p / m_q
        assert r.ratio_free_support == pytest.approx(math.sqrt(1 + 1e-3 * r.mass_g / m_q), rel=1e-9)
    assert not t[t.mass_g == 12.0].go.any() and t[t.mass_g < 12.0].go.all()


@needs
def test_monte_carlo_coverage_and_errors_equal_the_stored_summary():
    t = rf.mc_table()
    st = rf.mc_stats(t)
    summary = json.loads((rf.MC_DIR / "summary.json").read_text())
    for k, v in summary.items():
        assert st[k] == pytest.approx(v, rel=1e-12, abs=1e-15), k
    # the 95 % intervals drawn in the figure give the stored coverage flags
    assert (t.mass_covered_recomputed == t.mass_covered_95).all()
    assert (t.length_covered_recomputed == t.length_covered_95).all()
    assert (st["mass_covered"], st["length_covered"], st["n_cases"]) == (19, 20, 20)
    payload = rf.load_config(rf.CONFIG).payload
    assert np.allclose(t.mass_true_g, 1e3 * payload.mass)
    assert np.allclose(t.length_true_m, payload.cable_length)


@needs
def test_thrust_margin_curve_and_max_payload():
    m_q = rf.load_config(rf.CONFIG).vehicle.mass
    assert m_q == 0.047
    assert round(rf.max_payload_g(m_q), 2) == 6.77
    assert rf.max_payload_g(m_q) == pytest.approx(
        1e3 * (rf.F_MAX_N / (rf.N_MIN * rf.GRAVITY) - m_q - 2 * rf.THRUST_SIGMA_KG), rel=1e-12)
    # n at the trade-study payloads is the trade study's stored thrust_to_weight and verdict
    for case in ("m4g_L0.3m_D1m", "m6.5g_L0.3m_D1m", "m12g_L0.3m_D1m"):
        d = json.loads((rf.CASES_DIR / f"{case}.json").read_text())
        (n,) = rf.thrust_margin_curve(m_q, np.array([1e3 * d["mass"]]))
        assert n == pytest.approx(d["thrust"]["thrust_to_weight"], rel=1e-12)
        assert (n >= rf.N_MIN) == d["thrust"]["ok"]
        assert f"max payload {rf.max_payload_g(m_q):.2f} g" in d["thrust"]["reason"]
    n = rf.thrust_margin_curve(m_q, np.linspace(0, 14, 29))
    assert np.all(np.diff(n) < 0)


def test_live_metrics_on_a_known_track():
    """The live-twin grading (RMS, share inside 2 sigma, NIS windows) on a synthetic track."""
    t = np.round(np.arange(0.0, 10.0, 0.01), 2)
    truth = pd.DataFrame({"theta_x": np.zeros_like(t), "theta_y": np.zeros_like(t)},
                         index=pd.Index(t, name="t"))
    err = np.where(np.arange(len(t)) % 10 == 0, 0.05, 0.01)  # rad: 10 % of the rows beyond 2 sigma
    df = pd.DataFrame({"active": True, "theta_x": err, "theta_y": -err, "sigma_x": 0.02,
                       "sigma_y": 0.02, "nis_x": 1.0, "nis_y": 1.0, "nis_consistent": True},
                      index=truth.index)
    met = rf.live_metrics(df, truth, rho=0.3)
    graded = err[t >= 1.0]
    assert met["x"]["rms_deg"] == pytest.approx(math.degrees(math.sqrt(np.mean(graded**2))))
    assert met["x"]["inside_2sigma"] == pytest.approx(0.9, abs=0.002)
    assert met["nis_mean"] == 1.0 and met["nis_windows"] == len(graded) // 200
    assert met["nis_windows_inside"] == met["nis_windows"]
    assert rf.move_label((0.0, 0.0), {"x": 0.5, "y": 0.0, "duration_s": 1.5}) == "+x 0.50 m in 1.5 s"
    assert rf.move_label((0.5, 0.5), {"x": 0.0, "y": 0.0, "duration_s": 2.0}).startswith("diagonal 0.71")


@needs
def test_in_process_identification_equals_identification_json():
    """fig_identification_example re-runs identify_flight.py's identification; its annotated
    m_p, L and theta_x RMS must equal the stored identification.json."""
    result, meta, truth, calibration = rf.identify_virtual()
    stored = json.loads((SIM / "virtual_nudge_001" / "identification.json").read_text())
    num = rf.identification_numbers(result, meta)
    assert num["mass_g"] == pytest.approx(stored["payload_mass_g"], rel=1e-9)
    assert num["mass_std_g"] == pytest.approx(stored["payload_mass_std_g"], rel=1e-6)
    assert num["length_m"] == pytest.approx(stored["length_m"], rel=1e-9)
    assert num["length_95_m"] == pytest.approx(tuple(stored["length_95_m"]), rel=1e-6)
    assert calibration.kappa == pytest.approx(stored["calibration"]["kappa"], rel=1e-12)
    v = stored["validation_against_hidden_truth"]
    assert (num["true_mass_g"], num["true_length_m"]) == (v["true_payload_mass_g"],
                                                          v["true_cable_length_m"])
    met = rf.reconstruction_metrics(result.reconstruction, truth)
    assert met["x"]["rms_deg"] == pytest.approx(v["theta_x_rms_error_deg"], rel=1e-9)
