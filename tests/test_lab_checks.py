"""The pass/fail logic of experiments/lab_checks.py (the radio parts need the real drone)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lab_checks", REPO / "experiments" / "lab_checks.py")
lc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lc)


def test_point_stats_still_drone_at_the_mark_passes():
    rng = np.random.default_rng(0)
    xyz = np.array([1.0, 2.0, 0.05]) + rng.normal(0, 0.01, (1000, 3))
    s = lc.point_stats(xyz, 100.0, truth=(1.0, 2.0, 0.0))
    assert s["pass_std"] and s["pass_drift"] and s["pass_truth"]
    assert s["error_xy"] == pytest.approx(0.0, abs=0.005)
    assert s["error"][2] == pytest.approx(0.05, abs=0.005)


def test_point_stats_flags_noise_drift_and_offset():
    t = np.linspace(0, 10, 1000)[:, None]
    noisy = lc.point_stats(np.random.default_rng(1).normal(0, 0.08, (1000, 3)), 100.0)
    assert not noisy["pass_std"]
    drifting = lc.point_stats(np.hstack([0.02 * t, 0 * t, 0 * t]), 100.0)  # 20 cm in 10 s
    assert not drifting["pass_drift"] and drifting["drift"][0] == pytest.approx(0.16, abs=0.01)
    off = lc.point_stats(np.zeros((500, 3)) + [0.2, 0.0, 0.0], 100.0, truth=(0, 0, 0))
    assert not off["pass_truth"] and off["error_xy"] == pytest.approx(0.2)


def test_distance_check_uses_5cm_or_5_percent():
    assert lc.distance_check([0, 0, 0], [1.03, 0, 0], 1.0)["pass"]
    assert not lc.distance_check([0, 0, 0], [1.07, 0, 0], 1.0)["pass"]
    d = lc.distance_check([0, 0, 0], [0, 2.09, 0], 2.0)  # limit 10 cm at 2 m
    assert d["pass"] and d["error_m"] == pytest.approx(0.09) and d["limit_m"] == pytest.approx(0.10)
    assert lc.distance_check([0, 0, 0], [0.6, 0.8, 0], 1.0)["estimated_m"] == pytest.approx(1.0)


def test_rpm_alias_for_older_firmware_and_logbook_stores_the_twins_name():
    import sys
    sys.path.insert(0, str(REPO / "experiments" / "flight_scripts"))
    import fly_protocol as fp

    class Toc:
        def __init__(self, names):
            self.names = set(names)

        def get_element_by_complete_name(self, n):
            return object() if n in self.names else None

    class Cf:
        def __init__(self, names):
            self.log = type("L", (), {"toc": Toc(names)})()

    old = Cf([f"rpm.m{i}" for i in range(1, 5)] + ["acc.x"])
    new = Cf([f"motor.m{i}_rpm" for i in range(1, 5)] + [f"rpm.m{i}" for i in range(1, 5)])
    assert fp.resolve_log_name(old, "motor.m2_rpm") == "rpm.m2"
    assert fp.resolve_log_name(new, "motor.m2_rpm") == "motor.m2_rpm"   # the new name wins
    assert fp.resolve_log_name(old, "acc.x") == "acc.x"
    assert fp.resolve_log_name(object(), "motor.m1_rpm") == "motor.m1_rpm"  # simulator facade
    book = fp.Logbook()
    book.alias = {f"motor.m{i}_rpm": f"rpm.m{i}" for i in range(1, 5)}
    cb = book.callback("mot")
    data = {f"rpm.m{i}": 17000 + i for i in range(1, 5)}
    data.update({k: 3.9 for k in ("pm.vbat",)})
    cb(1000, data, None)
    assert book.rows["mot"][0][1:5] == [17001, 17002, 17003, 17004]


def _guard_setup(points):
    import sys
    sys.path.insert(0, str(REPO / "experiments" / "flight_scripts"))
    import fly_protocol as fp

    stops = []
    cf = type("Cf", (), {"supervisor": type("S", (), {"send_emergency_stop": lambda self: stops.append(1)})()})()
    book = fp.Logbook()
    feed = iter(points)

    def fake_sleep(dt):  # each 50 ms step brings one new estimate
        p = next(feed, None)
        if p is not None:
            book.rows["kin"].append([0, *p, 0.0, 0.0, 0.0])

    return fp, cf, book, fake_sleep, stops


def test_safety_monitor_is_quiet_in_normal_flight():
    pts = [(0.01 * (k % 3), 0.0, 0.5 + 0.004 * k) for k in range(200)]  # cm noise, slow climb
    fp, cf, book, sl, stops = _guard_setup(pts)
    guarded = fp.make_guarded_sleep(cf, book, sl, 0.0, 0.0, 1.5)
    guarded(5.0)
    assert stops == [] and not [c for c in book.commands if c["type"] == "safety_stop"]


@pytest.mark.parametrize("bad, reason", [((0.6, 0.0, 1.0), "jumped"),          # 0.6 m in one sample
                                         ((1.3, 0.0, 1.0), "from the take-off"),  # left the zone
                                         ((0.0, 0.0, 2.4), "high")])             # above target + 0.8
def test_safety_monitor_cuts_the_motors(bad, reason):
    if reason != "jumped":  # approach gradually, so that only the zone rule fires
        steps = 40
        pts = [(0, 0, 1.0)] + [tuple(b * (k + 1) / steps + (1.0 if i == 2 else 0) * (1 - (k + 1) / steps)
                                     for i, b in enumerate(bad)) for k in range(steps)]
    else:
        pts = [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0), bad]
    fp, cf, book, sl, stops = _guard_setup(pts)
    guarded = fp.make_guarded_sleep(cf, book, sl, 0.0, 0.0, 1.5)
    with pytest.raises(fp.SafetyStop, match=reason):
        guarded(5.0)
    assert stops == [1]
    assert book.commands[-1]["type"] == "safety_stop"


def test_plausibility_refuses_frozen_or_absurd_estimates():
    import sys
    sys.path.insert(0, str(REPO / "experiments" / "flight_scripts"))
    import fly_protocol as fp

    fp.check_plausible([(0.10, -0.20, 0.74), (0.11, -0.19, 0.75)])          # a real desk estimate
    with pytest.raises(RuntimeError, match="frozen"):
        fp.check_plausible([(0.0, 0.0, 33.1)] * 100)                         # flight 2 of 2026-11-29
    with pytest.raises(RuntimeError, match="implausible"):
        fp.check_plausible([(0.1, 0.2, 33.1)] * 100)
    with pytest.raises(RuntimeError, match="implausible"):
        fp.check_plausible([(6.0, 0.2, 0.7)] * 100)


def test_anchor_geometry_needs_spread_in_xy_and_height():
    box = {i: {"position": [x, y, z], "valid": True, "active": True}
           for i, (x, y, z) in enumerate(((-2, -2, 0.2), (2, -2, 2.5), (2, 2, 0.2), (-2, 2, 2.5),
                                          (-2, -2, 2.5), (2, -2, 0.2), (2, 2, 2.5), (-2, 2, 0.2)))}
    g = lc.anchor_geometry(box)
    assert g["pass"] and g["n_valid"] == 8 and g["centre"] == pytest.approx([0, 0, 1.35])
    flat = {i: {**a, "position": a["position"][:2] + [2.0]} for i, a in box.items()}
    assert not lc.anchor_geometry(flat)["pass_z"]
    few = {i: box[i] for i in range(3)}
    assert not lc.anchor_geometry(few)["pass_count"]
    invalid = {i: {**a, "valid": False} for i, a in box.items()}
    assert lc.anchor_geometry(invalid)["n_valid"] == 0 and not math.isnan(len(invalid))
