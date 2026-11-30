"""GO / NO-GO and the fastest safe route (proposal Sec. 2.2, Eqs. gonogo and timing).

GO needs both
  (1) thrust margin:  (m_q + m_p + 2 sigma_mp) g / F_max <= 1 / n_min,
      F_max = 4 x 0.2 N, the firmware's per-motor thrust cap (firmware_facts.md);
  (2) an admissible route: P(peak swing <= limit | belief) >= confidence and
      |a_cmd| <= a_max, among straight rest-to-rest moves of the given durations, unshaped or
      ZV/ZVD-shaped for ``design`` (the swing mode the twin believes in).
Among admissible routes the one with the smallest expected delivery time is chosen (ties: lower
P(exceed), then shorter command).

``decide`` only talks to a ``Forecaster`` (exact simulation or surrogate) and never looks inside
it. Every candidate is forecast with a generator seeded alike, so all candidates see the same
belief samples and noise (common random numbers) when the forecaster draws them in a fixed order.

Optional confirmation (``confirm_samples``): choosing the fastest route whose *estimated*
P(exceed) is within the limit favours candidates whose estimate came out low (selection bias,
"winner's curse"), so a candidate that passes is forecast again with ``confirm_samples``
independent samples (another seed) and is admissible only if that unbiased estimate passes too;
the decision reports the confirmation estimate.

Optional screening (``screen``: a cheap forecaster, e.g. the noise-free simulator, called once at
the belief mean): candidates whose nominal peak swing already exceeds the limit are rejected
without the full forecast (valid for confidence >= 0.5: such a route exceeds the limit in about
half of the outcomes or more), and the rest are forecast in order of nominal delivery time,
stopping once a forecast-admissible route is found and every remaining candidate is nominally
slower than it by more than ``screen_margin_s``. Without ``screen`` every candidate is forecast.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from twin_core.firmware.constants import FirmwareConstants
from twin_core.models.params import GRAVITY

from .api import Forecaster, PayloadBelief, SwingForecast
from .kinematics import peak_acceleration
from .routes import SHAPERS, RoundTripSpec, RouteSpec
from .shaping import ShaperDesign, free_support_design

F_MAX_N = 4 * FirmwareConstants().power.thrust_max  # 0.80 N: 4 motors x 0.2 N cap
SWING_LIMIT_DEG = 15.0
CONFIDENCE = 0.95
A_MAX = 2.0
N_MIN = 1.5
DEFAULT_DURATIONS = tuple(float(d) for d in np.round(np.arange(0.75, 4.01, 0.25), 2))


# ====================================================================== thrust margin
@dataclass(frozen=True)
class ThrustMargin:
    vehicle_mass: float  # kg, m_q
    payload_mass: float  # kg, believed m_p
    payload_mass_std: float  # kg, 1 sigma
    f_max: float = F_MAX_N
    n_min: float = N_MIN

    @property
    def design_weight_n(self) -> float:
        return (self.vehicle_mass + self.payload_mass + 2.0 * self.payload_mass_std) * GRAVITY

    @property
    def thrust_to_weight(self) -> float:
        """F_max over the weight with the payload at its mean + 2 sigma."""
        return self.f_max / self.design_weight_n

    @property
    def ok(self) -> bool:
        return self.design_weight_n / self.f_max <= 1.0 / self.n_min

    @property
    def max_payload_mass(self) -> float:
        """Largest believed payload mass (at this sigma) that still passes."""
        return self.f_max / (self.n_min * GRAVITY) - self.vehicle_mass - 2.0 * self.payload_mass_std

    def reason(self) -> str:
        verdict = ">=" if self.ok else "<"
        return (f"thrust margin: F_max / ((m_q + m_p + 2 sigma) g) = {self.f_max:.2f} N / "
                f"(({1e3 * self.vehicle_mass:.1f} + {1e3 * self.payload_mass:.2f} + 2 x "
                f"{1e3 * self.payload_mass_std:.2f}) g x g) = {self.thrust_to_weight:.3f} "
                f"{verdict} n_min = {self.n_min:.2f} (max payload "
                f"{1e3 * self.max_payload_mass:.2f} g)")


def thrust_margin(vehicle_mass: float, belief: PayloadBelief, f_max: float = F_MAX_N,
                  n_min: float = N_MIN) -> ThrustMargin:
    return ThrustMargin(vehicle_mass, belief.mass, belief.mass_std, f_max, n_min)


# ====================================================================== candidates and decision
@dataclass
class Candidate:
    route: RouteSpec
    peak_accel_mps2: float
    accel_ok: bool
    evaluated: bool = False
    p_exceed: float = math.nan
    swing_p50_deg: float = math.nan
    swing_p95_deg: float = math.nan
    expected_delivery_s: float = math.nan
    p95_delivery_s: float = math.nan
    nominal_peak_swing_deg: float = math.nan  # from the screen (belief mean), if screened
    nominal_delivery_s: float = math.nan
    confirm_p_exceed: float = math.nan  # independent confirmation forecast, if requested
    confirm_swing_p95_deg: float = math.nan
    release_swing_p50_deg: float = math.nan  # round trip: swing during the hold at B
    release_swing_p95_deg: float = math.nan
    used_fallback: bool = False  # forecast by the fallback (out of the fast model's domain)
    admissible: bool = False
    reason: str = ""
    forecast: SwingForecast | None = field(default=None, repr=False)

    def row(self) -> dict:
        r = self.route
        return {"shaper": r.shaper, "duration_s": r.duration, "total_duration_s": r.total_duration,
                "omega_n": r.omega_n, "zeta": r.zeta, "peak_accel_mps2": self.peak_accel_mps2,
                "accel_ok": self.accel_ok, "evaluated": self.evaluated,
                "p_exceed": self.p_exceed, "swing_p50_deg": self.swing_p50_deg,
                "swing_p95_deg": self.swing_p95_deg,
                "expected_delivery_s": self.expected_delivery_s,
                "p95_delivery_s": self.p95_delivery_s,
                "nominal_peak_swing_deg": self.nominal_peak_swing_deg,
                "nominal_delivery_s": self.nominal_delivery_s,
                "confirm_p_exceed": self.confirm_p_exceed,
                "confirm_swing_p95_deg": self.confirm_swing_p95_deg,
                "release_swing_p50_deg": self.release_swing_p50_deg,
                "release_swing_p95_deg": self.release_swing_p95_deg,
                "used_fallback": self.used_fallback,
                "admissible": self.admissible, "reason": self.reason}


@dataclass
class Decision:
    """``route`` is the route to fly, set only on GO. ``best`` is the best admissible candidate
    whatever the thrust margin says (shown to the operator, never flown on NO-GO)."""

    go: bool
    reasons: list[str]
    route: RouteSpec | None
    p_exceed: float
    expected_delivery_s: float
    p95_delivery_s: float
    thrust: ThrustMargin
    design: ShaperDesign | None
    candidates: list[Candidate]
    settings: dict
    belief: PayloadBelief
    best: Candidate | None = None

    @property
    def chosen(self) -> Candidate | None:
        return self.best if self.go else None

    def table(self) -> pd.DataFrame:
        df = pd.DataFrame([c.row() for c in self.candidates])
        df["best"] = [c is self.best for c in self.candidates]
        df["chosen"] = [self.go and c is self.best for c in self.candidates]
        return df

    def summary(self) -> dict:
        """JSON-friendly record of the decision (what the operator and the log see)."""
        r = self.route
        b = self.best
        return {
            "go": self.go, "reasons": self.reasons,
            "best_admissible": None if b is None else {
                "shaper": b.route.shaper, "duration_s": b.route.duration,
                "p_exceed": _num(b.p_exceed), "confirm_p_exceed": _num(b.confirm_p_exceed),
                "expected_delivery_s": _num(b.expected_delivery_s),
                "p95_delivery_s": _num(b.p95_delivery_s),
                "release_swing_p50_deg": _num(b.release_swing_p50_deg),
                "release_swing_p95_deg": _num(b.release_swing_p95_deg)},
            "route": None if r is None else {
                "start": list(r.start), "goal": list(r.goal), "duration_s": r.duration,
                "shaper": r.shaper, "omega_n_rad_s": r.omega_n, "zeta": r.zeta,
                "yaw_rad": r.yaw_rad, "total_duration_s": r.total_duration,
                "peak_accel_mps2": peak_acceleration(r), "kind": r.kind,
                **({"via": list(r.via), "hold_s": r.hold_s,
                    "release_window_s": list(r.release_window)} if r.kind == "round_trip"
                   else {})},
            "p_exceed": _num(self.p_exceed), "expected_delivery_s": _num(self.expected_delivery_s),
            "p95_delivery_s": _num(self.p95_delivery_s),
            "thrust_to_weight": self.thrust.thrust_to_weight, "thrust_ok": self.thrust.ok,
            "max_payload_mass_g": 1e3 * self.thrust.max_payload_mass,
            "design": None if self.design is None else self.design.as_dict(),
            "belief": asdict(self.belief), "settings": self.settings,
            "n_candidates": len(self.candidates),
            "n_forecast": sum(c.evaluated for c in self.candidates),
        }

    def flight_plan(self) -> dict | None:
        """The return arrow: what ``fly_route.py`` uploads (Poly4D pieces, ascending float
        coefficients, at most 31) plus the decision record. None unless the decision is GO."""
        if not self.go or self.route is None:
            return None
        pieces = self.route.poly4d_pieces()
        return {"format": "swingtwin.flight_plan/1", "decision": self.summary(),
                "pieces": [{"duration": p.duration, "x": list(p.x), "y": list(p.y),
                            "z": list(p.z), "yaw": list(p.yaw)} for p in pieces]}


def _num(x: float):
    return None if x is None or not math.isfinite(x) else float(x)


def mean_belief(belief: PayloadBelief) -> PayloadBelief:
    """The belief collapsed onto its mean (for a nominal, single-sample screen)."""
    return PayloadBelief(belief.mass, 0.0, belief.length, 0.0, belief.damping, 0.0)


def _score(c: Candidate, f: SwingForecast, limit: float, confidence: float) -> None:
    c.evaluated, c.forecast = True, f
    c.p_exceed = f.p_exceed(limit)
    c.swing_p50_deg = f.swing_quantile(0.5)
    c.swing_p95_deg = f.swing_quantile(0.95)
    d = np.asarray(f.delivery_time_s, dtype=float)
    c.expected_delivery_s = float(np.mean(d)) if np.all(np.isfinite(d)) else math.inf
    c.p95_delivery_s = f.delivery_quantile(0.95)
    rel = getattr(f, "release_swing_deg", None)
    if rel is not None and len(rel):
        c.release_swing_p50_deg = float(np.quantile(rel, 0.5))
        c.release_swing_p95_deg = float(np.quantile(rel, 0.95))
    if c.p_exceed > (1.0 - confidence) + 1e-12:
        c.reason = (f"P(peak swing > {limit:g} deg) = {c.p_exceed:.3f} > "
                    f"{1.0 - confidence:.3f}")
    elif not math.isfinite(c.expected_delivery_s):
        c.reason = "payload does not settle (10 cm, 2 deg) within the forecast horizon"
    else:
        c.admissible, c.reason = True, "admissible"


def _better(a: Candidate, b: Candidate | None) -> bool:
    if b is None:
        return True
    return (a.expected_delivery_s, a.p_exceed, a.route.total_duration) < \
        (b.expected_delivery_s, b.p_exceed, b.route.total_duration)


def decide(belief: PayloadBelief, start, goal, forecaster: Forecaster, *,
           vehicle_mass: float, swing_limit_deg: float = SWING_LIMIT_DEG,
           confidence: float = CONFIDENCE, a_max: float = A_MAX, n_min: float = N_MIN,
           f_max: float = F_MAX_N, durations=DEFAULT_DURATIONS, shapers=SHAPERS,
           design: ShaperDesign | None = None, n_samples: int = 32, seed: int = 0,
           evaluate_when_no_go: bool = True, screen: Forecaster | None = None,
           screen_margin_s: float = 0.05, confirm_samples: int | None = None,
           confirm_forecaster: Forecaster | None = None, fallback: Forecaster | None = None,
           yaw_rad: float = 0.0, hold_s: float | None = None) -> Decision:
    """Decide GO / NO-GO and the fastest admissible route from ``start`` to ``goal``.

    ``design`` is the swing mode the shapers are built for; by default the free-support formula
    from the belief (``shaping.free_support_design``). ``vehicle_mass`` is m_q (config or
    calibration).

    Fast forecasters (a surrogate): pass the exact simulator as ``confirm_forecaster`` (the
    candidate about to be chosen is re-checked by it with ``confirm_samples`` independent
    samples) and as ``fallback`` (candidates whose forecast flags out-of-domain samples are
    forecast by it instead).

    Round trip (``hold_s`` given): every candidate flies ``start`` -> ``goal`` (point B), holds
    ``hold_s`` there and flies back to ``start`` with the same shaper and leg duration
    (``RoundTripSpec``); the peak swing covers the whole trip and the delivery time is the time
    until the payload has settled back at ``start``."""
    if not 0.5 <= confidence < 1.0:
        raise ValueError("confidence must be in [0.5, 1)")
    shapers = tuple(shapers)
    if any(s not in SHAPERS for s in shapers):
        raise ValueError(f"shapers must be among {SHAPERS}")
    if design is None and any(s != "none" for s in shapers):
        design = free_support_design(belief, vehicle_mass)
    tm = thrust_margin(vehicle_mass, belief, f_max, n_min)
    settings = {"swing_limit_deg": swing_limit_deg, "confidence": confidence, "a_max": a_max,
                "n_min": n_min, "f_max_n": f_max, "durations": [float(d) for d in durations],
                "shapers": list(shapers), "n_samples": n_samples, "seed": seed,
                "vehicle_mass_kg": vehicle_mass, "screened": screen is not None,
                "confirm_samples": confirm_samples,
                "forecaster": type(forecaster).__name__,
                "confirm_forecaster": type(confirm_forecaster or forecaster).__name__
                if confirm_samples else None,
                "fallback": type(fallback).__name__ if fallback is not None else None,
                "task": "one_way" if hold_s is None else "round_trip", "hold_s": hold_s}

    candidates = []
    for shaper in shapers:
        for d in durations:
            w = design.omega_n if shaper != "none" else None
            z = design.zeta if shaper != "none" else 0.0
            route = (RouteSpec(tuple(start), tuple(goal), float(d), shaper, w, z, yaw_rad)
                     if hold_s is None else
                     RoundTripSpec(tuple(start), tuple(goal), float(d), shaper, w, z, yaw_rad,
                                   float(hold_s)))
            acc = peak_acceleration(route)
            c = Candidate(route, acc, acc <= a_max + 1e-9)
            if not c.accel_ok:
                c.reason = f"peak commanded acceleration {acc:.2f} > a_max {a_max:g} m/s^2"
            candidates.append(c)

    reasons = [] if tm.ok else [tm.reason()]
    if tm.ok or evaluate_when_no_go:
        _evaluate(candidates, belief, forecaster, swing_limit_deg, confidence, n_samples, seed,
                  screen, screen_margin_s, confirm_samples, confirm_forecaster, fallback)
    else:
        for c in candidates:
            if c.accel_ok:
                c.reason = "not evaluated (NO-GO on thrust margin)"

    best = None  # the fastest admissible candidate; with confirmation it is the confirmed one
    for c in candidates:
        if c.admissible and (not confirm_samples or math.isfinite(c.confirm_p_exceed)) \
                and _better(c, best):
            best = c
    if best is None and not (tm.ok or evaluate_when_no_go):
        reasons.append("routes not evaluated (NO-GO on the thrust margin)")
    elif best is None:
        reasons.append(f"no admissible route: none of {len(candidates)} candidates keeps "
                       f"P(peak swing <= {swing_limit_deg:g} deg) >= {confidence:g} with "
                       f"|a| <= {a_max:g} m/s^2")
    go = tm.ok and best is not None
    if go:
        p = best.confirm_p_exceed if math.isfinite(best.confirm_p_exceed) else best.p_exceed
        reasons.append(f"GO: {tm.reason()}; route {best.route.shaper} in {best.route.duration:g} s, "
                       f"P(exceed) = {p:.3f}, E[delivery] = {best.expected_delivery_s:.2f} s")
    chosen = best if go else None
    return Decision(go, reasons, chosen.route if chosen else None,
                    (chosen.confirm_p_exceed if math.isfinite(chosen.confirm_p_exceed)
                     else chosen.p_exceed) if chosen else math.nan,
                    chosen.expected_delivery_s if chosen else math.nan,
                    chosen.p95_delivery_s if chosen else math.nan,
                    tm, design, candidates, settings, belief, best)


CONFIRM_SEED_OFFSET = 1_000_003  # the confirmation draws independent samples


def _select(c, forecaster, fallback, belief, limit, confidence, n_samples, seed) -> None:
    """Selection forecast. A forecast that flags out-of-domain samples (a surrogate's
    ``out_of_domain`` mask) is replaced by the ``fallback`` forecaster's, when one is given."""
    f = forecaster.forecast(c.route, belief, n_samples, np.random.default_rng(seed))
    if fallback is not None and np.any(getattr(f, "out_of_domain", False)):
        f = fallback.forecast(c.route, belief, n_samples, np.random.default_rng(seed))
        c.used_fallback = True
    _score(c, f, limit, confidence)


def _confirmed(c, forecaster, belief, limit, confidence, seed, confirm) -> bool:
    """Independent confirmation of a candidate that passed selection (lazy: called only for the
    candidate that would be chosen). False, with the reason, if it fails."""
    if not confirm:
        return True
    f = forecaster.forecast(c.route, belief, confirm,
                            np.random.default_rng(seed + CONFIRM_SEED_OFFSET))
    c.confirm_p_exceed = f.p_exceed(limit)
    c.confirm_swing_p95_deg = f.swing_quantile(0.95)
    if c.confirm_p_exceed > (1.0 - confidence) + 1e-12:
        c.admissible = False
        # with early rejection only a prefix was flown, and its estimate is biased high
        how = (f"the first {len(f.peak_swing_deg)} of {confirm} independent samples (stopped: "
               f"the limit can no longer be met)" if getattr(f, "stopped_early", False)
               else f"{confirm} independent samples")
        c.reason = (f"failed confirmation: P(peak swing > {limit:g} deg) = "
                    f"{c.confirm_p_exceed:.3f} on {how}")
        return False
    return True


def _evaluate(candidates, belief, forecaster, limit, confidence, n_samples, seed, screen,
              margin, confirm=None, confirm_forecaster=None, fallback=None) -> None:
    live = [c for c in candidates if c.accel_ok]
    checker = confirm_forecaster or forecaster
    if screen is None:
        for c in live:
            _select(c, forecaster, fallback, belief, limit, confidence, n_samples, seed)
        best = None
        for c in sorted((c for c in live if c.admissible),
                        key=lambda c: (c.expected_delivery_s, c.p_exceed, c.route.total_duration)):
            if best is not None:
                c.reason = "admissible on selection; not confirmed (slower than the chosen route)"
            elif _confirmed(c, checker, belief, limit, confidence, seed, confirm):
                best = c
        return
    nominal = mean_belief(belief)
    for c in live:
        f = screen.forecast(c.route, nominal, 1, np.random.default_rng(seed))
        c.nominal_peak_swing_deg = float(np.max(f.peak_swing_deg))
        d = np.asarray(f.delivery_time_s, dtype=float)
        c.nominal_delivery_s = float(d[0]) if len(d) else math.inf
        if c.nominal_peak_swing_deg > limit:
            c.reason = (f"screened out: nominal peak swing {c.nominal_peak_swing_deg:.1f} deg > "
                        f"{limit:g} deg")
    order = sorted((c for c in live if not c.reason),
                   key=lambda c: (c.nominal_delivery_s, c.route.total_duration))
    best = None
    for c in order:
        if best is not None and c.nominal_delivery_s > best.expected_delivery_s + margin:
            c.reason = (f"not forecast: nominal delivery {c.nominal_delivery_s:.2f} s is slower "
                        f"than the chosen route's {best.expected_delivery_s:.2f} s")
            continue
        _select(c, forecaster, fallback, belief, limit, confidence, n_samples, seed)
        if not c.admissible:
            continue
        if not _better(c, best):
            c.reason = "admissible on selection; not confirmed (slower than the chosen route)"
        elif _confirmed(c, checker, belief, limit, confidence, seed, confirm):
            if best is not None:
                best.reason = "admissible; superseded by a faster confirmed route"
            best = c
