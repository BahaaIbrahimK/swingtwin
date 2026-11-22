"""Find the analysis windows of a free flight (one flown by hand in SwingSim, or any flight without
a protocol): the steady-hover window for the payload mass, and the span for the swing fit.

Rules (all on logged data only: the ``kin`` block and the commands with Crazyflie timestamps):
  * the hover window starts at least ``settle_s`` (6 s, the Step 2 rule) after the take-off plan
    ends (take-off command time + its duration);
  * it lies between commanded moves: no go_to plan may run in it, nor in the ``after_move_s``
    following one (the swing and the position loop must have calmed down);
  * the estimated speed, smoothed over ``smooth_s`` (2 s), stays below ``v_max`` (0.10 m/s) and
    the smoothed altitude spans at most ``2 z_band`` (0.08 m). Hovering is never still: with the
    assumed in-flight noise (Loco-like position error) the drone wanders, and the 2 s-smoothed speed
    of a steady hover measured p95 0.047 m/s, max 0.062 m/s, altitude span <= 0.039 m over 4 s,
    while a commanded nudge moves at >= 0.3 m/s. The thresholds sit ~2x away from both;
  * it is at least ``min_hover_s`` (4 s) long; the first qualifying stretch is used, capped at
    ``max_hover_s``;
  * the swing-analysis span runs from the hover window's start to the landing command (or the
    first stop / emergency stop / last sample), as the identification needs both the steady part
    and any commanded nudges.

The result uses the window names of ``FlightProtocol`` so ``identify_flight`` reads it directly:
``mass`` = [hover window], ``free_swing`` = [(hover end, analysis end)]; ``hover`` and
``analysis`` are stored too for clarity. Times are seconds on the Crazyflie clock.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from twin_core.sensors.log_schema import to_si

SETTLE_S = 6.0  # WORKLOG Step 2: windows start >= 6 s after a load change (take-off included)
MIN_HOVER_S = 4.0


class NoHoverWindow(ValueError):
    pass


@dataclass(frozen=True)
class FlightWindows:
    takeoff_s: float  # take-off command (Crazyflie clock, s)
    hover: tuple[float, float]
    analysis: tuple[float, float]

    def as_protocol_windows(self) -> dict:
        return {"mass": [list(self.hover)], "free_swing": [[self.hover[1], self.analysis[1]]],
                "hover": [list(self.hover)], "analysis": [list(self.analysis)],
                "settle": [[self.takeoff_s, self.hover[0]]]}


def _ok(commands, kinds):
    return [c for c in commands if c.get("type") in kinds and c.get("result", 0) in (0, True)]


def detect_windows(kin_raw: pd.DataFrame, commands: list[dict], settle_s: float = SETTLE_S,
                   min_hover_s: float = MIN_HOVER_S, max_hover_s: float = 10.0,
                   v_max: float = 0.10, z_band: float = 0.04, smooth_s: float = 2.0,
                   after_move_s: float = 3.0) -> FlightWindows:
    kin = to_si("kin", kin_raw)
    t = kin.index.to_numpy()
    takeoffs = _ok(commands, {"takeoff"})
    if not takeoffs:
        raise NoHoverWindow("no accepted take-off command in the flight")
    to = takeoffs[0]
    t_to = to["t_cf_ms"] / 1000.0
    t_start = t_to + float(to.get("duration_s", 0.0)) + settle_s
    enders = [c["t_cf_ms"] / 1000.0 for c in commands
              if c.get("type") in ("land", "stop", "emergency_stop", "disarm")
              and c["t_cf_ms"] / 1000.0 > t_to]
    t_end = min(enders) if enders else float(t[-1])
    if t_end - t_start < min_hover_s:
        raise NoHoverWindow(f"the flight ends {t_end - t_to:.1f} s after take-off; a hover "
                            f"window needs {t_start - t_to + min_hover_s:.1f} s")

    # smoothed estimated speed and the motion-free mask
    dt = float(np.median(np.diff(t)))
    n = max(1, int(round(smooth_s / dt)))
    vel = kin[["vx", "vy", "vz"]].rolling(n, center=True, min_periods=1).mean().to_numpy()
    speed = np.linalg.norm(vel, axis=1)
    free = (t >= t_start) & (t <= t_end) & (speed < v_max)
    for c in _ok(commands, {"go_to", "hold"}):
        t0 = c["t_cf_ms"] / 1000.0
        free &= ~((t >= t0) & (t <= t0 + float(c.get("duration_s", 0.0)) + after_move_s))

    z = kin.z.rolling(n, center=True, min_periods=1).mean().to_numpy()
    i = 0
    while i < len(t):
        if not free[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and free[j + 1] and t[j + 1] - t[i] <= max_hover_s:
            j += 1
        seg = slice(i, j + 1)
        if t[j] - t[i] >= min_hover_s and np.ptp(z[seg]) <= 2 * z_band:
            hover = (float(t[i]), float(t[j]))
            return FlightWindows(t_to, hover, (hover[0], t_end))
        i = j + 1
    raise NoHoverWindow(f"no {min_hover_s:.0f} s stretch of steady hover (speed < {v_max} m/s, "
                        f"no commanded move) between {t_start:.1f} s and {t_end:.1f} s")
