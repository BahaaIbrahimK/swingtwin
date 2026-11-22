"""How a flown route is scored. One definition, used by the decision layer, the surrogate's
training data and the trade study (proposal, Sec. 6: delivery time = the time after which the
payload stays within 10 cm of the target and 2 deg of vertical).

Both simulators' truth tables have the columns ``theta_x``, ``theta_y`` (rad), ``payload_x``,
``payload_y`` (m), indexed or keyed by time ``t`` (s).

Coordination rule (Step 6), for when sensor noise is simulated: position-estimate noise keeps the
bead swinging 3-5 deg even in hover (Step 3), so the 2 deg tolerance is never met with noise and
``delivery_time`` would be ``inf``. The ambient swing exists before and after the move and is not
caused by the route. So:
- **delivery time** is evaluated on the **noise-free** response to the route;
- **peak swing** forecasts **include** the noise.

On hardware, the delivery tolerance must be set above the ambient swing level measured in P0.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

POSITION_TOL_M = 0.10
SWING_TOL_DEG = 2.0


def _time(truth: pd.DataFrame) -> np.ndarray:
    return truth["t"].to_numpy() if "t" in truth.columns else truth.index.to_numpy()


def total_swing_deg(truth: pd.DataFrame) -> np.ndarray:
    """Angle of the cable from the downward vertical, combining both axes (deg)."""
    tx, ty = np.tan(truth["theta_x"].to_numpy()), np.tan(truth["theta_y"].to_numpy())
    return np.degrees(np.arctan(np.hypot(tx, ty)))


def peak_swing_deg(truth: pd.DataFrame, t0: float = -math.inf, t1: float = math.inf) -> float:
    t = _time(truth)
    sel = (t >= t0) & (t <= t1)
    return float(total_swing_deg(truth)[sel].max())


def delivery_time(truth: pd.DataFrame, goal_xy, t_start: float,
                  pos_tol: float = POSITION_TOL_M, swing_tol_deg: float = SWING_TOL_DEG) -> float:
    """Seconds from ``t_start`` until the payload is, from then on, within ``pos_tol`` (horizontal)
    of the goal and within ``swing_tol_deg`` of vertical. ``inf`` if it never settles in the data."""
    t = _time(truth)
    after = t >= t_start
    dist = np.hypot(truth["payload_x"].to_numpy() - goal_xy[0],
                    truth["payload_y"].to_numpy() - goal_xy[1])
    ok = (dist <= pos_tol) & (total_swing_deg(truth) <= swing_tol_deg)
    ok_after, t_after = ok[after], t[after]
    if len(ok_after) == 0 or not ok_after[-1]:
        return math.inf
    bad = np.where(~ok_after)[0]
    settle_t = t_after[0] if len(bad) == 0 else t_after[bad[-1] + 1]
    return float(settle_t - t_start)
