"""Live dashboard of the trip: measured data and the twin's predictions side by side, with the
error between them (AE 541 expo requirement), fed by ``twin_core.live_trip.TripTwin``.

Layout
  header      title, the set-up, the trip phase and clock
  stat tiles  swing now, peak this trip (vs the forecast), position tracking, twin-sensor agreement
  charts      (one time axis, t = 0 at the trip start)
              swing angle: live estimate +-2 sigma inside the pre-flight forecast band, the limit
              body acceleration along the trip: IMU vs the twin's one-step prediction, the error
              position along the trip: Loco vs the uploaded reference and the forecast path
  cards       Decision, Twin health, Swing guard (status = dot + word, never colour alone)

Colours: report green / orange and a teal (#008f94) checked with the dataviz palette validator;
teal and green never share a chart (too close to tell apart side by side). Hairline grid and
axes, legends outside the data.

The window runs in its own process (matplotlib must own its thread; a slow redraw never delays
the radio thread): ``Dashboard.put`` only queues a message and drops it when the queue is full.
``DashboardView`` draws into any figure, so ``render_png`` makes the same picture after a flight.
"""

from __future__ import annotations

import math
from collections import deque
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # weight fallbacks

# series
TEAL, GREEN, ORANGE = "#008f94", "#006633", "#eb6834"
# inks and surfaces
INK, INK2, MUTED = "#191919", "#666666", "#9c9c9c"
GRID, AXIS, CARD, EDGE = "#e7e7e7", "#c2c2c2", "#f6f7f6", "#e3e5e3"
# status (reserved; always with a word)
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d",
          "neutral": "#9c9c9c"}
FONT = ["Segoe UI", "Arial", "DejaVu Sans"]
WINDOW_S = 30.0


def _fmt(v, nd=1, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.{nd}f}{unit}"


class DashboardView:
    def __init__(self, fig, title: str = "SwingTwin  ·  live digital twin",
                 window_s: float | None = WINDOW_S):
        import matplotlib as mpl

        mpl.rcParams.update({"font.family": FONT, "axes.unicode_minus": False})
        self.fig = fig
        self.title = title
        self.window_s = window_s
        self.setup: dict = {}
        self.t0: float | None = None
        self.samples: deque = deque(maxlen=None if window_s is None else int(window_s * 40))
        self.guard_events: list = []
        self.last: dict = {}
        self.peak = None  # largest swing estimate since the trip started
        fig.patch.set_facecolor("white")
        L, R = 0.075, 0.655
        self.ax_sw = fig.add_axes([L, 0.545, R - L, 0.19])
        self.ax_acc = fig.add_axes([L, 0.318, R - L, 0.155], sharex=self.ax_sw)
        self.ax_pos = fig.add_axes([L, 0.090, R - L, 0.155], sharex=self.ax_sw)

    # ------------------------------------------------------------------ messages
    def apply(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "setup":
            self.setup = msg
        elif kind == "trip_start":
            self.t0 = msg["t0"]
            self.peak = None
        elif kind == "guard":
            self.guard_events.append(msg)
        elif kind == "sample":
            self.samples.append(msg)
            self.last = msg
            if self.t0 is not None and msg["t"] >= self.t0 and msg.get("swing_deg") is not None:
                self.peak = max(self.peak or 0.0, msg["swing_deg"])

    # ------------------------------------------------------------------ helpers
    def _time(self, t: float) -> float:
        if self.t0 is not None:
            return t - self.t0
        return t - (self.samples[-1]["t"] if self.samples else 0.0)

    def _axes(self, ax, title: str, ylabel: str, legend_handles, bottom: bool):
        ax.set_facecolor("white")
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="semibold", pad=7)
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
        ax.grid(True, color=GRID, lw=0.6, ls="-")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, colors=INK2, length=0, pad=4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
            ax.spines[s].set_linewidth(0.8)
        ax.tick_params(labelbottom=bottom)
        if bottom:
            ax.set_xlabel("Time since the trip started (s)", fontsize=8.5, color=INK2)
        if legend_handles:
            leg = ax.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                            ncol=len(legend_handles), frameon=False, fontsize=8,
                            handlelength=1.8, columnspacing=1.2, borderaxespad=0.2)
            for t in leg.get_texts():
                t.set_color(INK2)

    def _phases(self, ax, label: bool = False):
        tl = self.setup.get("timeline")
        if self.t0 is None or not tl:
            return
        spans = [(0.0, tl["out_end"], "out to B"), (tl["out_end"], tl["back_start"], "hold at B"),
                 (tl["back_start"], tl["end"], "back")]
        for i, (a, b, name) in enumerate(spans):
            if b - a < 1e-6:
                continue
            ax.axvspan(a, b, color="#eef3ef" if i != 1 else "#f8f3ee", lw=0, zorder=0)
            if label:
                ax.text(0.5 * (a + b), 0.95, name, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=7.5, color=INK2)

    def _tile(self, x, y, w, h, label, value, sub, status=None):
        from matplotlib.patches import FancyBboxPatch

        f = self.fig
        f.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                        transform=f.transFigure, facecolor=CARD, edgecolor=EDGE,
                                        lw=0.8, zorder=0))
        f.text(x + 0.012, y + h - 0.016, label, fontsize=8.5, color=INK2, va="top")
        f.text(x + 0.012, y + 0.033, value, fontsize=19, color=INK, va="bottom",
               fontweight="semibold")
        f.text(x + 0.012, y + 0.011, sub, fontsize=7.8, color=INK2, va="bottom")
        if status:
            self._status(x + w - 0.012, y + h - 0.016, status[0], status[1], align="right")

    def _status(self, x, y, level, word, align="left", bold=False):
        """A status: a coloured dot and its word (the word carries the meaning)."""
        f = self.fig
        weight = "semibold" if bold else "normal"
        if align == "right":
            t = f.text(x, y, word, fontsize=8.6, color=INK, va="top", ha="right",
                       fontweight=weight)
            x0 = self._left_edge(t)
            f.text(x0 - 0.009, y, "●", fontsize=8.5, va="top", ha="right",
                   color=STATUS[level])
            return t
        f.text(x, y, "●", fontsize=8.5, va="top", ha="left", color=STATUS[level])
        return f.text(x + 0.011, y, word, fontsize=8.6, color=INK, va="top", ha="left",
                      fontweight=weight)

    def _left_edge(self, text) -> float:
        """Left edge of a drawn text in figure coordinates."""
        r = self.fig.canvas.get_renderer()
        bb = text.get_window_extent(renderer=r)
        return self.fig.transFigure.inverted().transform((bb.x0, bb.y0))[0]

    def _card(self, x, y, w, h, title, rows):
        """A section card: title and (label, value, status) rows; status = level or None."""
        from matplotlib.patches import FancyBboxPatch

        f = self.fig
        f.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                        transform=f.transFigure, facecolor=CARD, edgecolor=EDGE,
                                        lw=0.8, zorder=0))
        f.text(x + 0.014, y + h - 0.020, title, fontsize=10, color=INK, va="top",
               fontweight="semibold")
        f.lines.append(_hline(f, x + 0.014, x + w - 0.014, y + h - 0.047))
        yy = y + h - 0.062
        for label, value, level in rows:
            f.text(x + 0.014, yy, label, fontsize=8.6, color=INK2, va="top")
            if level:
                self._status(x + w - 0.014, yy, level, value, align="right", bold=True)
            else:
                f.text(x + w - 0.014, yy, value, fontsize=8.6, color=INK, va="top", ha="right",
                       fontweight="semibold")
            yy -= ROW

    # ------------------------------------------------------------------ drawing
    def draw(self) -> None:
        import numpy as np
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        f = self.fig
        for t in list(f.texts):
            t.remove()
        f.patches.clear()
        f.lines.clear()

        S = list(self.samples)
        t = np.array([self._time(s["t"]) for s in S]) if S else np.array([])

        def col(key):
            return np.array([np.nan if s.get(key) is None else s[key] for s in S], float)

        x_hi = max(t.max() if len(t) else 0.0, 1.0)
        x_lo = (max(x_hi - self.window_s, t.min()) if self.window_s and len(t)
                else (t.min() if len(t) else x_hi - WINDOW_S))
        band = self.setup.get("band")
        limit = self.setup.get("limit_deg")
        trip = self.t0 is not None
        tl = self.setup.get("timeline") or {}
        in_trip = (t >= 0) & (t <= tl.get("end", math.inf)) if trip and len(t) else np.zeros(len(t), bool)

        # ---------------------------------------------------------- header
        f.text(0.035, 0.962, self.title, fontsize=15, color=INK, fontweight="semibold", va="top")
        f.text(0.035, 0.925, self.setup.get("subtitle", ""), fontsize=9, color=INK2, va="top")
        L = self.last
        phase = {"before": "Hover before the trip", "out": "Out to B", "hold": "Holding at B",
                 "back": "Back to the box", "after": "Trip complete"}.get(L.get("phase"), "Waiting")
        clock = f"t = {x_hi:.1f} s" if trip and len(t) else "trip not started"
        f.text(0.965, 0.962, phase, fontsize=11, color=INK, fontweight="semibold", va="top",
               ha="right")
        f.text(0.965, 0.925, clock, fontsize=9, color=INK2, va="top", ha="right")
        f.lines.append(_hline(f, 0.035, 0.965, 0.900, color=EDGE))

        # ---------------------------------------------------------- stat tiles
        sw, sg = (col("swing_deg"), col("sigma_deg")) if len(t) else (np.array([]), np.array([]))
        now = L.get("swing_deg")
        acc_err = pos_err = math.nan
        if len(t):
            u = self.setup.get("axis_u", [1.0, 0.0])
            meas = u[0] * col("acc_x") + u[1] * col("acc_y")
            pred = u[0] * col("acc_x_pred") + u[1] * col("acc_y_pred")
            e = meas - pred
            e = e[np.isfinite(e)]
            acc_err = float(np.sqrt(np.mean(e ** 2))) if len(e) else math.nan
            # the twin's prediction of the drone's path (forecast median) vs the measurement;
            # without a forecast, the uploaded reference
            if band and trip:
                predicted = np.interp(t, band["t"], band["along_p50"], left=np.nan, right=np.nan)
            else:
                predicted = col("along_ref_m")
            pe = (col("along_m") - predicted)[in_trip]
            pe = pe[np.isfinite(pe)]
            pos_err = 100 * float(np.sqrt(np.mean(pe ** 2))) if len(pe) else math.nan
        W, G, Y, H = (0.93 - 3 * 0.012) / 4, 0.012, 0.778, 0.105
        xs = [0.035 + k * (W + G) for k in range(4)]
        self._tile(xs[0], Y, W, H, "Swing now (live estimate)", _fmt(now, 1, "°"),
                   f"± {_fmt(None if L.get('sigma_deg') is None else 2 * L['sigma_deg'], 1, '°')}"
                   " (2σ), from the drone's own sensors")
        over = (self.peak is not None and limit is not None and self.peak > limit)
        lim_name = self.setup.get("limit_label", "Limit")
        self._tile(xs[1], Y, W, H, "Peak swing this trip", _fmt(self.peak, 1, "°"),
                   f"forecast p95 {_fmt(band.get('peak_p95_deg') if band else None, 1, '°')}"
                   f"  ·  {lim_name.lower()} {_fmt(limit, 0, '°')}",
                   status=None if self.peak is None else
                   (("critical", f"Over {lim_name.lower()}") if over else
                    ("good", f"Below {lim_name.lower()}")))
        self._tile(xs[2], Y, W, H, "Drone path: twin vs measured", _fmt(pos_err, 1, " cm"),
                   "RMS during the trip, forecast path vs Loco" if band and trip else
                   "RMS during the trip, reference vs Loco")
        nis = L.get("nis_consistent")
        self._tile(xs[3], Y, W, H, "Twin vs IMU", _fmt(acc_err, 2, " m/s²"),
                   "RMS error of the predicted acceleration",
                   status={True: ("good", "Consistent"), False: ("warning", "Check"),
                           None: ("neutral", "Warming up")}[nis])

        # ---------------------------------------------------------- swing chart
        ax = self.ax_sw
        ax.cla()
        self._phases(ax, label=True)
        handles = []
        if band and trip:
            bt = np.array(band["t"])
            ax.fill_between(bt, band["swing_p05"], band["swing_p95"], color=TEAL, alpha=0.14, lw=0)
            ax.plot(bt, band["swing_p50"], color=TEAL, lw=1.3, ls=(0, (4, 2.5)))
            handles += [Patch(facecolor=TEAL, alpha=0.25, label="Forecast 5–95 %"),
                        Line2D([], [], color=TEAL, lw=1.3, ls=(0, (4, 2.5)), label="Forecast median")]
        if len(t):
            ax.fill_between(t, np.clip(sw - 2 * sg, 0, None), sw + 2 * sg, color=INK, alpha=0.10,
                            lw=0)
            ax.plot(t, sw, color=INK, lw=1.5)
            handles.append(Line2D([], [], color=INK, lw=1.5, label="Live estimate ±2σ"))
        top = max(30.0, (limit or 0) * 1.35)
        if limit:
            ax.axhline(limit, color=ORANGE, lw=1.1, ls=(0, (6, 3)))
            ax.text(0.995, limit + 0.012 * top, f"{lim_name} {limit:g}°",
                    transform=ax.get_yaxis_transform(), va="bottom", ha="right", fontsize=8,
                    color=INK2)
        for g in self.guard_events:
            ax.axvline(self._time(g["t"]), color=STATUS["critical"], lw=1.2)
        ax.set_ylim(0, top)
        self._axes(ax, "Swing angle", "Swing (°)", handles, bottom=False)

        # ---------------------------------------------------------- acceleration chart
        ax = self.ax_acc
        ax.cla()
        self._phases(ax)
        handles = []
        if len(t):
            ax.plot(t, meas, color=MUTED, lw=1.0)
            ax.plot(t, pred, color=GREEN, lw=1.3)
            ax.plot(t, meas - pred, color=ORANGE, lw=0.9)
            handles = [Line2D([], [], color=MUTED, lw=1.0, label="Measured (IMU)"),
                       Line2D([], [], color=GREEN, lw=1.3, label="Twin prediction"),
                       Line2D([], [], color=ORANGE, lw=0.9, label="Error")]
            # scale to the flight while the twin tracks (take-off and landing jolts reach
            # ~10 m/s^2 and would flatten the swing signal)
            fly = np.isfinite(pred)
            if fly.sum() > 20:
                lo, hi = np.percentile(meas[fly], [0.5, 99.5])
                pad = 0.25 * max(hi - lo, 0.2)
                ax.set_ylim(lo - pad, hi + pad)
        self._axes(ax, "Body acceleration along the trip", "Acceleration (m/s²)", handles,
                   bottom=False)

        # ---------------------------------------------------------- position chart
        ax = self.ax_pos
        ax.cla()
        self._phases(ax)
        handles = []
        if len(t):
            ax.plot(t, col("along_ref_m"), color=MUTED, lw=1.2)
            handles.append(Line2D([], [], color=MUTED, lw=1.2, label="Reference (uploaded)"))
        if band and trip:
            ax.plot(band["t"], band["along_p50"], color=TEAL, lw=1.3, ls=(0, (4, 2.5)))
            handles.append(Line2D([], [], color=TEAL, lw=1.3, ls=(0, (4, 2.5)),
                                  label="Forecast path"))
        if len(t):
            ax.plot(t, col("along_m"), color=INK, lw=1.4)
            handles.append(Line2D([], [], color=INK, lw=1.4, label="Measured (Loco)"))
        self._axes(ax, "Drone position along the trip", "Position (m)", handles, bottom=True)
        ax.set_xlim(x_lo, x_hi)

        # ---------------------------------------------------------- section cards
        X, Wc = 0.690, 0.275
        d = self.setup.get("decision", {})
        go = d.get("go")
        dec_rows = [("Verdict", "GO" if go else ("NO-GO" if go is False else "–"),
                     "good" if go else ("critical" if go is False else None))]
        dec_rows += [(a, b, None) for a, b in d.get("rows", [])]
        dec_rows = dec_rows[:7]
        h_dec = _card_height(len(dec_rows))
        self._card(X, 0.735 - h_dec, Wc, h_dec, "Decision (before take-off)", dec_rows)

        tracking = L.get("status") == "tracking"
        health = [("Swing tracking", "Tracking" if tracking else (L.get("status") or "–").capitalize(),
                   "good" if tracking else "neutral"),
                  ("Filter consistency (NIS)", {True: "Consistent", False: "Check",
                                                None: "Warming up"}[nis],
                   {True: "good", False: "warning", None: "neutral"}[nis]),
                  ("Latency, p95", _fmt(L.get("latency_p95_ms"), 1, " ms"), None),
                  ("Height above floor", _fmt(L.get("z"), 2, " m"), None)]
        h_h = _card_height(len(health))
        y_h = 0.735 - h_dec - GAP - h_h
        self._card(X, y_h, Wc, h_h, "Twin health", health)

        why = L.get("guard") or "–"
        if self.guard_events:
            g = self.guard_events[-1]
            state = ("Acted: slowing the trip", "critical")
            last = f"{self._time(g['t']):.1f} s, {g['metric_deg']:.1f}° > {g['limit_deg']:g}°"
        elif why == "armed":
            state, last = ("Armed", "good"), "–"
        elif why.startswith("inactive"):
            state, last = ("Inactive (limit ≤ ambient)", "warning"), "–"
        else:
            state, last = ("Standby", "neutral"), "–"
        guard = [("State", state[0], state[1]), (lim_name, _fmt(limit, 0, "°"), None),
                 ("Ambient swing (hover p95)", _fmt(self.setup.get("ambient_deg") or
                                                    L.get("ambient_deg"), 1, "°"), None),
                 ("Last action", last, None)]
        h_g = _card_height(len(guard))
        self._card(X, y_h - GAP - h_g, Wc, h_g, "Swing guard (in flight)", guard)


ROW, GAP = 0.028, 0.016  # card row pitch and the gap between cards (figure fraction)


def _card_height(rows: int) -> float:
    return 0.064 + rows * ROW


def _hline(fig, x0, x1, y, color=EDGE):
    from matplotlib.lines import Line2D
    return Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, lw=0.8)


def _process(q, title):
    import queue

    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 8.6))
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:  # noqa: BLE001
        pass
    view = DashboardView(fig)
    closed = False
    while plt.fignum_exists(fig.number) and not closed:
        try:
            while True:
                msg = q.get_nowait()
                if msg is None:
                    closed = True
                    break
                view.apply(msg)
        except queue.Empty:
            pass
        view.draw()
        plt.pause(0.12)
    plt.close(fig)


class Dashboard:
    """The live window, in its own process."""

    def __init__(self, title: str = "SwingTwin live"):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=2000)
        self.proc = ctx.Process(target=_process, args=(self.q, title), daemon=True)
        self.proc.start()

    def put(self, msg: dict) -> None:
        try:
            self.q.put_nowait(msg)
        except Exception:  # noqa: BLE001  (full: drop, never block the radio thread)
            pass

    def close(self) -> None:
        try:
            self.q.put(None, timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout=3)
        if self.proc.is_alive():
            self.proc.terminate()


def render_png(messages, path, title: str = "SwingTwin  ·  live digital twin") -> None:
    """Draw the dashboard of a whole flight (all its messages) into a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 8.6))
    view = DashboardView(fig, title, window_s=None)
    for m in messages:
        view.apply(m)
    view.draw()
    fig.savefig(path, dpi=130)
    plt.close(fig)
