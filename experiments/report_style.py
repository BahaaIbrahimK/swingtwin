"""One figure style for the final report (shared by the report_figures_*.py scripts).

Sizes are for the report's A4 text block (1 in margins: 6.27 in wide), fonts are set to read at
9 pt in print, and every figure is saved as a vector PDF (for LaTeX) plus a 200 dpi PNG.

    from report_style import COLORS, FULL, HALF, apply, save
    apply()
    fig, ax = plt.subplots(figsize=(FULL, 2.6))
    ...
    save(fig, "fig_name")      # -> <report>/figures/fig_name.pdf + .png
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SWINGTWIN_REPORT_FIGURES", REPO.parent / "report" / "figures"))

FULL = 6.27  # in, full text width
HALF = 3.05  # in, one of two side-by-side panels

COLORS = {
    # report identity (same as the LaTeX colours)
    "green": "#006633",  # kfupmgreen
    "teal": "#008080",  # data flowing up (dtteal)
    "orange": "#eb6834",  # the return arrow (dtorange)
    # roles in data figures
    "truth": "#1a1a1a",
    "twin": "#2a78d6",
    "band": "#2a78d6",
    "limit": "#c0392b",
    "grey": "#8a8986",
    "light": "#d9d8d4",
    # strategies of the trade study (same in every figure)
    "fixed": "#8a8986",
    "unshaped": "#2a78d6",
    "zv": "#eb6834",
    "zvd": "#1baf7a",
    "ruler": "#e0a100",
    "formula": "#7b5ea7",
}


def apply() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "grid.color": "#e6e5e1",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.2,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,  # embed TrueType: selectable text, no Type 3 fonts
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })


def panel_label(ax, text: str, x: float = -0.02, y: float = 1.02) -> None:
    """'(a)', '(b)' ... at the top-left corner of an axes."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


def save(fig, name: str, out: Path | None = None) -> Path:
    out = Path(out or OUT)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    return out / f"{name}.pdf"
