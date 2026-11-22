"""Build the showcase page (flight replay + results) from the stored experiment outputs.

Run after Step 3 and Step 4:
    .venv/Scripts/python experiments/export_showcase.py
Writes docs/showcase/swingtwin_showcase.html (self-contained; open it in a browser).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from twin_core.models.params import load_config
from twin_core.showcase import build_showcase_data, render_page

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "cf21bl_swingtwin.yaml"))
    ap.add_argument("--flight", default=str(REPO / "data" / "sim" / "virtual_nudge_001"))
    ap.add_argument("--calibration", default=str(REPO / "data" / "sim" / "calibration_001"))
    ap.add_argument("--monte-carlo", default=str(REPO / "data" / "sim" / "identification_monte_carlo"))
    ap.add_argument("--out", default=str(REPO / "docs" / "showcase" / "swingtwin_showcase.html"))
    args = ap.parse_args()

    data = build_showcase_data(args.flight, args.calibration, args.monte_carlo,
                               load_config(args.config))
    template = (REPO / "docs" / "showcase" / "template.html").read_text(encoding="utf-8")
    out = Path(args.out)
    out.write_text(render_page(template, data), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
