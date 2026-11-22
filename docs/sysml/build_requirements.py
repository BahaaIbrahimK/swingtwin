"""Regenerate the requirement parts of the SysML model from requirements.csv.

requirements.csv is the single source of the requirements. This script rewrites
  * Sec. 2 of SwingTwin_SysML_model.md (between the GENERATED markers): every requirement, the
    coverage statement, the test-case table and the satisfy summary;
  * diagrams/01_requirements.puml (containment by group and deriveReqt arrows).

Usage (from the repository root):
    .venv/Scripts/python docs/sysml/build_requirements.py          # rewrite the files
    .venv/Scripts/python docs/sysml/build_requirements.py --check  # exit 1 if they are stale

tests/test_sysml_docs.py fails when the files are stale, so run this after editing the CSV
(e.g. when a Step 6 agent finishes: change the status and add the new test node IDs).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_FILE = HERE / "requirements.csv"
MODEL = HERE / "SwingTwin_SysML_model.md"
PUML = HERE / "diagrams" / "01_requirements.puml"
BEGIN = "<!-- BEGIN GENERATED: requirements (docs/sysml/build_requirements.py) -->"
END = "<!-- END GENERATED: requirements -->"

GROUPS = OrderedDict([
    ("STK", "Stakeholder requirements"),
    ("TWN", "Twin properties (course definition)"),
    ("DEC", "Decision and return arrow"),
    ("LAT", "Latency budget"),
    ("FID", "Fidelity budget"),
    ("SYN", "Synchronisation budget"),
    ("SAF", "Safety"),
    ("OBS", "Observability"),
    ("DAT", "Data and telemetry"),
    ("REP", "Reproducibility (M5)"),
    ("INT", "Coupled discipline models"),
    ("IDN", "Identification"),
    ("EST", "State estimation (M4)"),
    ("SUR", "Surrogate (M3, Assignment 2)"),
    ("SIM", "Virtual asset (simulator and firmware replica)"),
    ("USR", "User entity"),
    ("VAL", "Validation on hardware"),
])


def split(cell: str) -> list[str]:
    return [t.strip() for t in cell.split(";") if t.strip()]


def load() -> list[dict]:
    with open(CSV_FILE, newline="", encoding="ascii") as f:
        return list(csv.DictReader(f))


def group_of(rid: str) -> str:
    return "STK" if rid.startswith("STK") else rid.split("-")[1]


def by_group(rows):
    groups = OrderedDict((g, []) for g in GROUPS)
    for r in rows:
        groups[group_of(r["id"])].append(r)
    return groups


def coverage(rows) -> dict:
    sysr = [r for r in rows if r["id"].startswith("REQ-")]
    status = lambda s: sum(r["status"] == s for r in sysr)  # noqa: E731
    return dict(
        stk=len(rows) - len(sysr), sys=len(sysr),
        with_test=sum(any(v.startswith("tests/") for v in split(r["verified_by"])) for r in sysr),
        full=status("verified (automated)"), partly=status("partly verified (automated)"),
        dev=status("in development"), hw_only=status("hardware only"),
        analysis=status("analysis"), not_started=status("not started"),
        hw=sum(any(v.startswith("HW:") for v in split(r["verified_by"])) for r in sysr))


def is_are(n: int) -> str:
    return "is" if n == 1 else "are"


def render_markdown(rows) -> str:
    c = coverage(rows)
    out = [
        "## 2. Requirements\n",
        "Diagram: `docs/sysml/diagrams/01_requirements.puml` (containment by group and «deriveReqt»). "
        "Cameo import: `docs/sysml/requirements.csv` (one row per requirement, same IDs and text as "
        "below). The text is ASCII on purpose, so the CSV imports without encoding problems. This "
        "section and the diagram are generated from the CSV by `docs/sysml/build_requirements.py`: "
        "edit the CSV, then run the script.\n",
        "### 2.1 How to read a requirement\n",
        "- **ID**: `STK-nn` for stakeholder needs, `REQ-<group>-nn` for system requirements. IDs are "
        "stable: never renumber, only add or mark obsolete.",
        "- **Verification method**: Test, Analysis, Inspection or Demonstration (SysML «verify» "
        "source: a test case, an analysis or a demonstration).",
        "- **Satisfied by**: the block(s) of Sec. 3 that carry a «satisfy» relationship to the "
        "requirement.",
        "- **Verified by**: the evidence, one entry per «verify» source:",
        "  - `tests/<file>.py::<test>`: an automated test that exists today (checked by "
        "`tests/test_sysml_docs.py`);",
        "  - `HW:` verification on the real drone (lab phases P0-P7 of the proposal);",
        "  - `DEV(<agent>):` a test being written now by a Step 6 agent (decision, surrogate or live "
        "twin), with its test file where it exists;",
        "  - `ANALYSIS:` / `INSPECTION:` non-test evidence; `PLANNED:` not started;",
        "  - `via REQ-...`: a stakeholder need is verified through its derived requirements.",
        "- **Status**: `verified (automated)` = every simulation-checkable part has a passing "
        "automated test (hardware confirmation may still be listed); `partly verified (automated)` = "
        "some tests exist, the rest is in development or on hardware; `in development`; `hardware "
        "only`; `analysis`; `not started`; `via derived` for stakeholder needs.\n",
        "### 2.2 Coverage\n",
        f"**Coverage** (computed from `requirements.csv`): {c['stk']} stakeholder and {c['sys']} "
        f"system requirements. Of the {c['sys']} system requirements, {c['with_test']} cite at least "
        f"one existing automated test ({c['full']} fully verified by automated tests, {c['partly']} "
        f"partly); {c['dev']} are in development by the Step 6 agents; {c['hw_only']} can only be "
        f"verified on hardware; {c['analysis']} {is_are(c['analysis'])} verified by analysis; "
        f"{c['not_started']} {is_are(c['not_started'])} not started. {c['hw']} system requirements "
        f"still need verification on the real drone.\n",
        "Everything verified so far is verified **in simulation**. No real-drone data has been used "
        "yet (Handbook Sec. 9).\n",
    ]
    n = 3
    for g, rs in by_group(rows).items():
        out.append(f"### 2.{n} {GROUPS[g]}\n")
        n += 1
        for r in rs:
            out.append(f"#### {r['id']} - {r['name']}\n")
            out.append(f"- *Text:* {r['text']}")
            out.append(f"- *Rationale:* {r['rationale']}")
            out.append(f"- *Verification method:* {r['verification_method']}")
            out.append(f"- *Satisfied by:* {', '.join(split(r['satisfied_by']))}")
            out.append("- *Verified by:*")
            for v in split(r["verified_by"]):
                out.append(f"  - `{v}`" if v.startswith("tests/") else f"  - {v}")
            if split(r["derived_from"]):
                out.append(f"- *Derived from:* {', '.join(split(r['derived_from']))}")
            out.append(f"- *Status:* {r['status']}\n")

    tests = OrderedDict()
    for r in rows:
        for v in split(r["verified_by"]):
            if v.startswith("tests/"):
                tests.setdefault(v, []).append(r["id"])
    out.append(f"### 2.{n} Test cases («verify» sources)\n")
    n += 1
    out.append(f"{len(tests)} distinct automated tests verify the requirements. In Cameo, create one "
               "«testCase» per row (name = the test node ID) in the `05_Verification` package and draw "
               "«verify» from it to each requirement listed (Step 9 of the build guide).\n")
    out.append("| Test case (pytest node ID) | Verifies |")
    out.append("|---|---|")
    for t in sorted(tests):
        out.append(f"| `{t}` | {', '.join(tests[t])} |")
    out.append("")

    sat = OrderedDict()
    for r in rows:
        for b in split(r["satisfied_by"]):
            sat.setdefault(b, []).append(r["id"])
    out.append(f"### 2.{n} «satisfy» summary (block → requirements)\n")
    out.append("| Block | Satisfies |")
    out.append("|---|---|")
    for b in sorted(sat):
        out.append(f"| {b} | {', '.join(sat[b])} |")
    out.append("")
    return "\n".join(out)


def render_puml(rows) -> str:
    alias = lambda rid: rid.replace("-", "_")  # noqa: E731
    lines = [
        "@startuml SwingTwin_01_requirements",
        "' SwingTwin - requirements diagram (req). Generated from docs/sysml/requirements.csv",
        "' by docs/sysml/build_requirements.py. Do not edit by hand.",
        "' Full text, rationale and traceability: docs/sysml/SwingTwin_SysML_model.md, Sec. 2.",
        "' Boxes show id, name and verification status; arrows are deriveReqt (derived -> source).",
        "hide circle",
        "hide empty methods",
        "skinparam classAttributeIconSize 0",
        "skinparam shadowing false",
        "skinparam packageStyle rectangle",
        "skinparam class {",
        "  BackgroundColor<<requirement>> #FFFFFF",
        "  BorderColor<<requirement>> #006633",
        "}",
        "",
    ]
    for g, rs in by_group(rows).items():
        lines.append(f'package "{GROUPS[g]}" as PKG_{g} {{')
        for r in rs:
            lines.append(f'  class "{r["id"]}\\n{r["name"]}" as {alias(r["id"])} <<requirement>> {{')
            lines.append(f'    {{field}} status: {r["status"]}')
            lines.append("  }")
        lines.append("}")
        lines.append("")
    for r in rows:
        for d in split(r["derived_from"]):
            lines.append(f"{alias(r['id'])} ..> {alias(d)} : <<deriveReqt>>")
    lines += ["", "@enduml", ""]
    return "\n".join(lines)


def expected_files() -> dict[Path, str]:
    """The content both generated files must have, given the current CSV and model."""
    rows = load()
    model = MODEL.read_text(encoding="utf-8")
    i, j = model.index(BEGIN), model.index(END)
    new_model = model[: i + len(BEGIN)] + "\n\n" + render_markdown(rows) + "\n" + model[j:]
    return {MODEL: new_model, PUML: render_puml(rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only report whether the files are stale")
    args = ap.parse_args(argv)
    stale = [p for p, text in expected_files().items() if p.read_text(encoding="utf-8") != text]
    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(HERE)}")
        return 1 if stale else 0
    for p, text in expected_files().items():
        p.write_text(text, encoding="utf-8")
    print(f"rewrote {len(stale)} file(s)" if stale else "already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
