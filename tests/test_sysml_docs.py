"""The SysML model content in docs/sysml/ must stay true to the repository.

* Every test it cites (``tests/<file>.py::<test>``) exists.
* Every repository path it cites exists. The only exception is a path on a line marked
  ``[planned]`` (a package a Step 6 agent has not created yet). Every code symbol cited as
  ``<file>.py::<name>`` is defined in that file.
* ``requirements.csv`` is complete and ASCII (for a clean Cameo import); every requirement is in
  the model markdown and the requirements diagram, and has a verification method and evidence
  consistent with its status.
* The coverage statement in the model is the one computed from the CSV, and the parts generated
  from the CSV by ``docs/sysml/build_requirements.py`` (Sec. 2, the requirements diagram) are
  up to date.
* The PlantUML sources are well formed.

Only text files are parsed (test files with ``ast``), so this runs in about a second.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import re
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SYSML = ROOT / "docs" / "sysml"
MODEL = SYSML / "SwingTwin_SysML_model.md"
CSV_FILE = SYSML / "requirements.csv"
GUIDE = SYSML / "cameo_build_guide.md"
DIAGRAMS = SYSML / "diagrams"

COLUMNS = ["id", "name", "text", "rationale", "verification_method", "satisfied_by",
           "verified_by", "derived_from", "status"]
TOP_DIRS = ("twin_core", "swingsim", "experiments", "configs", "docs", "tests", "requirements")
ID_RE = re.compile(r"\b(?:STK-\d{2}|REQ-[A-Z]{3}-\d{2})\b")
TEST_RE = re.compile(r"\btests/(test_\w+\.py)::(\w+)")
PATH_RE = re.compile(r"(?<![\w./-])((?:%s)/[\w./-]*[\w/])" % "|".join(TOP_DIRS))
CODE_FILE = r"((?:twin_core|swingsim|experiments)/[\w/]+\.py)"
SYMBOL_RE = re.compile(r"\b" + CODE_FILE + r"::([A-Za-z_][\w.]*)")
PAREN_RE = re.compile(r"`" + CODE_FILE + r"` \(([^)]*)\)")
CLASS_PAREN_RE = re.compile(r"`" + CODE_FILE + r"::([A-Za-z_]\w*)` \(([^)]*)\)")
BACKTICKED_RE = re.compile(r"`([A-Za-z_][\w.]*)`")
METHODS = {"Test", "Analysis", "Inspection", "Demonstration"}
STATUSES = {"verified (automated)", "partly verified (automated)", "in development",
            "hardware only", "analysis", "not started", "via derived"}
EVIDENCE = ("tests/", "HW:", "DEV(", "ANALYSIS:", "INSPECTION:", "PLANNED:", "via ")


def sysml_files() -> list[Path]:
    return sorted(p for p in SYSML.rglob("*") if p.is_file() and p.suffix in {".md", ".csv", ".puml"})


def cited_lines():
    """(file, line number, line) for every line of every SysML document."""
    for path in sysml_files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            yield path, n, line


@lru_cache(maxsize=None)
def defined_names(path: Path) -> frozenset[str]:
    """Top-level functions, classes and assigned names of a Python file, plus Class.method."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(f"{node.name}.{item.name}")
                    elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        names.add(f"{node.name}.{item.target.id}")
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return frozenset(names)


@lru_cache(maxsize=None)
def requirements() -> list[dict]:
    with open(CSV_FILE, newline="", encoding="ascii") as f:
        return list(csv.DictReader(f))


def split(cell: str) -> list[str]:
    return [t.strip() for t in cell.split(";") if t.strip()]


def section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i:text.index(end, i)]


# ---------------------------------------------------------------- citations
def test_every_cited_test_exists():
    cited = [(p, n, f, t) for p, n, line in cited_lines() for f, t in TEST_RE.findall(line)]
    assert len(cited) > 100, "the model should cite the tests that verify it"
    missing = []
    for path, n, file, test in cited:
        test_file = ROOT / "tests" / file
        if not test_file.exists() or test not in defined_names(test_file):
            missing.append(f"{path.relative_to(ROOT)}:{n}: tests/{file}::{test}")
    assert not missing, "cited tests that do not exist:\n" + "\n".join(missing)


def test_every_cited_path_exists():
    missing, count = [], 0
    for path, n, line in cited_lines():
        for p in PATH_RE.findall(line):
            count += 1
            if not (ROOT / p).exists() and "[planned]" not in line:
                missing.append(f"{path.relative_to(ROOT)}:{n}: {p}")
    assert count > 100
    assert not missing, "cited paths that do not exist:\n" + "\n".join(missing)


def cited_symbols(line: str):
    """(file, symbol) pairs cited on a line, in the three forms the model uses:
    ``file.py::name``; `file.py` (`name`, `Class.method`); `file.py::Class` (`method`)."""
    yield from SYMBOL_RE.findall(line)
    for file, inside in PAREN_RE.findall(line):
        for name in BACKTICKED_RE.findall(inside):
            yield file, name
    for file, cls, inside in CLASS_PAREN_RE.findall(line):
        for name in BACKTICKED_RE.findall(inside):
            yield file, f"{cls}.{name}"


def test_every_cited_code_symbol_exists():
    missing, count = [], 0
    for path, n, line in cited_lines():
        for file, name in cited_symbols(line):
            count += 1
            src = ROOT / file
            if not src.exists() or name not in defined_names(src):
                missing.append(f"{path.relative_to(ROOT)}:{n}: {file}::{name}")
    assert count > 40
    assert not missing, "cited code symbols that do not exist:\n" + "\n".join(missing)


# ---------------------------------------------------------------- requirements
def test_requirements_csv_is_complete_and_ascii():
    CSV_FILE.read_bytes().decode("ascii")  # raises if a non-ASCII character slipped in
    with open(CSV_FILE, newline="", encoding="ascii") as f:
        assert next(csv.reader(f)) == COLUMNS
    rows = requirements()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate requirement IDs"
    assert len(rows) >= 40
    for r in rows:
        rid = r["id"]
        assert ID_RE.fullmatch(rid), rid
        for col in COLUMNS[:7] + ["status"]:
            assert r[col].strip(), f"{rid}: empty {col}"
        assert set(split(r["verification_method"])) <= METHODS, rid
        assert r["status"] in STATUSES, rid
        derived = split(r["derived_from"])
        if rid.startswith("STK-"):
            assert r["status"] == "via derived" and not derived, rid
        else:
            assert r["status"] != "via derived" and derived, f"{rid}: needs a parent requirement"
        assert set(derived) <= set(ids), rid


def test_requirement_verification_matches_its_status():
    ids = {r["id"] for r in requirements()}
    for r in requirements():
        rid, ev = r["id"], split(r["verified_by"])
        for token in ev:
            assert token.startswith(EVIDENCE), f"{rid}: unknown evidence '{token}'"
            if token.startswith("via "):
                assert token[4:] in ids, f"{rid}: {token}"
            if token.startswith("tests/"):
                assert TEST_RE.fullmatch(token), f"{rid}: '{token}' is not a test node ID"
        kinds = {t.split(":")[0].split("(")[0] for t in ev}
        status = r["status"]
        if status in ("verified (automated)", "partly verified (automated)"):
            assert any(t.startswith("tests/") for t in ev), rid
        elif status == "in development":
            assert "DEV" in kinds, rid
        elif status == "hardware only":
            assert "HW" in kinds, rid
        elif status == "not started":
            assert "PLANNED" in kinds, rid
        elif status == "analysis":
            assert kinds & {"ANALYSIS", "INSPECTION"}, rid
        elif status == "via derived":
            assert any(t.startswith("via ") for t in ev), rid


def test_every_requirement_is_in_the_model_and_the_diagram():
    model = MODEL.read_text(encoding="utf-8")
    puml = (DIAGRAMS / "01_requirements.puml").read_text(encoding="utf-8")
    for r in requirements():
        assert f"#### {r['id']} - {r['name']}\n" in model, r["id"]
        assert f'"{r["id"]}\\n{r["name"]}" as {r["id"].replace("-", "_")} <<requirement>>' in puml, r["id"]
        for parent in split(r["derived_from"]):
            arrow = f"{r['id'].replace('-', '_')} ..> {parent.replace('-', '_')} : <<deriveReqt>>"
            assert arrow in puml, arrow


def test_no_unknown_requirement_ids_are_cited():
    ids = {r["id"] for r in requirements()}
    unknown = [f"{p.relative_to(ROOT)}:{n}: {m}" for p, n, line in cited_lines()
               for m in ID_RE.findall(line) if m not in ids]
    assert not unknown, "\n".join(unknown)


def test_satisfying_blocks_are_defined_in_the_structure():
    structure = section(MODEL.read_text(encoding="utf-8"), "## 3. Structure", "## 4. ")
    blocks = {b for r in requirements() for b in split(r["satisfied_by"])}
    undefined = [b for b in sorted(blocks) if not re.search(r"`%s`|\| %s \|" % (b, b), structure)
                 and not re.search(r"\b%s\b" % b, structure)]
    assert not undefined, f"blocks used in 'satisfied by' but not defined in Sec. 3: {undefined}"


def test_coverage_statement_matches_the_csv():
    rows = requirements()
    sysr = [r for r in rows if r["id"].startswith("REQ-")]
    count = {s: sum(r["status"] == s for r in sysr) for s in STATUSES}
    with_test = sum(any(t.startswith("tests/") for t in split(r["verified_by"])) for r in sysr)
    hw = sum(any(t.startswith("HW:") for t in split(r["verified_by"])) for r in sysr)
    model = MODEL.read_text(encoding="utf-8")
    m = re.search(
        r"(\d+) stakeholder and (\d+) system requirements\. Of the \d+ system requirements, "
        r"(\d+) cite at least one existing automated test \((\d+) fully verified by automated "
        r"tests, (\d+) partly\); (\d+) are in development by the Step 6 agents; (\d+) can only be "
        r"verified on hardware; (\d+) (?:is|are) verified by analysis; (\d+) (?:is|are) not "
        r"started\. (\d+) system requirements still need verification on the real drone\.", model)
    assert m, "coverage statement not found in the model"
    stated = list(map(int, m.groups()))
    computed = [len(rows) - len(sysr), len(sysr), with_test, count["verified (automated)"],
                count["partly verified (automated)"], count["in development"],
                count["hardware only"], count["analysis"], count["not started"], hw]
    assert stated == computed


# ---------------------------------------------------------------- diagrams
EXPECTED_DIAGRAMS = ["01_requirements.puml", "02_bdd_structure.puml", "03_ibd_swingtwin.puml",
                     "04_stm_flight_phases.puml", "05_stm_twin_lifecycle.puml",
                     "06_act_twin_loop.puml", "07_sd_delivery.puml", "08_par_constraints.puml"]


@pytest.mark.parametrize("name", EXPECTED_DIAGRAMS)
def test_plantuml_sources_are_well_formed(name):
    path = DIAGRAMS / name
    lines = path.read_text(encoding="utf-8").splitlines()
    body = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("'")]
    assert body[0].startswith("@startuml") and body[-1].strip() == "@enduml"
    assert sum(ln.strip().startswith("@startuml") for ln in body) == 1
    assert sum(ln.strip() == "@enduml" for ln in body) == 1
    text = "\n".join(body)
    assert text.count("{") == text.count("}"), "unbalanced braces"
    assert "\t" not in text
    model = MODEL.read_text(encoding="utf-8")
    assert f"docs/sysml/diagrams/{name}" in model, "every diagram is listed in the model (Sec. 1.2)"
    if name == "06_act_twin_loop.puml":  # a ';' inside an action label would end the action early
        for ln in body:
            s = ln.strip()
            if s.startswith(":"):
                assert s.endswith(";") and s.count(";") == 1, s


def test_generated_requirement_parts_are_up_to_date():
    """Sec. 2 of the model and the requirements diagram are generated from the CSV."""
    spec = importlib.util.spec_from_file_location("build_requirements", SYSML / "build_requirements.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    stale = [p.name for p, text in builder.expected_files().items()
             if p.read_text(encoding="utf-8") != text]
    assert not stale, f"run docs/sysml/build_requirements.py: stale {stale}"


def test_the_diagram_folder_holds_exactly_the_listed_diagrams():
    assert sorted(p.name for p in DIAGRAMS.glob("*.puml")) == EXPECTED_DIAGRAMS


def test_build_guide_quotes_the_current_requirement_counts():
    rows = requirements()
    n_stk = sum(r["id"].startswith("STK-") for r in rows)
    m = re.search(r"\((\d+) rows: (\d+) stakeholder, (\d+) system\)", GUIDE.read_text(encoding="utf-8"))
    assert m, "the build guide should state the number of requirements to import"
    assert list(map(int, m.groups())) == [len(rows), n_stk, len(rows) - n_stk]
