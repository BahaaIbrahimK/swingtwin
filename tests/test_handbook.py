"""The developer handbook must not point at files that do not exist."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HANDBOOK = REPO / "docs" / "HANDBOOK.md"
ROOTS = ("twin_core/", "swingsim/", "experiments/", "configs/", "docs/", "tests/", "requirements/")


def referenced_paths():
    text = HANDBOOK.read_text(encoding="utf-8")
    paths = set()
    for token in re.findall(r"`([^`\s]+)`", text):
        token = token.rstrip(".,;:")
        if token.startswith(ROOTS) and not any(c in token for c in "<>*"):
            paths.add(token)
    return sorted(paths)


def test_handbook_mentions_many_paths():
    assert len(referenced_paths()) > 40


def test_every_referenced_path_exists():
    missing = [p for p in referenced_paths() if not (REPO / p).exists()]
    assert not missing, f"handbook references missing paths: {missing}"
