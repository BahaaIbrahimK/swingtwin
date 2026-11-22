"""Step 1 checks: the environment is the one the project is pinned to, and the package imports.

These tests protect reproducibility (milestone M5): if someone runs the code on a different
Python or without the locked libraries, this file fails first and says why.
"""

import importlib
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_python_is_3_12():
    assert sys.version_info[:2] == (3, 12), f"Python 3.12 required, got {sys.version}"


@pytest.mark.parametrize("module", ["numpy", "scipy", "pandas", "pyarrow", "matplotlib", "yaml"])
def test_core_libraries_import(module):
    importlib.import_module(module)


def test_installed_versions_match_lock_file():
    """Every library pinned in core.lock.txt must be installed at exactly that version."""
    from importlib.metadata import PackageNotFoundError, version

    lock = REPO / "requirements" / "core.lock.txt"
    assert lock.exists(), "requirements/core.lock.txt is missing"
    mismatches = []
    for line in lock.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, pinned = line.split("==", 1)
        try:
            installed = version(name)
        except PackageNotFoundError:
            mismatches.append(f"{name}: not installed (lock says {pinned})")
            continue
        if installed != pinned:
            mismatches.append(f"{name}: installed {installed}, lock says {pinned}")
    assert not mismatches, "\n".join(mismatches)


@pytest.mark.parametrize(
    "package", ["twin_core", "twin_core.models", "twin_core.identification", "twin_core.sensors"]
)
def test_twin_core_packages_import(package):
    importlib.import_module(package)


def test_twin_core_is_imported_from_this_repo():
    """Guards against an old copy of the package shadowing the working tree."""
    import twin_core

    assert Path(twin_core.__file__).resolve().is_relative_to(REPO)
