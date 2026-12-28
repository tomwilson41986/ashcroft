"""Shared test fixtures."""

import sys
from pathlib import Path

import pytest

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(autouse=True)
def _feature_switch_put_back():
    """Loading the served model sets ASHCROFT_FEATURE_FIXES for its process (model/feature_fixes.adopt), as it must when
    serving; a test that does so leaves the next one the switch it was given (24 Dec 2026: three failed only in a full run)."""
    import os
    before = os.environ.get("ASHCROFT_FEATURE_FIXES")
    yield
    if before is None:
        os.environ.pop("ASHCROFT_FEATURE_FIXES", None)
    else:
        os.environ["ASHCROFT_FEATURE_FIXES"] = before
