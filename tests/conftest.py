from __future__ import annotations

import os
from pathlib import Path

import pytest

from qmaudit.pipeline import release_project

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def clean_release_build() -> None:
    """Build once from a deliberately dirty generated tree before the test session."""
    if os.environ.get("QMAUDIT_SKIP_RELEASE") == "1":
        return
    stale = ROOT / "outputs" / "stale_file.txt"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale", encoding="utf-8")
    release_project(ROOT)
    assert not stale.exists()
