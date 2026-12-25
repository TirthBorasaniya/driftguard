"""Shared pytest fixtures."""

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# keep matplotlib and other caches inside the repository
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".cache" / "mpl"))
# without this the Prefect client reads, and creates, the profiles in the home directory
os.environ.setdefault("PREFECT_HOME", str(REPO_ROOT / ".cache" / "prefect"))
(REPO_ROOT / ".cache").mkdir(exist_ok=True)


@pytest.fixture
def repo_root() -> Path:
    """Repository root path."""
    return REPO_ROOT
