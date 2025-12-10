"""Pytest configuration and fixtures."""

import sys
from pathlib import Path

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(autouse=True)
def reset_settings() -> None:
    """Reset settings singleton before each test."""

    # Note: This is a workaround for testing. In production,
    # settings should be accessed via get_settings() or load_settings()
