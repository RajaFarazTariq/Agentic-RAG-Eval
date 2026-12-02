"""Fixtures shared by all tests (pytest loads this file automatically)."""

from typing import Any

import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def config() -> dict[str, Any]:
    """The project settings from configs/base.yaml, loaded once per test run."""
    return load_config()
