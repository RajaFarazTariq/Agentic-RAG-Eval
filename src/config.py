"""Load the project settings from configs/base.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read a YAML config file and return its settings as a dictionary."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)
