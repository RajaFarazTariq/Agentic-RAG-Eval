"""Load the project settings from configs/base.yaml, optionally changing a few of them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH, overrides: list[str] | None = None
) -> dict[str, Any]:
    """Read a YAML config file and return its settings as a dictionary.

    `overrides` change single settings, e.g. ["index.path=data/index_titles"].
    """
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return apply_overrides(config, overrides or [])


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Change existing settings with "section.key=value" strings.

    Values are read as YAML, so "true", "200" and "null" become a bool, an int and None.
    Only settings that already exist can be changed, so a typo raises KeyError.
    """
    for override in overrides:
        key, separator, raw_value = override.partition("=")
        if not separator:
            raise ValueError(f"Override '{override}' must look like section.key=value.")
        *parents, last = key.strip().split(".")
        node = config
        for part in parents:
            if not isinstance(node.get(part), dict):
                raise KeyError(f"Unknown setting '{key}'.")
            node = node[part]
        if last not in node:
            raise KeyError(f"Unknown setting '{key}'.")
        node[last] = yaml.safe_load(raw_value)
    return config
