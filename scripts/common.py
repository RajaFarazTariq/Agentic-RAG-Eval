"""Small helpers shared by the scripts in this folder."""

import json
import sys
from pathlib import Path
from typing import Any


def use_utf8_output() -> None:
    """Print any character (from PDFs or model answers) without crashing on Windows consoles."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def write_json(path: Path, data: Any) -> None:
    """Write a JSON file in one go (to a temporary name first), so it is never half-written."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def quiet_model_loading() -> None:
    """Hide library chatter (notices, progress bars) while models load. Errors still show."""
    from huggingface_hub.utils import logging as hub_logging
    from transformers import logging as transformers_logging

    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
