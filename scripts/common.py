"""Small helpers shared by the scripts in this folder."""

import json
import sys
import time
from pathlib import Path
from typing import Any


def use_utf8_output() -> None:
    """Print any character (from PDFs or model answers) without crashing on Windows consoles."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def write_json(path: Path, data: Any, tries: int = 5) -> None:
    """Write a JSON file in one go (to a temporary name first), so it is never half-written.

    On Windows another program (an antivirus or the search indexer) can hold the file for a
    moment, so the last step is tried a few times before giving up.
    """
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    for attempt in range(tries):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.2 * 2 ** attempt)


def quiet_model_loading() -> None:
    """Hide library chatter (notices, progress bars) while models load. Errors still show."""
    from huggingface_hub.utils import logging as hub_logging
    from transformers import logging as transformers_logging

    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
