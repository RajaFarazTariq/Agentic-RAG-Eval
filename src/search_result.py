"""The search-hit type, kept apart from the search engine.

Code that only reads search results (prompts, evaluation, the answer check) imports
it from here, so it does not load the heavy search libraries (Chroma, PyTorch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SearchResult:
    """One search hit."""

    id: str
    text: str
    score: float  # cosine similarity: closer to 1 means closer in meaning
    metadata: dict[str, Any] = field(default_factory=dict)
