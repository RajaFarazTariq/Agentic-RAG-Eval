"""Measure how well the system does on a question set.

For now: where retrieval ranks each question's source page, and whether an answer
is a refusal. The full evaluation (answer correctness, faithfulness, citations)
builds on these.
"""

from __future__ import annotations

from src.prompts import REFUSAL
from src.questions import Source
from src.search_result import SearchResult

# The refusal sentence without "I" and the full stop, with and without the contraction.
_REFUSAL_CORE = REFUSAL.casefold().removeprefix("i ").rstrip(".")
REFUSAL_PHRASES = (_REFUSAL_CORE, _REFUSAL_CORE.replace("couldn't", "could not"))


def source_rank(results: list[SearchResult], source: Source) -> int | None:
    """Rank (1 = best) of the first retrieved chunk from the source's document and page.

    Returns None if that page is not among the results.
    """
    for rank, hit in enumerate(results, start=1):
        if hit.metadata.get("doc_name") == source.doc and hit.metadata.get("page") == source.page:
            return rank
    return None


def is_refusal(answer: str) -> bool:
    """True if the answer says the documents don't contain it (the prompt's refusal sentence).

    Finds the sentence anywhere in the answer, ignoring case, spacing and curly apostrophes.
    """
    simple = " ".join(answer.replace("’", "'").casefold().split())
    return any(phrase in simple for phrase in REFUSAL_PHRASES)
