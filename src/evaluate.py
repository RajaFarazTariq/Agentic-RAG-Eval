"""Measure how well the system does on a question set.

For now: where retrieval ranks each question's source page. The full evaluation
(answer correctness, faithfulness, refusals, citations) builds on this.
"""

from __future__ import annotations

from src.questions import Source
from src.vector_store import SearchResult


def source_rank(results: list[SearchResult], source: Source) -> int | None:
    """Rank (1 = best) of the first retrieved chunk from the source's document and page.

    Returns None if that page is not among the results.
    """
    for rank, hit in enumerate(results, start=1):
        if hit.metadata.get("doc_name") == source.doc and hit.metadata.get("page") == source.page:
            return rank
    return None
