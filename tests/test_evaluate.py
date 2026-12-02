"""Tests for src/evaluate.py."""

from src.evaluate import source_rank
from src.questions import Source
from src.vector_store import SearchResult


def hit(doc: str, page: int) -> SearchResult:
    return SearchResult(id=f"{doc}:{page}", text="...", score=0.5,
                        metadata={"doc_name": doc, "page": page})


RESULTS = [hit("policy_a", 4), hit("policy_b", 10), hit("policy_a", 7), hit("policy_b", 10)]


def test_rank_is_the_first_match_counting_from_one():
    assert source_rank(RESULTS, Source(doc="policy_b", page=10, evidence="x")) == 2


def test_same_document_but_another_page_does_not_count():
    assert source_rank(RESULTS, Source(doc="policy_a", page=5, evidence="x")) is None


def test_no_results_means_not_found():
    assert source_rank([], Source(doc="policy_a", page=4, evidence="x")) is None
