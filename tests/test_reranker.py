"""Tests for src/reranker.py, with a fake scorer in place of the cross-encoder (fast, no model)."""

import pytest

from src.reranker import Reranker
from src.search_result import SearchResult


class FakeScorer:
    """Scores a pair by how many of the question's words its text contains; records the pairs."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, inputs, *, batch_size, show_progress_bar):
        self.pairs = list(inputs)
        return [sum(word in text.lower() for word in question.lower().rstrip("?").split())
                for question, text in inputs]


def hit(id_, text, doc="nust", page=1, score=0.5):
    return SearchResult(id=id_, text=text, score=score, metadata={"doc_name": doc, "page": page})


SEARCH = [hit("a", "Hostel rules for guests."), hit("b", "Probation if the CGPA is below 2.00."),
          hit("c", "The CGPA scale."), hit("d", "Library hours.")]


def test_the_best_scored_chunks_come_first_and_keep_their_search_rank():
    reranker = Reranker("fake", scorer=FakeScorer())
    kept = reranker.rerank("probation cgpa below", SEARCH, top_n=2)
    assert [r.id for r in kept] == ["b", "c"]
    assert [r.score for r in kept] == [3.0, 1.0]  # the reranker's score replaces the search's
    assert [r.metadata["search_rank"] for r in kept] == [2, 3]
    assert kept[0].metadata["page"] == 1  # the rest of the metadata is kept


def test_a_tie_keeps_the_search_order():
    kept = Reranker("fake", scorer=FakeScorer()).rerank("nothing matches", SEARCH, top_n=4)
    assert [r.id for r in kept] == ["a", "b", "c", "d"]


def test_the_scorer_reads_the_document_title_when_it_is_known():
    scorer = FakeScorer()
    reranker = Reranker("fake", titles={"nust": "NUST Undergraduate Handbook"}, scorer=scorer)
    reranker.rerank("q?", [hit("a", "Rules.", doc="nust"), hit("b", "Rules.", doc="other")], top_n=2)
    assert scorer.pairs == [("q?", "NUST Undergraduate Handbook\n\nRules."), ("q?", "Rules.")]


def test_no_results_and_a_bad_top_n():
    reranker = Reranker("fake", scorer=FakeScorer())
    assert reranker.rerank("q?", [], top_n=3) == []
    with pytest.raises(ValueError, match="top_n"):
        reranker.rerank("q?", SEARCH, top_n=0)
