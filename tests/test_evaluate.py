"""Tests for src/evaluate.py."""

import pytest

from src.evaluate import is_refusal, source_rank
from src.prompts import REFUSAL
from src.questions import Source
from src.search_result import SearchResult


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


@pytest.mark.parametrize("answer", [
    REFUSAL,                                                  # exactly as the prompt asks
    "i couldn’t  find this in the\ndocuments.",         # curly apostrophe, odd spacing
    "Sorry, I could not find this in the documents.",         # no contraction
    "The fee is not stated. I couldn't find this in the documents.",  # inside a longer answer
])
def test_refusals_are_recognised(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize("answer", [
    "The fee is Rs. 5,000 [fee_policy, p. 3].",
    "I couldn't find the form, but the fee is Rs. 5,000 [fee_policy, p. 3].",
    "",
])
def test_answers_are_not_refusals(answer):
    assert not is_refusal(answer)
