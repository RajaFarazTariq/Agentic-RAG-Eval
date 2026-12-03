"""Tests for src/citations.py."""

import pytest

from src.citations import extract_citations, resolve_citations
from src.search_result import SearchResult


def passage(doc: str, page: int) -> SearchResult:
    return SearchResult(id=f"{doc}:{page}", text="...", score=0.5,
                        metadata={"doc_name": doc, "page": page})


SOURCES = [passage("refund_policy", 6), passage("handbook", 23), passage("refund_policy", 7)]


# resolve_citations ------------------------------------------------------------

@pytest.mark.parametrize("written, expected", [
    ("80% [1].", "80% [refund_policy, p. 6]."),
    ("80% [2][3].", "80% [handbook, p. 23][refund_policy, p. 7]."),
    ("80% [1, 3].", "80% [refund_policy, p. 6][refund_policy, p. 7]."),
    ("80% [ 2 ].", "80% [handbook, p. 23]."),
    ("80% [Passage 2].", "80% [handbook, p. 23]."),
    ("80% [passages 1 and 2].", "80% [refund_policy, p. 6][handbook, p. 23]."),
    ("80% [1 & 2].", "80% [refund_policy, p. 6][handbook, p. 23]."),
])
def test_passage_numbers_become_sources(written, expected):
    assert resolve_citations(written, SOURCES) == (expected, [])


def test_numbers_without_a_passage_stay_and_are_reported():
    text, unknown = resolve_citations("A [4]. B [0]. C [1, 9].", SOURCES)
    assert text == "A [4]. B [0]. C [refund_policy, p. 6][9]."
    assert unknown == [4, 0, 9]


@pytest.mark.parametrize("text", [
    "Already readable [handbook, p. 23].",
    "A [note] and a (2) and passage 2, p. 23 without brackets.",
    "No citations at all.",
    "",
])
def test_other_text_is_left_alone(text):
    assert resolve_citations(text, SOURCES) == (text, [])


def test_with_no_passages_every_number_is_unknown():
    assert resolve_citations("A [1].", []) == ("A [1].", [1])


def test_resolved_numbers_can_be_extracted_as_pages():
    text, _ = resolve_citations("A [2]. B [1][2].", SOURCES)
    assert extract_citations(text) == [("handbook", 23), ("refund_policy", 6)]


# extract_citations ------------------------------------------------------------

def test_extract_citations_finds_pages_in_order_without_duplicates():
    text = "It is 120-144 [policy, p. 10]. Also [policy, p.13] and again [policy, p. 10]."
    assert extract_citations(text) == [("policy", 10), ("policy", 13)]


def test_extract_citations_ignores_other_brackets():
    assert extract_citations("See [1] or [note] - no page here.") == []
