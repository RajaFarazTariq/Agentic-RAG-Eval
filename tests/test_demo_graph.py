"""Tests for scripts/demo_graph.py: every path through the graph, plus each piece alone."""

from scripts.demo_graph import (
    DOCUMENTS,
    MAX_RETRIEVALS,
    ask,
    rewrite_query,
    route_after_retrieval,
)
from src.prompts import REFUSAL


def state(**changes):
    """A full graph state with sensible defaults, overridden by `changes`."""
    base = {"question": "q", "query": "q", "documents": [], "answer": "",
            "retrieval_attempts": 0, "steps": []}
    return {**base, **changes}


def test_found_straight_away_goes_retrieve_then_generate():
    result = ask("What is the tuition cost?")
    assert result["steps"] == ["retrieve", "generate"]
    assert result["answer"] == DOCUMENTS["tuition"]
    assert result["retrieval_attempts"] == 1


def test_missed_search_is_rewritten_and_retried():
    result = ask("What is the MS fee?")
    assert result["steps"] == ["retrieve", "rewrite_query", "retrieve", "generate"]
    assert "tuition" in result["query"]
    assert result["question"] == "What is the MS fee?"  # the original question is kept
    assert result["answer"] == DOCUMENTS["tuition"]


def test_never_found_is_refused_after_the_retry_cap():
    result = ask("What is the hostel rent?")
    assert result["steps"] == ["retrieve", "rewrite_query", "retrieve", "refuse"]
    assert result["retrieval_attempts"] == MAX_RETRIEVALS
    assert result["answer"] == REFUSAL


def test_route_picks_generate_when_documents_were_found():
    assert route_after_retrieval(state(documents=["d"], retrieval_attempts=1)) == "generate"


def test_route_retries_while_under_the_cap():
    assert route_after_retrieval(state(retrieval_attempts=1)) == "rewrite_query"


def test_route_refuses_at_the_cap():
    assert route_after_retrieval(state(retrieval_attempts=MAX_RETRIEVALS)) == "refuse"


def test_rewrite_swaps_known_synonyms_only():
    update = rewrite_query(state(query="What is the MS fee?"))
    assert update == {"query": "what is the ms tuition", "steps": ["rewrite_query"]}
