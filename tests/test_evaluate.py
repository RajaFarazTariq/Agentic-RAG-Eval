"""Tests for src/evaluate.py."""

import pytest

from src.evaluate import code_scores, is_refusal, source_rank, summarize_run
from src.prompts import REFUSAL
from src.questions import Question, Source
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


# --- code scores for one answer ---------------------------------------------------------

TWO_SOURCES = Question(id="q", question="Q?", type="multi_hop", reference_answer="A.",
                       sources=(Source("a", 4, "x"), Source("b", 10, "y")))
UNANSWERABLE = Question(id="u", question="Q?", type="unanswerable", reference_answer="None.")


def test_recall_and_citations_for_a_partly_retrieved_two_source_question():
    scores = code_scores(TWO_SOURCES, "A [a, p. 4] and [c, p. 1].", [("a", 4), ("c", 1)],
                         retrieved=[("a", 4), ("z", 2), ("a", 7)])
    assert scores["context_recall"] == 0.5  # one of the two source pages was shown
    assert scores["cited_source"] is True and scores["cited_every_source"] is False
    assert scores["invented_citations"] == ["[c, p. 1]"]  # cited but never shown
    assert scores["refused"] is False


def test_a_system_without_retrieval_gets_no_retrieval_or_citation_scores():
    scores = code_scores(TWO_SOURCES, "From memory: A.", [], retrieved=None)
    assert scores["context_recall"] is None and scores["cited_source"] is None
    assert scores["invented_citations"] == []


def test_unanswerable_questions_have_no_recall_but_invented_citations_still_count():
    scores = code_scores(UNANSWERABLE, REFUSAL, [("a", 9)], retrieved=[("a", 4)])
    assert scores["refused"] is True and scores["context_recall"] is None
    assert scores["invented_citations"] == ["[a, p. 9]"]


# --- the summary of a run ---------------------------------------------------------------

def row(kind, correctness, faithfulness=None, refused=False, recall=None, cited=None, error=""):
    return {"type": kind, "error": error, "correctness": correctness, "faithfulness": faithfulness,
            "scores": {"refused": refused, "context_recall": recall, "cited_source": cited,
                       "cited_every_source": cited, "invented_citations": []},
            "seconds": 10.0, "llm_calls": 1, "completion_tokens": 40}


def test_summary_rates_by_question_type_and_errors_count_as_wrong():
    rows = [row("factual", "correct", "supported", recall=1.0, cited=True),
            row("factual", "partial", "unsupported", recall=0.0, cited=False),
            row("factual", None, error="timeout"),
            row("unanswerable", "correct", refused=True),
            row("unanswerable", "incorrect", "unsupported")]
    s = summarize_run(rows)
    assert (s["questions"], s["errors"]) == (5, 1)
    assert s["accuracy"] == 0.4 and s["answerable_accuracy"] == round(1 / 3, 4)
    assert s["refusal_accuracy"] == 0.5 and s["false_refusal_rate"] == 0.0
    assert s["faithfulness"] == round(1 / 3, 4)
    assert s["context_recall"] == 0.5 and s["citation_accuracy"] == 0.5
    assert s["by_type"]["factual"] == {"questions": 3, "correct": 1, "partial": 1,
                                       "accuracy": round(1 / 3, 4)}
    assert s["correctness"] == {"correct": 2, "partial": 1, "not graded": 1, "incorrect": 1}
    assert s["mean_llm_calls"] == 1 and s["mean_seconds"] == 10.0


def test_summary_of_a_run_without_retrieval_has_no_retrieval_rates():
    s = summarize_run([row("factual", "incorrect"), row("unanswerable", "correct", refused=True)])
    assert s["context_recall"] is None and s["citation_accuracy"] is None
    assert s["faithfulness"] is None and s["accuracy"] == 0.5
