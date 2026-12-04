"""Tests for src/prompts.py."""

from src.prompts import (
    REFUSAL,
    correctness_messages,
    faithfulness_messages,
    format_context,
    llm_only_messages,
    rag_messages,
)
from src.search_result import SearchResult

RESULTS = [
    SearchResult(id="a", text="BS needs 120-144 credit hours.", score=0.8,
                 metadata={"doc_name": "policy", "page": 10}),
    SearchResult(id="b", text="Associate Degree needs 60-72.", score=0.7,
                 metadata={"doc_name": "policy", "page": 13}),
]


def test_context_numbers_passages_and_names_their_sources():
    context = format_context(RESULTS)
    assert context.startswith("[1] Source: policy, page 10\nBS needs 120-144 credit hours.")
    assert "\n\n[2] Source: policy, page 13\nAssociate Degree needs 60-72." in context


def test_rag_messages_hold_rules_passages_and_question():
    system, user = rag_messages("How many credit hours?", RESULTS)
    assert system["role"] == "system" and REFUSAL in system["content"]
    assert "[1]" in system["content"]  # the model is told to cite passage numbers
    assert user["role"] == "user"
    assert "[1] Source: policy, page 10" in user["content"]
    assert user["content"].endswith("Question: How many credit hours?")


def test_llm_only_messages_have_no_passages():
    system, user = llm_only_messages("How many credit hours?")
    assert system["role"] == "system"
    assert user == {"role": "user", "content": "How many credit hours?"}
    assert "Passage" not in system["content"]


def test_correctness_messages_hold_question_reference_and_answer():
    system, user = correctness_messages("How many?", "120-144.", "120 [policy, p. 10].")
    assert '"correct" | "partial" | "incorrect"' in system["content"]
    assert user["content"] == "QUESTION: How many?\n\nREFERENCE: 120-144.\n\nANSWER: 120 [policy, p. 10]."


def test_faithfulness_messages_show_the_question_and_the_passages_as_the_system_saw_them():
    system, user = faithfulness_messages("How many?", "120-144 [policy, p. 10].", RESULTS)
    assert '"supported" | "unsupported"' in system["content"]
    assert user["content"] == (f"QUESTION: How many?\n\nPASSAGES:\n\n{format_context(RESULTS)}"
                               "\n\nANSWER: 120-144 [policy, p. 10].")
