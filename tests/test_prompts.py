"""Tests for src/prompts.py."""

from src.prompts import REFUSAL, format_context, llm_only_messages, rag_messages
from src.search_result import SearchResult

RESULTS = [
    SearchResult(id="a", text="BS needs 120-144 credit hours.", score=0.8,
                 metadata={"doc_name": "policy", "page": 10}),
    SearchResult(id="b", text="Associate Degree needs 60-72.", score=0.7,
                 metadata={"doc_name": "policy", "page": 13}),
]


def test_context_numbers_passages_and_labels_citations():
    context = format_context(RESULTS)
    assert "Passage 1 [policy, p. 10]:\nBS needs 120-144 credit hours." in context
    assert "Passage 2 [policy, p. 13]:" in context


def test_rag_messages_hold_rules_passages_and_question():
    system, user = rag_messages("How many credit hours?", RESULTS)
    assert system["role"] == "system" and REFUSAL in system["content"]
    assert user["role"] == "user"
    assert "[policy, p. 10]" in user["content"]
    assert user["content"].endswith("Question: How many credit hours?")


def test_llm_only_messages_have_no_passages():
    system, user = llm_only_messages("How many credit hours?")
    assert system["role"] == "system"
    assert user == {"role": "user", "content": "How many credit hours?"}
    assert "Passage" not in system["content"]
