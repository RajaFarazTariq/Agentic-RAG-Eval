"""Tests for src/baselines.py, using fake model and store objects (fast, no models)."""

from src.baselines import extract_citations, llm_only, vanilla_rag
from src.llm import LLMResponse
from src.search_result import SearchResult


class FakeLLM:
    """Records the messages it gets and always gives the same reply."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list[dict[str, str]] = []

    def chat(self, messages):
        self.messages = messages
        return LLMResponse(text=self.reply, prompt_tokens=50, completion_tokens=10, seconds=0.1)


class FakeStore:
    """Records searches and returns fixed results."""

    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.searches: list[tuple[str, int]] = []

    def search(self, query, top_k):
        self.searches.append((query, top_k))
        return self.results[:top_k]


RESULTS = [
    SearchResult(id="c1", text="Range is 120-144 credit hours.", score=0.8,
                 metadata={"doc_name": "policy", "page": 10}),
    SearchResult(id="c2", text="Associate Degree is 60-72.", score=0.6,
                 metadata={"doc_name": "policy", "page": 13}),
]


def test_extract_citations_finds_pages_in_order_without_duplicates():
    text = "It is 120-144 [policy, p. 10]. Also [policy, p.13] and again [policy, p. 10]."
    assert extract_citations(text) == [("policy", 10), ("policy", 13)]


def test_extract_citations_ignores_other_brackets():
    assert extract_citations("See [1] or [note] - no page here.") == []


def test_vanilla_rag_searches_once_and_answers_from_the_passages():
    store = FakeStore(RESULTS)
    llm = FakeLLM("It needs 120-144 credit hours [policy, p. 10].")

    answer = vanilla_rag("How many credit hours?", store, llm, top_k=2)

    assert store.searches == [("How many credit hours?", 2)]
    assert "Range is 120-144 credit hours." in llm.messages[1]["content"]
    assert answer.sources == RESULTS
    assert answer.citations == [("policy", 10)]
    assert answer.llm.completion_tokens == 10
    assert answer.retrieval_seconds >= 0


def test_llm_only_sends_no_passages():
    llm = FakeLLM("About 130 credit hours.")
    answer = llm_only("How many credit hours?", llm)
    assert "Passage" not in llm.messages[1]["content"]
    assert answer.sources == []
    assert answer.citations == []
