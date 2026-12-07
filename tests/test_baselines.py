"""Tests for src/baselines.py, using fake model and store objects (fast, no models)."""

from src.baselines import llm_only, rerank_rag, vanilla_rag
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


def test_vanilla_rag_searches_once_and_answers_from_the_passages():
    store = FakeStore(RESULTS)
    llm = FakeLLM("It needs 120-144 credit hours [1].")

    answer = vanilla_rag("How many credit hours?", store, llm, top_k=2)

    assert store.searches == [("How many credit hours?", 2)]
    assert "Range is 120-144 credit hours." in llm.messages[1]["content"]
    assert answer.sources == RESULTS
    assert answer.text == "It needs 120-144 credit hours [policy, p. 10]."
    assert answer.citations == [("policy", 10)]
    assert answer.llm.text == "It needs 120-144 credit hours [1]."  # the raw reply is kept
    assert answer.llm.completion_tokens == 10
    assert answer.retrieval_seconds >= 0


def test_vanilla_rag_keeps_a_citation_to_a_missing_passage_visible():
    answer = vanilla_rag("q?", FakeStore(RESULTS), FakeLLM("It is 60-72 [2]. Also [5]."), top_k=2)
    assert answer.text == "It is 60-72 [policy, p. 13]. Also [5]."
    assert answer.citations == [("policy", 13)]


class FakeReranker:
    """Reverses the candidates (as if the last one were the best) and keeps the first top_n."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(self, query, results, top_n):
        self.calls.append((query, len(results), top_n))
        return list(reversed(results))[:top_n]


def test_rerank_rag_searches_more_candidates_and_answers_from_the_reranked_best():
    store, reranker = FakeStore(RESULTS), FakeReranker()
    llm = FakeLLM("It is 60-72 [1].")

    answer = rerank_rag("Associate Degree?", store, reranker, llm, candidates=2, top_k=1)

    assert store.searches == [("Associate Degree?", 2)]
    assert reranker.calls == [("Associate Degree?", 2, 1)]
    assert answer.sources == [RESULTS[1]]  # only the reranked best reaches the model
    assert "Range is 120-144" not in llm.messages[1]["content"]
    assert answer.text == "It is 60-72 [policy, p. 13]."
    assert answer.retrieval_seconds >= 0


def test_vanilla_rag_still_reads_citations_written_as_pages():
    answer = vanilla_rag("q?", FakeStore(RESULTS), FakeLLM("It is 60-72 [policy, p. 13]."), top_k=2)
    assert answer.citations == [("policy", 13)]


def test_llm_only_sends_no_passages():
    llm = FakeLLM("About 130 credit hours.")
    answer = llm_only("How many credit hours?", llm)
    assert "Passage" not in llm.messages[1]["content"]
    assert answer.sources == []
    assert answer.citations == []
