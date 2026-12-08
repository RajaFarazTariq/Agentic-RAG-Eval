"""The baseline systems the agentic version is compared against.

1. LLM only: the model answers from memory, with no documents.
2. Vanilla RAG: retrieve the top-k chunks once, then answer from them.
3. Vanilla RAG + reranker: retrieve more candidates, keep the top-k a reranker scores best,
   then answer from them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.citations import extract_citations, resolve_citations
from src.llm import LLMClient, LLMResponse
from src.prompts import llm_only_messages, rag_messages
from src.search_result import SearchResult

if TYPE_CHECKING:  # only for type hints: keeps the search libraries out of this import
    from src.reranker import Reranker
    from src.vector_store import VectorStore


@dataclass(frozen=True)
class Answer:
    """What a system returns for one question, with everything needed to evaluate it."""

    question: str
    text: str  # passage numbers turned into [doc_name, p. N]; the raw reply is in llm.text
    citations: list[tuple[str, int]]  # (doc_name, page) pairs found in the answer
    sources: list[SearchResult] = field(default_factory=list)  # chunks shown to the model
    llm: LLMResponse | None = None  # None when no answer was written (the graph refused)
    retrieval_seconds: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)  # the graph's steps, for analysis


def llm_only(question: str, llm: LLMClient) -> Answer:
    """Answer with the model alone, without retrieval."""
    reply = llm.chat(llm_only_messages(question))
    return Answer(
        question=question, text=reply.text, citations=extract_citations(reply.text), llm=reply
    )


def answer_from(question: str, sources: list[SearchResult], llm: LLMClient,
                retrieval_seconds: float = 0.0, messages: list[dict[str, str]] | None = None) -> Answer:
    """Answer only from the given passages; cited numbers become [doc_name, p. N].

    `messages` replaces the answer prompt, for a second try that continues the conversation.
    """
    reply = llm.chat(messages or rag_messages(question, sources))
    text, _ = resolve_citations(reply.text, sources)  # unknown numbers stay visible as [n]
    return Answer(
        question=question,
        text=text,
        citations=extract_citations(text),
        sources=sources,
        llm=reply,
        retrieval_seconds=retrieval_seconds,
    )


def vanilla_rag(question: str, store: VectorStore, llm: LLMClient, top_k: int) -> Answer:
    """Retrieve the `top_k` closest chunks once, then answer only from them."""
    start = time.perf_counter()
    sources = store.search(question, top_k)
    return answer_from(question, sources, llm, time.perf_counter() - start)


def rerank_rag(question: str, store: VectorStore, reranker: Reranker, llm: LLMClient,
               candidates: int, top_k: int) -> Answer:
    """Retrieve `candidates` chunks, keep the `top_k` the reranker scores best, then answer
    only from them. The retrieval time includes the reranking."""
    start = time.perf_counter()
    sources = reranker.rerank(question, store.search(question, candidates), top_k)
    return answer_from(question, sources, llm, time.perf_counter() - start)
