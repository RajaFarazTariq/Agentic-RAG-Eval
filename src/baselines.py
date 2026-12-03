"""The baseline systems the agentic version is compared against.

1. LLM only: the model answers from memory, with no documents.
2. Vanilla RAG: retrieve the top-k chunks once, then answer from them.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.llm import LLMClient, LLMResponse
from src.prompts import llm_only_messages, rag_messages
from src.search_result import SearchResult

if TYPE_CHECKING:  # only for type hints: keeps the search libraries out of this import
    from src.vector_store import VectorStore

CITATION = re.compile(r"\[([^\[\],]+),\s*p\.\s*(\d+)\]")


@dataclass(frozen=True)
class Answer:
    """What a system returns for one question, with everything needed to evaluate it."""

    question: str
    text: str
    citations: list[tuple[str, int]]  # (doc_name, page) pairs found in the answer
    sources: list[SearchResult] = field(default_factory=list)  # chunks shown to the model
    llm: LLMResponse | None = None
    retrieval_seconds: float = 0.0


def extract_citations(text: str) -> list[tuple[str, int]]:
    """Find citations like [doc_name, p. 4] in an answer, in order, without duplicates."""
    found = [(doc.strip(), int(page)) for doc, page in CITATION.findall(text)]
    return list(dict.fromkeys(found))


def llm_only(question: str, llm: LLMClient) -> Answer:
    """Answer with the model alone, without retrieval."""
    reply = llm.chat(llm_only_messages(question))
    return Answer(
        question=question, text=reply.text, citations=extract_citations(reply.text), llm=reply
    )


def vanilla_rag(question: str, store: VectorStore, llm: LLMClient, top_k: int) -> Answer:
    """Retrieve the `top_k` closest chunks once, then answer only from them."""
    start = time.perf_counter()
    sources = store.search(question, top_k)
    retrieval_seconds = time.perf_counter() - start

    reply = llm.chat(rag_messages(question, sources))
    return Answer(
        question=question,
        text=reply.text,
        citations=extract_citations(reply.text),
        sources=sources,
        llm=reply,
        retrieval_seconds=retrieval_seconds,
    )
