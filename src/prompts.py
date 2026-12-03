"""All prompts in one place, so every system is tested with the same wording."""

from __future__ import annotations

from src.search_result import SearchResult

REFUSAL = "I couldn't find this in the documents."

RAG_SYSTEM_PROMPT = f"""You answer questions about university and HEC regulations.
Use ONLY the numbered context passages you are given. Rules:
1. Use only facts stated in the passages. Never use outside knowledge.
2. After each fact, cite the number of its passage in square brackets, e.g. [1] or [2][3].
3. If the passages do not contain the answer, reply with exactly: {REFUSAL}
4. Keep the answer short: at most 4 sentences."""

LLM_ONLY_SYSTEM_PROMPT = """You answer questions about university and HEC regulations in Pakistan.
Keep the answer short: at most 4 sentences."""


def format_context(results: list[SearchResult]) -> str:
    """Number the retrieved passages and name the source of each.

    The model cites the numbers; src/citations.py turns them back into sources.
    """
    blocks = [
        f"[{number}] Source: {hit.metadata['doc_name']}, page {hit.metadata['page']}\n{hit.text}"
        for number, hit in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


def rag_messages(question: str, results: list[SearchResult]) -> list[dict[str, str]]:
    """Chat messages for answering from retrieved passages."""
    user = f"Context passages:\n\n{format_context(results)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def llm_only_messages(question: str) -> list[dict[str, str]]:
    """Chat messages for answering without any documents (the no-retrieval baseline)."""
    return [
        {"role": "system", "content": LLM_ONLY_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
