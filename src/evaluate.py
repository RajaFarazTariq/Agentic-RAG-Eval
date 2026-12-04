"""Measure how well a system does on a question set.

Plain-code measures live here: where retrieval ranks a source page, whether an answer
is a refusal, whether the right pages were retrieved and cited, and the totals of a
whole run. Correctness and faithfulness need a judge model (src/judge.py).
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from src.prompts import REFUSAL
from src.questions import Question, Source
from src.search_result import SearchResult

# The refusal sentence without "I" and the full stop, with and without the contraction.
_REFUSAL_CORE = REFUSAL.casefold().removeprefix("i ").rstrip(".")
REFUSAL_PHRASES = (_REFUSAL_CORE, _REFUSAL_CORE.replace("couldn't", "could not"))


def source_rank(results: list[SearchResult], source: Source) -> int | None:
    """Rank (1 = best) of the first retrieved chunk from the source's document and page.

    Returns None if that page is not among the results.
    """
    for rank, hit in enumerate(results, start=1):
        if hit.metadata.get("doc_name") == source.doc and hit.metadata.get("page") == source.page:
            return rank
    return None


def is_refusal(answer: str) -> bool:
    """True if the answer says the documents don't contain it (the prompt's refusal sentence).

    Finds the sentence anywhere in the answer, ignoring case, spacing and curly apostrophes.
    """
    simple = " ".join(answer.replace("’", "'").casefold().split())
    return any(phrase in simple for phrase in REFUSAL_PHRASES)


# --- one answer -----------------------------------------------------------------------

def code_scores(question: Question, answer: str, citations: list[tuple[str, int]],
                retrieved: list[tuple[str, int]] | None) -> dict[str, Any]:
    """Everything about one answer that plain code can measure.

    `retrieved` is the (document, page) of every passage the system's model was shown,
    or None for a system without retrieval (then retrieval and citation scores are None).
    - context_recall: share of the question's source pages among the retrieved passages.
    - cited_source / cited_every_source: the answer cites one / all of the source pages.
    - invented_citations: cited pages that were not among the passages shown.
    """
    source_pages = {(s.doc, s.page) for s in question.sources}
    cited = {(doc, int(page)) for doc, page in citations}
    scores: dict[str, Any] = {"refused": is_refusal(answer), "context_recall": None,
                              "cited_source": None, "cited_every_source": None,
                              "invented_citations": []}
    if retrieved is None:
        return scores
    shown = set(retrieved)
    if source_pages:
        scores["context_recall"] = len(source_pages & shown) / len(source_pages)
        scores["cited_source"] = bool(cited & source_pages)
        scores["cited_every_source"] = source_pages <= cited
    scores["invented_citations"] = [f"[{doc}, p. {page}]" for doc, page in sorted(cited - shown)]
    return scores


# --- a whole run ----------------------------------------------------------------------

def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals of a graded run. Each row has: type, error, scores (code_scores), correctness
    and faithfulness verdicts (None if not graded), seconds, llm_calls and token counts.

    Rates are shares between 0 and 1 (None when nothing was measured). Questions whose
    run hit an error count as wrong in accuracy, so errors can never raise a score.
    """
    done = [r for r in rows if not r["error"]]
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    correct = [r for r in rows if r["correctness"] == "correct"]
    judged_faith = [r for r in done if r["faithfulness"] in ("supported", "unsupported")]
    with_recall = [r for r in done if r["scores"]["context_recall"] is not None]
    answered = [r for r in done if r["type"] != "unanswerable" and not r["scores"]["refused"]]
    citing = [r for r in answered if r["scores"]["cited_source"] is not None]
    seconds = [r["seconds"] for r in done]

    by_type = {}
    for kind in sorted({r["type"] for r in rows}):
        group = [r for r in rows if r["type"] == kind]
        by_type[kind] = {"questions": len(group),
                         "correct": sum(r["correctness"] == "correct" for r in group),
                         "partial": sum(r["correctness"] == "partial" for r in group),
                         "accuracy": _rate(sum(r["correctness"] == "correct" for r in group),
                                           len(group))}
    return {
        "questions": len(rows),
        "errors": len(rows) - len(done),
        "correctness": dict(Counter(r["correctness"] or "not graded" for r in rows)),
        "accuracy": _rate(len(correct), len(rows)),
        "answerable_accuracy": _rate(sum(r["correctness"] == "correct" for r in answerable),
                                     len(answerable)),
        "refusal_accuracy": _rate(sum(r["scores"]["refused"] for r in unanswerable
                                      if not r["error"]), len(unanswerable)),
        "false_refusal_rate": _rate(sum(r["scores"]["refused"] for r in answerable
                                        if not r["error"]), len(answerable)),
        "faithfulness": _rate(sum(r["faithfulness"] == "supported" for r in judged_faith),
                              len(judged_faith)),
        "context_recall": (round(statistics.mean(r["scores"]["context_recall"] for r in with_recall), 4)
                           if with_recall else None),
        "citation_accuracy": _rate(sum(bool(r["scores"]["cited_source"]) for r in citing), len(citing)),
        "invented_citations": sum(len(r["scores"]["invented_citations"]) for r in done),
        "mean_seconds": round(statistics.mean(seconds), 2) if seconds else None,
        "median_seconds": round(statistics.median(seconds), 2) if seconds else None,
        "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in done), 2) if done else None,
        "mean_completion_tokens": (round(statistics.mean(r["completion_tokens"] for r in done), 1)
                                   if done else None),
        "by_type": by_type,
    }
