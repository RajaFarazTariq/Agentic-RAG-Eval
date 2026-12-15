"""Check the LLM as a reader: answer each dev question from passages we choose.

No search is involved, so only the model is tested. Each answerable question gets
the chunks that hold its evidence plus chunks from other documents as distractors,
shuffled. Unanswerable questions get distractors only, so the right answer is to
refuse. Every run shows the model exactly the same passages.

Run from the repo root, with the PDFs downloaded and the model server running:
    python -m scripts.check_answers
    python -m scripts.check_answers --set llm.model=qwen3:4b --json answers.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from scripts.common import use_utf8_output
from src.citations import extract_citations, resolve_citations
from src.config import PROJECT_ROOT, load_config
from src.evaluate import is_refusal
from src.ingest import Chunk, chunk_pages, load_pdf
from src.llm import LLMClient, LLMError
from src.prompts import rag_messages
from src.questions import Question, load_questions
from src.search_result import SearchResult


def normalize(text: str) -> str:
    """Lower-case with single spaces, for finding a quote inside a chunk."""
    return " ".join(text.casefold().split())


def evidence_chunk(chunks: list[Chunk], evidence: str) -> Chunk:
    """The chunk of a page that holds the evidence quote.

    Chunks overlap, so a quote is usually inside one of them. If it straddles two,
    take the chunk that shares the most of its words (the first one on a tie).
    """
    if not chunks:
        raise ValueError("the page has no text")
    quote = normalize(evidence)
    for chunk in chunks:
        if quote in normalize(chunk.text):
            return chunk
    words = set(quote.split())
    return max(chunks, key=lambda chunk: len(words & set(normalize(chunk.text).split())))


def load_evidence_chunks(
    questions: list[Question], raw_dir: Path, chunk_words: int, overlap_words: int
) -> dict[str, list[Chunk]]:
    """Each question's evidence chunks, chunked exactly like the search index."""
    by_page: dict[tuple[str, int], list[Chunk]] = {}
    for doc in sorted({source.doc for q in questions for source in q.sources}):
        path = raw_dir / f"{doc}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python -m scripts.download_data")
        for chunk in chunk_pages(load_pdf(path), chunk_words, overlap_words):
            by_page.setdefault((chunk.doc_name, chunk.page), []).append(chunk)

    evidence = {}
    for q in questions:
        chunks = []
        for source in q.sources:
            try:
                chunk = evidence_chunk(by_page.get((source.doc, source.page), []), source.evidence)
            except ValueError as err:
                raise ValueError(f"{q.id}: {source.doc} p. {source.page}: {err}") from err
            if chunk not in chunks:
                chunks.append(chunk)
        evidence[q.id] = chunks
    return evidence


def choose_passages(
    questions: list[Question], evidence: dict[str, list[Chunk]], count: int
) -> dict[str, list[Chunk]]:
    """Each question's evidence chunks plus distractors, `count` in all, in a fixed shuffle.

    Distractors are the evidence chunks of the following questions (wrapping around
    the list) from other documents, so they cannot hold the answer by accident.
    The shuffle is seeded with the question id, so the order is the same every run.
    """
    passages = {}
    for position, q in enumerate(questions):
        chosen = list(evidence[q.id])
        own_docs = {chunk.doc_name for chunk in chosen}
        others = questions[position + 1:] + questions[:position]
        for chunk in (chunk for other in others for chunk in evidence[other.id]):
            if len(chosen) >= count:
                break
            if chunk.doc_name not in own_docs and chunk not in chosen:
                chosen.append(chunk)
        random.Random(q.id).shuffle(chosen)
        passages[q.id] = chosen
    return passages


def as_search_results(chunks: list[Chunk]) -> list[SearchResult]:
    """Show chunks to the model exactly as search results are shown (no score: not searched)."""
    return [
        SearchResult(chunk.id, chunk.text, 0.0, {"doc_name": chunk.doc_name, "page": chunk.page})
        for chunk in chunks
    ]


def score_answer(q: Question, shown: list[Chunk], text: str) -> dict[str, Any]:
    """Judge one answer: refusal, citations, and whether they point at the right pages.

    Passage numbers like [2] are first turned into [doc_name, p. N], exactly as the
    baselines do; the rewritten text is returned as "answer". If the model leaks its
    thinking (<think>...</think>), only the part after it counts.
    """
    visible = text.rsplit("</think>", 1)[-1]
    resolved, unknown_numbers = resolve_citations(visible, as_search_results(shown))
    citations = extract_citations(resolved)
    shown_pages = {(chunk.doc_name, chunk.page) for chunk in shown}
    source_pages = {(source.doc, source.page) for source in q.sources}
    cited = set(citations)
    invented = [f"[{doc}, p. {page}]" for doc, page in citations if (doc, page) not in shown_pages]
    return {
        "answer": resolved.strip(),
        "refused": is_refusal(resolved),
        "citations": [list(c) for c in citations],
        "cited_source": bool(cited & source_pages),
        "cited_every_source": bool(source_pages) and source_pages <= cited,
        "invented_citations": invented + [f"[{number}]" for number in unknown_numbers],
        "thinking_leaked": "<think>" in text or "</think>" in text,
    }


def verdict(row: dict[str, Any]) -> str:
    """A few words on how the answer did."""
    if row["error"]:
        return f"ERROR: {row['error']}"
    if row["type"] == "unanswerable":
        return "refused (right)" if row["refused"] else "ANSWERED (should refuse)"
    if row["refused"] and row["citations"]:
        return "ANSWERED, THEN REFUSED (contradicts itself)"
    if row["refused"]:
        return "REFUSED (should answer)"
    if row["cited_every_source"]:
        return "cited the right page" + ("s" if len(row["sources"]) > 1 else "")
    if row["cited_source"]:
        return "cited only some right pages"
    return "NO right page cited" if row["citations"] else "NO citation"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals over all answers (questions that hit an error are left out of the scores)."""
    done = [row for row in rows if not row["error"]]
    answerable = [row for row in done if row["type"] != "unanswerable"]
    unanswerable = [row for row in done if row["type"] == "unanswerable"]
    tokens = sum(row["completion_tokens"] for row in done)
    seconds = sum(row["seconds"] for row in done)
    return {
        "questions": len(rows),
        "errors": len(rows) - len(done),
        "answerable": len(answerable),
        "answered": sum(not row["refused"] for row in answerable),
        "with_citation": sum(bool(row["citations"]) for row in answerable),
        "cited_source_page": sum(row["cited_source"] for row in answerable),
        "cited_every_source_page": sum(row["cited_every_source"] for row in answerable),
        "unanswerable": len(unanswerable),
        "refused_unanswerable": sum(row["refused"] for row in unanswerable),
        "invented_citations": sum(len(row["invented_citations"]) for row in done),
        "cut_off": sum(row["finish_reason"] == "length" for row in done),
        "thinking_leaked": sum(row["thinking_leaked"] for row in done),
        "completion_tokens": tokens,
        "seconds": round(seconds, 1),
        "tokens_per_second": round(tokens / seconds, 1) if seconds else 0.0,
    }


def print_summary(summary: dict[str, Any]) -> None:
    """Print how the model read the passages: citations, refusals and cut-off answers."""
    s = summary
    print(f"\nAnswerable questions ({s['answerable']}):")
    print(f"  answered instead of refusing:   {s['answered']}/{s['answerable']}")
    print(f"  cite a passage:                 {s['with_citation']}/{s['answerable']}")
    print(f"  cite a right page:              {s['cited_source_page']}/{s['answerable']}")
    print(f"  cite every right page:          {s['cited_every_source_page']}/{s['answerable']}")
    print(f"Unanswerable questions refused:   {s['refused_unanswerable']}/{s['unanswerable']}")
    print(f"Citations to passages not shown:  {s['invented_citations']}")
    print(f"Answers cut off (too long):       {s['cut_off']}")
    print(f"Answers with thinking text:       {s['thinking_leaked']}")
    print(f"Questions that hit an error:      {s['errors']}")
    print(f"Speed: {s['completion_tokens']} tokens written in {s['seconds']} s "
          f"= {s['tokens_per_second']} tokens/s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the LLM's answers on the dev set.")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set llm.model=qwen3:4b (repeatable)",
    )
    parser.add_argument("--json", type=Path, help="also save every answer and the totals here")
    args = parser.parse_args()

    use_utf8_output()
    config = load_config(overrides=args.set)
    questions = load_questions(PROJECT_ROOT / config["data"]["dev_set"])
    try:
        evidence = load_evidence_chunks(
            questions,
            PROJECT_ROOT / config["data"]["raw_dir"],
            config["chunking"]["chunk_words"],
            config["chunking"]["overlap_words"],
        )
    except (FileNotFoundError, ValueError) as err:
        sys.exit(str(err))
    passages = choose_passages(questions, evidence, config["retrieval"]["top_k"])
    llm = LLMClient.from_config(config["llm"])
    print(f"Model: {llm.model} at {llm.base_url}  (extra request fields: {llm.extra_body})\n")

    rows = []
    for q in questions:
        shown = passages[q.id]
        row: dict[str, Any] = {
            "id": q.id, "type": q.type, "question": q.question,
            "reference_answer": q.reference_answer,
            "sources": [[source.doc, source.page] for source in q.sources],
            "passages": [[chunk.doc_name, chunk.page] for chunk in shown],
            "raw_answer": "", "error": "", "seconds": 0.0, "prompt_tokens": 0,
            "completion_tokens": 0, "finish_reason": "",
        }
        try:
            reply = llm.chat(rag_messages(q.question, as_search_results(shown)))
        except LLMError as err:
            row["error"] = str(err)
            row.update(score_answer(q, shown, ""))
        else:
            row.update(raw_answer=reply.text, seconds=round(reply.seconds, 2),
                       prompt_tokens=reply.prompt_tokens,
                       completion_tokens=reply.completion_tokens,
                       finish_reason=reply.finish_reason)
            row.update(score_answer(q, shown, reply.text))
        rows.append(row)
        print(f"{q.id:7} {q.type:13} {row['seconds']:6.1f} s {row['completion_tokens']:5} tokens"
              f"  {verdict(row)}")
        if row["answer"]:
            print("        " + row["answer"].strip().replace("\n", "\n        "))

    summary = summarize(rows)
    print_summary(summary)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {"model": llm.model, "base_url": llm.base_url, "extra_body": llm.extra_body,
                  "temperature": llm.temperature, "summary": summary, "answers": rows}
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved: {args.json}")
    if summary["errors"] == len(rows):
        sys.exit("Every question failed: is the model server running?")


if __name__ == "__main__":
    main()
