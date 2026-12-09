"""Load and check question sets (data/eval/*.jsonl): one JSON object per line.

Each question has a type, a reference answer, and the sources that support it:
the document, the PDF page and the exact evidence text from that page.
Unanswerable questions have no sources: the right behaviour is to refuse.
Off-topic messages (only in data/eval/routing.jsonl, which checks system 5's router) have no
sources either: they are not about university rules at all, so the right behaviour is a short
reply without searching.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

QUESTION_TYPES = ("factual", "multi_hop", "table", "unanswerable", "paraphrase", "off_topic")
NO_SOURCES = ("unanswerable", "off_topic")  # nothing in the documents answers these


@dataclass(frozen=True)
class Source:
    """Where the answer is: document name (PDF file name without .pdf), page, exact text."""

    doc: str
    page: int
    evidence: str


@dataclass(frozen=True)
class Question:
    """One evaluation question with its expected answer and supporting sources."""

    id: str
    question: str
    type: str
    reference_answer: str
    sources: tuple[Source, ...] = ()


def load_questions(path: str | Path) -> list[Question]:
    """Read a .jsonl question file. Raises ValueError naming the line if one is malformed."""
    questions = []
    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                questions.append(
                    Question(
                        id=data["id"],
                        question=data["question"],
                        type=data["type"],
                        reference_answer=data["reference_answer"],
                        sources=tuple(Source(**source) for source in data.get("sources", [])),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError) as err:
                raise ValueError(f"{path}, line {line_number}: {err}") from err
    return questions


def validate_questions(questions: list[Question]) -> list[str]:
    """Return a list of problems (empty if the set is well-formed)."""
    problems = []
    duplicates = [qid for qid, count in Counter(q.id for q in questions).items() if count > 1]
    if duplicates:
        problems.append(f"duplicate ids: {duplicates}")
    for q in questions:
        if q.type not in QUESTION_TYPES:
            problems.append(f"{q.id}: unknown type '{q.type}'")
        if q.type in NO_SOURCES and q.sources:
            problems.append(f"{q.id}: {q.type} questions must have no sources")
        if q.type not in NO_SOURCES and not q.sources:
            problems.append(f"{q.id}: needs at least one source")
        if q.type == "multi_hop" and len(q.sources) < 2:
            problems.append(f"{q.id}: multi-hop questions need at least two sources")
        if not q.question.strip() or not q.reference_answer.strip():
            problems.append(f"{q.id}: empty question or reference answer")
        for source in q.sources:
            if source.page < 1 or not source.evidence.strip():
                problems.append(f"{q.id}: bad source {source.doc} p. {source.page}")
    return problems
