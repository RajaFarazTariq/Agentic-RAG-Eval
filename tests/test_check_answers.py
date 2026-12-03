"""Tests for scripts/check_answers.py (fast: no model, made-up chunks unless stated)."""

import subprocess
import sys

import pytest

from scripts.check_answers import (
    as_search_results,
    choose_passages,
    evidence_chunk,
    load_evidence_chunks,
    score_answer,
    summarize,
    verdict,
)
from src.config import PROJECT_ROOT, load_config
from src.ingest import Chunk
from src.prompts import REFUSAL
from src.questions import Question, Source, load_questions

CONFIG = load_config()


def chunk(doc: str, page: int, text: str = "some text", number: int = 0) -> Chunk:
    return Chunk(id=f"{doc}:p{page}:c{number}", doc_name=doc, page=page, text=text)


def question(qid: str, *sources: tuple[str, int], kind: str = "factual") -> Question:
    return Question(id=qid, question="q?", type=kind, reference_answer="a",
                    sources=tuple(Source(doc=d, page=p, evidence="e") for d, p in sources))


# evidence_chunk ---------------------------------------------------------------

def test_evidence_chunk_is_the_one_holding_the_quote():
    chunks = [chunk("a", 1, "Fees are paid in advance.", 0),
              chunk("a", 1, "A student may repeat at most two courses.", 1)]
    assert evidence_chunk(chunks, "may  REPEAT at most\ntwo courses") == chunks[1]


def test_quote_split_across_two_chunks_takes_the_one_with_most_of_it():
    chunks = [chunk("a", 1, "rules say that a student", 0),
              chunk("a", 1, "a student may repeat at most two courses", 1)]
    assert evidence_chunk(chunks, "rules say that a student may repeat at most") == chunks[1]


def test_page_without_chunks_is_an_error():
    with pytest.raises(ValueError, match="no text"):
        evidence_chunk([], "anything")


# choose_passages --------------------------------------------------------------

QUESTIONS = [
    question("q1", ("a", 1)),
    question("q2", ("a", 5)),                     # same document as q1
    question("q3", ("b", 2), ("c", 3), kind="multi_hop"),
    question("q4", kind="unanswerable"),
    question("q5", ("d", 9)),
]
EVIDENCE = {
    "q1": [chunk("a", 1)], "q2": [chunk("a", 5)], "q3": [chunk("b", 2), chunk("c", 3)],
    "q4": [], "q5": [chunk("d", 9)],
}


def test_every_question_gets_its_evidence_plus_distractors_from_other_documents():
    passages = choose_passages(QUESTIONS, EVIDENCE, count=3)
    for q in QUESTIONS:
        shown = passages[q.id]
        assert len(shown) == 3
        assert len(set(shown)) == 3, "no passage twice"
        own = EVIDENCE[q.id]
        assert all(c in shown for c in own)
        own_docs = {c.doc_name for c in own}
        assert all(c.doc_name not in own_docs for c in shown if c not in own)


def test_unanswerable_questions_get_distractors_only():
    shown = choose_passages(QUESTIONS, EVIDENCE, count=3)["q4"]
    assert shown and all(c not in EVIDENCE["q4"] for c in shown)


def test_passages_are_the_same_every_run_but_not_always_evidence_first():
    first = choose_passages(QUESTIONS, EVIDENCE, count=3)
    assert first == choose_passages(QUESTIONS, EVIDENCE, count=3)
    positions = {first[q.id].index(EVIDENCE[q.id][0]) for q in QUESTIONS if EVIDENCE[q.id]}
    assert len(positions) > 1, "the evidence should not always be in the same position"


def test_more_evidence_than_count_keeps_all_evidence():
    shown = choose_passages(QUESTIONS, EVIDENCE, count=1)["q3"]
    assert sorted(shown, key=lambda c: c.id) == EVIDENCE["q3"]


def test_passages_are_shown_like_search_results():
    [result] = as_search_results([chunk("a", 4, "text")])
    assert (result.text, result.metadata) == ("text", {"doc_name": "a", "page": 4})


# score_answer and verdict -----------------------------------------------------

SHOWN = [chunk("b", 2), chunk("c", 3), chunk("x", 7)]
MULTI = question("q3", ("b", 2), ("c", 3), kind="multi_hop")


def test_citing_every_source_page():
    score = score_answer(MULTI, SHOWN, "One [b, p. 2]. Two [c, p. 3].")
    assert score["cited_source"] and score["cited_every_source"]
    assert score["citations"] == [["b", 2], ["c", 3]]
    assert not score["refused"] and not score["invented_citations"]


def test_citing_one_of_two_source_pages():
    score = score_answer(MULTI, SHOWN, "One [b, p. 2]. Other [x, p. 7].")
    assert score["cited_source"] and not score["cited_every_source"]


def test_citation_to_a_page_that_was_not_shown_is_invented():
    score = score_answer(MULTI, SHOWN, "One [b, p. 2]. Made up [b, p. 99].")
    assert score["invented_citations"] == ["[b, p. 99]"]


def test_passage_numbers_are_turned_into_pages_before_scoring():
    score = score_answer(MULTI, SHOWN, "One [1]. Two [2].")  # SHOWN: [1] = b p. 2, [2] = c p. 3
    assert score["answer"] == "One [b, p. 2]. Two [c, p. 3]."
    assert score["cited_every_source"] and not score["invented_citations"]


def test_a_passage_number_that_was_not_shown_is_invented():
    score = score_answer(MULTI, SHOWN, "One [1]. Odd [4].")
    assert score["cited_source"] and score["invented_citations"] == ["[4]"]


def test_only_the_text_after_leaked_thinking_counts():
    text = "<think>maybe [x, p. 7]? I couldn't find this in the documents</think>One [b, p. 2]."
    score = score_answer(MULTI, SHOWN, text)
    assert score["thinking_leaked"]
    assert score["citations"] == [["b", 2]] and not score["refused"]


def test_refusal_is_detected():
    assert score_answer(question("q4", kind="unanswerable"), SHOWN, REFUSAL)["refused"]


def row(kind="factual", error="", refused=False, citations=(), cited_source=False,
        cited_every_source=False, sources=(("b", 2),), seconds=2.0, tokens=10,
        finish_reason="stop", invented=(), thinking=False):
    return {"type": kind, "error": error, "refused": refused, "citations": list(citations),
            "cited_source": cited_source, "cited_every_source": cited_every_source,
            "sources": list(sources), "seconds": seconds, "completion_tokens": tokens,
            "finish_reason": finish_reason, "invented_citations": list(invented),
            "thinking_leaked": thinking}


@pytest.mark.parametrize("answer_row, expected", [
    (row(error="timed out"), "ERROR: timed out"),
    (row(kind="unanswerable", refused=True), "refused (right)"),
    (row(kind="unanswerable"), "ANSWERED (should refuse)"),
    (row(refused=True), "REFUSED (should answer)"),
    (row(refused=True, citations=[["b", 2]], cited_source=True),
     "ANSWERED, THEN REFUSED (contradicts itself)"),
    (row(citations=[["b", 2]], cited_source=True, cited_every_source=True),
     "cited the right page"),
    (row(citations=[["b", 2]], cited_source=True, sources=[["b", 2], ["c", 3]]),
     "cited only some right pages"),
    (row(citations=[["x", 7]]), "NO right page cited"),
    (row(), "NO citation"),
])
def test_verdict_names_what_happened(answer_row, expected):
    assert verdict(answer_row) == expected


# summarize --------------------------------------------------------------------

def test_summary_counts_and_leaves_errors_out_of_the_scores():
    rows = [
        row(citations=[["b", 2]], cited_source=True, cited_every_source=True, tokens=30),
        row(refused=True, tokens=10),
        row(citations=[["b", 9]], invented=["[b, p. 9]"], finish_reason="length", tokens=60),
        row(kind="unanswerable", refused=True, tokens=8, thinking=True),
        row(error="timed out", seconds=0.0, tokens=0),
    ]
    s = summarize(rows)
    assert (s["questions"], s["errors"], s["answerable"], s["unanswerable"]) == (5, 1, 3, 1)
    assert (s["answered"], s["with_citation"], s["cited_source_page"]) == (2, 2, 1)
    assert (s["cited_every_source_page"], s["refused_unanswerable"]) == (1, 1)
    assert (s["invented_citations"], s["cut_off"], s["thinking_leaked"]) == (1, 1, 1)
    assert (s["completion_tokens"], s["seconds"], s["tokens_per_second"]) == (108, 8.0, 13.5)


def test_summary_of_only_errors_has_zero_speed():
    s = summarize([row(error="down", seconds=0.0, tokens=0)])
    assert s["errors"] == 1 and s["tokens_per_second"] == 0.0


# the real dev set and imports -------------------------------------------------

def test_every_dev_question_gets_its_evidence_chunks():
    raw_dir = PROJECT_ROOT / CONFIG["data"]["raw_dir"]
    if not any(raw_dir.glob("*.pdf")):
        pytest.skip("PDFs not downloaded (python -m scripts.download_data)")
    questions = load_questions(PROJECT_ROOT / CONFIG["data"]["dev_set"])
    chunking = CONFIG["chunking"]
    evidence = load_evidence_chunks(questions, raw_dir, chunking["chunk_words"],
                                    chunking["overlap_words"])
    for q in questions:
        assert {(c.doc_name, c.page) for c in evidence[q.id]} == {(s.doc, s.page)
                                                                  for s in q.sources}, q.id


def test_check_runs_without_the_heavy_search_libraries():
    # On a GPU server it runs next to vLLM, which brings its own PyTorch.
    code = ("import sys, scripts.check_answers; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & "
            "{'torch', 'transformers', 'sentence_transformers', 'chromadb'}))")
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
