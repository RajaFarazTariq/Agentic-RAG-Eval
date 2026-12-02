"""Tests for src/questions.py and for the dev set itself (data/eval/dev.jsonl)."""

import json
from collections import Counter
from functools import cache

import pytest

from scripts.download_data import read_sources
from src.config import PROJECT_ROOT, load_config
from src.ingest import clean_text, load_pdf
from src.questions import Question, Source, load_questions, validate_questions

CONFIG = load_config()
DEV_SET = PROJECT_ROOT / CONFIG["data"]["dev_set"]
RAW_DIR = PROJECT_ROOT / CONFIG["data"]["raw_dir"]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


GOOD = {"id": "q1", "question": "Q?", "type": "factual", "reference_answer": "A.",
        "sources": [{"doc": "policy", "page": 3, "evidence": "exact text"}]}


# --- the loader and the validator -----------------------------------------------------

def test_load_reads_questions_and_sources(tmp_path):
    path = tmp_path / "set.jsonl"
    write_jsonl(path, [GOOD, {**GOOD, "id": "q2", "type": "unanswerable", "sources": []}])
    questions = load_questions(path)
    assert [q.id for q in questions] == ["q1", "q2"]
    assert questions[0].sources == (Source(doc="policy", page=3, evidence="exact text"),)
    assert questions[1].sources == ()


def test_load_names_the_bad_line(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text(json.dumps(GOOD) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_questions(path)


def test_validate_accepts_a_good_set():
    assert validate_questions([Question(**{**GOOD, "sources": (Source("policy", 3, "x"),)})]) == []


@pytest.mark.parametrize("change, problem", [
    ({"type": "guess"}, "unknown type"),
    ({"type": "unanswerable"}, "must have no sources"),
    ({"sources": ()}, "at least one source"),
    ({"type": "multi_hop"}, "at least two sources"),
    ({"reference_answer": " "}, "empty"),
])
def test_validate_reports_each_kind_of_problem(change, problem):
    question = Question(**{**GOOD, "sources": (Source("policy", 3, "x"),), **change})
    assert any(problem in message for message in validate_questions([question]))


def test_validate_reports_duplicate_ids():
    question = Question(**{**GOOD, "sources": (Source("policy", 3, "x"),)})
    assert any("duplicate" in message for message in validate_questions([question, question]))


# --- the dev set ----------------------------------------------------------------------

def test_dev_set_is_well_formed():
    assert validate_questions(load_questions(DEV_SET)) == []


def test_dev_set_has_the_planned_mix_of_question_types():
    counts = Counter(q.type for q in load_questions(DEV_SET))
    assert counts == {"factual": 6, "multi_hop": 3, "table": 2, "unanswerable": 2, "paraphrase": 2}


def test_dev_set_cites_only_listed_documents():
    listed = {source["file"].removesuffix(".pdf") for source in read_sources()}
    cited = {s.doc for q in load_questions(DEV_SET) for s in q.sources}
    assert cited <= listed, f"not in data/sources.csv: {sorted(cited - listed)}"


@cache
def page_texts(doc: str) -> dict[int, str]:
    return {page.page: page.text for page in load_pdf(RAW_DIR / f"{doc}.pdf")}


def test_every_evidence_quote_is_on_its_stated_page():
    if not any(RAW_DIR.glob("*.pdf")):
        pytest.skip("PDFs not downloaded (python -m scripts.download_data)")
    missing = [
        f"{q.id}: {s.doc} p. {s.page}"
        for q in load_questions(DEV_SET)
        for s in q.sources
        if clean_text(s.evidence) not in page_texts(s.doc).get(s.page, "")
    ]
    assert not missing, f"evidence not found on the stated page: {missing}"
