"""Tests for src/questions.py and for the question sets themselves (dev, test and routing sets)."""

import json
import re
from collections import Counter
from functools import cache

import pytest

from scripts.download_data import read_sources
from src.config import PROJECT_ROOT, load_config
from src.ingest import clean_text, load_pdf
from src.prompts import ROUTE_SYSTEM_PROMPT
from src.questions import Question, Source, load_questions, validate_questions

CONFIG = load_config()
DEV_SET = PROJECT_ROOT / CONFIG["data"]["dev_set"]
TEST_SET = PROJECT_ROOT / CONFIG["data"]["test_set"]
ROUTING_SET = PROJECT_ROOT / CONFIG["data"]["routing_set"]
RAW_DIR = PROJECT_ROOT / CONFIG["data"]["raw_dir"]
QUESTION_SETS = pytest.mark.parametrize("path", [DEV_SET, TEST_SET], ids=["dev", "test"])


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
    ({"type": "off_topic"}, "must have no sources"),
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


# --- the dev set and the test set -----------------------------------------------------

@QUESTION_SETS
def test_question_set_is_well_formed(path):
    assert validate_questions(load_questions(path)) == []


@pytest.mark.parametrize("path, mix", [
    (DEV_SET, {"factual": 6, "multi_hop": 3, "table": 2, "unanswerable": 2, "paraphrase": 2}),
    (TEST_SET, {"factual": 40, "multi_hop": 20, "table": 15, "unanswerable": 15, "paraphrase": 10}),
], ids=["dev", "test"])
def test_question_set_has_the_planned_mix_of_question_types(path, mix):
    assert Counter(q.type for q in load_questions(path)) == mix


@QUESTION_SETS
def test_question_set_cites_only_listed_documents(path):
    listed = {source["file"].removesuffix(".pdf") for source in read_sources()}
    cited = {s.doc for q in load_questions(path) for s in q.sources}
    assert cited <= listed, f"not in data/sources.csv: {sorted(cited - listed)}"


def test_every_document_has_at_least_one_test_question():
    listed = {source["file"].removesuffix(".pdf") for source in read_sources()}
    cited = {s.doc for q in load_questions(TEST_SET) for s in q.sources}
    assert listed <= cited, f"no test question uses: {sorted(listed - cited)}"


def test_dev_and_test_sets_share_no_ids_or_questions():
    dev, test = load_questions(DEV_SET), load_questions(TEST_SET)
    assert not {q.id for q in dev} & {q.id for q in test}
    assert not {q.question.casefold() for q in dev} & {q.question.casefold() for q in test}


def test_the_routing_set_mixes_off_topic_messages_with_questions_the_documents_lack():
    routing = load_questions(ROUTING_SET)
    assert validate_questions(routing) == []
    assert Counter(q.type for q in routing) == {"off_topic": 10, "unanswerable": 5}
    others = load_questions(DEV_SET) + load_questions(TEST_SET)
    assert not {q.id for q in routing} & {q.id for q in others}
    # The router is not checked on the examples its own prompt shows it.
    examples = re.findall(r"MESSAGE: (.*)", ROUTE_SYSTEM_PROMPT)
    assert len(examples) == 2 and not {e.casefold() for e in examples} & {q.question.casefold() for q in routing}


@cache
def page_texts(doc: str) -> dict[int, str]:
    return {page.page: page.text for page in load_pdf(RAW_DIR / f"{doc}.pdf")}


@QUESTION_SETS
def test_every_evidence_quote_is_on_its_stated_page(path):
    if not any(RAW_DIR.glob("*.pdf")):
        pytest.skip("PDFs not downloaded (python -m scripts.download_data)")
    missing = [
        f"{q.id}: {s.doc} p. {s.page}"
        for q in load_questions(path)
        for s in q.sources
        if clean_text(s.evidence) not in page_texts(s.doc).get(s.page, "")
    ]
    assert not missing, f"evidence not found on the stated page: {missing}"
