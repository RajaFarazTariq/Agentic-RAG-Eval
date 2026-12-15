"""Tests for scripts/build_explorer.py: the static page of every official answer."""

import json
import re

import pytest
import yaml

from scripts.build_explorer import MARKER, answer_view, build, explorer_data, page_html, results_table
from scripts.results_table import load_reports
from src.config import PROJECT_ROOT, load_config
from src.demo import SYSTEM_LABELS, Document, load_official, read_documents
from src.questions import load_questions

OUR_TAGS = re.compile(r"</?(a|b|i)( [^>]*)?>")
DOCS = {"fee_policy": Document("HEC Fee Refund Policy", "https://hec.gov.pk/refund.pdf")}
SETTINGS = {"top_k": 3, "rerank_candidates": 20}


@pytest.fixture(scope="module")
def data():
    questions = load_questions(PROJECT_ROOT / "data" / "eval" / "questions.jsonl")
    official = load_official(PROJECT_ROOT / "results" / "test")
    return explorer_data(questions, official, read_documents(), load_config()["retrieval"])


def test_every_official_answer_is_on_the_page_with_its_passages_stored_once(data):
    assert len(data["questions"]) == 100 and data["models"] == ["Qwen3-8B", "Qwen3-4B"]
    answers = [answer for by_model in data["answers"].values() for by_system in by_model.values()
               for answer in by_system.values()]
    assert len(answers) == 1000  # 100 questions x 2 models x 5 systems
    shown = {passage for answer in answers for passage in answer["passages"]}
    assert shown == set(data["passages"]) and len(shown) == 363
    graph = data["answers"]["test-079"]["Qwen3-8B"]["agentic_rag"]
    assert len(graph["steps"]) == 12 and graph["steps"][0].startswith("<b>Route</b>")


def test_text_from_documents_and_models_cannot_become_html(data):
    pieces = [answer[key] for by_model in data["answers"].values() for by_system in by_model.values()
              for answer in by_system.values() for key in ("answer", "verdict")]
    pieces += [step for by_model in data["answers"].values() for by_system in by_model.values()
               for answer in by_system.values() for step in answer["steps"]]
    pieces += [part for passage in data["passages"].values() for part in passage.values()]
    pieces += [question[key] for question in data["questions"] for key in ("question", "key", "choice")]
    assert not [piece for piece in pieces if "<" in OUR_TAGS.sub("", piece)]


def test_an_answer_reads_as_on_the_demo():
    row = {"correctness": "partial", "correctness_by": "judge", "faithfulness": "unsupported",
           "scores": {"refused": False}, "answer": "Rs <100> [fee_policy, p. 6]\nand more.", "seconds": 2.04,
           "llm_calls": 1, "trace": [], "passages": [{"id": "fee_policy:p6:c0", "doc": "fee_policy", "page": 6}]}
    view = answer_view("rerank_rag", row, DOCS, SETTINGS)
    assert view == {
        "kind": "partial", "verdict": "◐ Partly correct · makes a claim its passages do not back",
        "answer": 'Rs &lt;100&gt; <a href="https://hec.gov.pk/refund.pdf#page=6" target="_blank" '
                  'rel="noopener">fee_policy, p. 6</a>\nand more.',
        "cost": "2.0 s · 1 model call",
        "steps": ["<b>Search</b>: the question finds 20 candidate passages.",
                  "<b>Rerank</b>: the reranker keeps the best 3.", "<b>Answer</b> from them."],
        "passages": ["fee_policy:p6:c0"]}
    no_documents = answer_view("llm_only", {**row, "passages": []}, DOCS, SETTINGS)
    assert no_documents["steps"] == ["<b>Answer</b> from the model's memory, without searching the documents."]


def test_the_accuracy_table_shows_the_readmes_numbers():
    table = results_table(load_reports(PROJECT_ROOT / "results" / "test"))
    rows = re.findall(r"<tr><td>(.*?)</td>(.*?)</tr>", table)
    assert [label for label, _ in rows] == list(SYSTEM_LABELS.values())
    reranker = dict(rows)["System 3: RAG + reranker"]
    assert "<b>86%</b> <span class=\"muted\">(78–91%)</span>" in reranker and "<b>84%</b>" in reranker


def test_the_data_cannot_end_its_script_tag_early():
    page = page_html({"answers": "x </script><b>bold</b>"}, "<table></table>")
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    assert json.loads(data.replace("<\\/", "</")) == {"answers": "x </script><b>bold</b>"}
    assert not re.search(r"%[A-Z]+%", page)  # every placeholder of the template is filled


def test_the_page_plays_the_recorded_demo_and_says_how_it_was_made():
    page = page_html({}, "<table></table>")
    section = re.search(r'<section id="live-demo">(.*?)</section>', page, re.S).group(1)
    assert '<video controls preload="metadata" poster="demo_poster.jpg">' in section
    assert '<source src="demo.mp4" type="video/mp4"' in section
    # the video is uploaded to the Space separately: without it, the player is hidden, not broken
    assert "onerror=\"document.getElementById('live-demo').hidden = true\"" in section
    assert len(re.findall(r"<li>", section)) == 4
    note = " ".join(section.split())
    assert "with Qwen3-8B and system 5" in note and "development set, which is not scored" in note
    assert "The answers are not edited" in note and "each answer shows its real time" in note


def test_the_space_folder_is_a_static_page_with_its_settings(tmp_path):
    out = tmp_path / "explorer"
    assert {path.as_posix() for path in build(out)} == {"index.html", "README.md", "LICENSE", "demo_poster.jpg"}
    assert (out / "demo_poster.jpg").read_bytes() == (PROJECT_ROOT / "assets" / "demo_poster.jpg").read_bytes()
    settings = yaml.safe_load((out / "README.md").read_text(encoding="utf-8").split("---")[1])
    assert settings["sdk"] == "static" and settings["app_file"] == "index.html"
    assert settings["license"] == "other" and len(settings["short_description"]) <= 60
    assert b"\r\n" not in (out / "index.html").read_bytes()
    build(out)  # a folder this script wrote is replaced
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(FileExistsError):
        build(other)
    assert (out / MARKER).is_file()
