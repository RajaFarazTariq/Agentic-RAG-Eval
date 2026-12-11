"""Tests for scripts/check_demo.py: comparing the demo's answers with the official ones."""

import json

import pytest

from scripts.check_demo import DEMO_SYSTEMS, compare, folder_name
from src.config import PROJECT_ROOT


def record(qid, answer, pages=(("policy", 1),), error="", seconds=4.0, calls=4, trace=()):
    return {"id": qid, "answer": answer, "error": error, "seconds": seconds, "llm_calls": calls,
            "retrieved": [{"doc": doc, "page": page} for doc, page in pages], "trace": list(trace)}


def test_answers_are_compared_word_for_word_with_the_official_ones():
    official = [record("q1", "Rs 100."), record("q2", "Rs 200."), record("q3", "Rs 300.")]
    demo = [record("q1", "Rs 100.", seconds=3.0),
            record("q2", "Rs 250.", pages=[("policy", 2)], seconds=9.5, calls=6,
                   trace=[{"step": "grade_documents", "fallback": "unusable grading reply"}]),
            record("q3", "", error="CUDA out of memory")]
    assert compare(demo, official) == {
        "questions": 3, "errors": 1, "same_answer": 1, "different": ["q2"], "unusable_json_replies": 1,
        "same_search_pages": 1, "mean_seconds": 6.2, "max_seconds": 9.5, "mean_llm_calls": 5.0}


def test_a_question_without_an_official_answer_is_refused():
    with pytest.raises(ValueError, match="q9"):
        compare([record("q9", "x")], [record("q1", "x")])


def test_the_check_covers_the_demos_systems_and_finds_the_official_folders():
    pytest.importorskip("gradio")
    import app

    assert set(DEMO_SYSTEMS) == set(app.LIVE_SYSTEMS)
    assert folder_name("Qwen/Qwen3-8B") == "qwen3-8b"


def test_the_saved_check_agrees_with_its_answers_and_the_readme():
    folder = PROJECT_ROOT / "results" / "demo_check"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["results"]) == 8  # 2 models x 4 systems
    for key, result in summary["results"].items():
        model, system = key.split("/")
        records = json.loads((folder / model / f"{system}.json").read_text(encoding="utf-8"))["records"]
        official = json.loads((PROJECT_ROOT / "results" / "test" / model / f"{system}.json"
                               ).read_text(encoding="utf-8"))["records"]
        assert compare(records, official) == result
    results = summary["results"].values()
    assert sum(result["same_answer"] for result in results) == 158
    assert sum(result["questions"] for result in results) == 160
    assert sum(result["errors"] + result["unusable_json_replies"] for result in results) == 0
