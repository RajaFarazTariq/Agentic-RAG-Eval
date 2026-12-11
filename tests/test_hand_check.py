"""Tests for scripts/hand_check.py: the blind sample, the tick sheet and the agreement report."""

import json
import re
from types import SimpleNamespace

import pytest

from scripts.hand_check import RUBRIC, compare, draw_sample, judge_verdicts, load_hand_labels, sheet_html
from src.prompts import CORRECTNESS_SYSTEM_PROMPT


def verdict(run, qid, answer, kind):
    return {"run": run, "id": qid, "answer": answer, "verdict": kind}


VERDICTS = [verdict("4b/vanilla_rag", f"q{n}", f"answer {n}", "correct") for n in range(1, 9)] + [
    verdict("4b/vanilla_rag", "q9", "a9", "partial"), verdict("8b/rerank_rag", "q9", "a9", "partial"),
    verdict("8b/rerank_rag", "q10", "a10", "partial"),
    verdict("4b/vanilla_rag", "q11", "a11", "incorrect"), verdict("8b/vanilla_rag", "q11", "other", "incorrect"),
]


def test_the_sheet_shows_the_judges_own_definitions():
    prompt = " ".join(CORRECTNESS_SYSTEM_PROMPT.split())
    for text in RUBRIC.values():
        assert text in prompt


def test_the_sample_is_fixed_and_blind_with_one_answer_per_question_and_verdict():
    sample = draw_sample(VERDICTS, {"correct": 3, "partial": 5, "incorrect": 2}, seed=1)
    assert sample == draw_sample(VERDICTS, {"correct": 3, "partial": 5, "incorrect": 2}, seed=1)
    assert [s["item"] for s in sample] == list(range(1, 7))
    assert all("verdict" not in s for s in sample)  # nothing can reveal the judge's verdict
    ids = sorted(s["id"] for s in sample)
    assert ids.count("q9") == 1 and ids.count("q11") == 1  # one answer per question and verdict
    assert len([i for i in ids if int(i[1:]) <= 8]) == 3 and "q10" in ids  # 3 correct, 2 partial, 1 incorrect
    assert len({(s["id"], s["answer"]) for s in sample}) == len(sample)


def test_the_sheet_holds_every_answer_safely(tmp_path):
    sample = [{"item": 1, "run": "4b/vanilla_rag", "id": "q1", "answer": "Rs 100 </script><b>x</b>"}]
    questions = {"q1": SimpleNamespace(question="What fee?", reference_answer="Rs 100.")}
    page = sheet_html(sample, questions)
    data = re.search(r'<script type="application/json" id="items">(.*?)</script>', page, re.S).group(1)
    items = json.loads(data.replace("<\\/", "</"))
    assert items == [{"item": 1, "run": "4b/vanilla_rag", "id": "q1", "question": "What fee?",
                      "reference": "Rs 100.", "answer": "Rs 100 </script><b>x</b>"}]
    assert "</script><b>" not in data  # the answer cannot end the script early


def test_agreement_is_counted_per_verdict_and_weighted_by_how_often_each_occurs(tmp_path):
    sample = [{"item": 1, "run": "4b/vanilla_rag", "id": "q1", "answer": "answer 1"},
              {"item": 2, "run": "4b/vanilla_rag", "id": "q9", "answer": "a9"},
              {"item": 3, "run": "8b/rerank_rag", "id": "q10", "answer": "a10"}]
    labels_file = tmp_path / "labels.jsonl"
    labels_file.write_text("\n".join(json.dumps(label) for label in [
        {"item": 1, "run": "4b/vanilla_rag", "id": "q1", "correctness": "correct", "note": ""},
        {"item": 2, "run": "4b/vanilla_rag", "id": "q9", "correctness": "partial", "note": ""},
        {"item": 3, "run": "8b/rerank_rag", "id": "q10", "correctness": "correct", "note": "says it all"},
    ]), encoding="utf-8")
    result = compare(sample, load_hand_labels(labels_file), VERDICTS)
    assert (result["labelled"], result["agreed"]) == (3, 2)
    assert result["agreed_on_correct_or_not"] == 2  # item 3: the judge said partial, the hand correct
    assert result["by_verdict"]["partial"] == {"agreed": 1, "labelled": 2, "share_of_verdicts": 3 / 13}
    # 8 correct verdicts (all agreed) and 3 partial ones (half agreed): (8 x 1 + 3 x 0.5) / 11
    assert result["weighted_agreement"] == pytest.approx(9.5 / 11)
    assert result["disagreements"] == [{"item": 3, "run": "8b/rerank_rag", "id": "q10", "judge": "partial",
                                        "hand": "correct", "note": "says it all"}]


def test_labels_for_another_answer_or_a_changed_run_are_refused(tmp_path):
    sample = [{"item": 1, "run": "4b/vanilla_rag", "id": "q1", "answer": "answer 1"}]
    label = {"item": 1, "run": "4b/vanilla_rag", "id": "q2", "correctness": "correct"}
    with pytest.raises(ValueError, match="another answer"):
        compare(sample, {1: label}, VERDICTS)
    changed = [{**sample[0], "answer": "an older answer"}]
    with pytest.raises(ValueError, match="changed"):
        compare(changed, {1: {**label, "id": "q1"}}, VERDICTS)
    bad = tmp_path / "labels.jsonl"
    bad.write_text(json.dumps({**label, "correctness": "maybe"}), encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_hand_labels(bad)


def test_only_the_judges_own_verdicts_on_rag_systems_are_sampled(tmp_path):
    def save(model, system, rows):
        path = tmp_path / model / f"{system}.graded.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run": {"system": system}, "rows": rows}), encoding="utf-8")

    row = {"id": "q1", "answer": "x", "correctness": "correct", "correctness_by": "judge"}
    save("qwen3-4b", "llm_only", [row])
    save("qwen3-4b", "vanilla_rag", [row, {**row, "id": "q2", "correctness_by": "rule"},
                                     {**row, "id": "q3", "correctness": "error"}])
    assert judge_verdicts(tmp_path) == [verdict("qwen3-4b/vanilla_rag", "q1", "x", "correct")]
