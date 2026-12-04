"""Tests for scripts/judge_answers.py, with a fake model in place of the judge."""

import json
import os
import subprocess
import sys

import pytest

from scripts.check_answers import choose_passages, load_evidence_chunks
from scripts.judge_answers import agreement, grade_rows, load_labels, rebuild_passages, summarize
from src.config import PROJECT_ROOT, load_config
from src.judge import Judge
from src.prompts import REFUSAL
from src.questions import load_questions
from tests.test_judge import PASSAGES, FakeClient


def row(id_, type_, answer, error=""):
    return {"id": id_, "type": type_, "question": f"{id_}?", "reference_answer": "Below 2.00.",
            "answer": answer, "error": error}


ROWS = [
    row("q1", "factual", "Below 2.00 [nust_handbook, p. 23]."),
    row("q2", "unanswerable", REFUSAL),
    row("q3", "factual", "", error="timeout"),
]


def graded_rows():
    client = FakeClient('{"reason": "Same.", "verdict": "correct"}',
                        '{"unsupported_claims": ["x"], "verdict": "unsupported"}')
    passages = {r["id"]: PASSAGES for r in ROWS}
    return grade_rows(ROWS, Judge(client), passages), client


def test_rows_are_graded_by_judge_or_rule_and_errors_are_skipped():
    graded, client = graded_rows()
    assert [g["correctness"]["verdict"] if g["correctness"] else None for g in graded] == \
        ["correct", "correct", None]
    assert graded[0]["faithfulness"]["verdict"] == "unsupported"
    assert graded[1]["correctness"]["by"] == "rule" and graded[1]["faithfulness"] is None
    assert len(client.calls) == 2  # only q1 needed the judge


def test_summary_counts_verdicts_and_judge_tokens():
    summary = summarize(graded_rows()[0])
    assert summary["graded"] == 2 and summary["correctness"] == {"correct": 2}
    assert summary["correctness_by_judge"] == 1
    assert summary["faithfulness"] == {"unsupported": 1}
    assert (summary["judge_prompt_tokens"], summary["judge_completion_tokens"]) == (200, 40)


def test_agreement_counts_matches_and_lists_disagreements():
    labels = {"q1": {"id": "q1", "correctness": "correct", "faithfulness": "supported",
                     "note": "all in the passage"},
              "q2": {"id": "q2", "correctness": "correct"}}
    agree = agreement(graded_rows()[0], labels)
    assert agree["correctness"] == {"compared": 2, "agree": 2,
                                    "compared_judge_only": 1, "agree_judge_only": 1}
    assert agree["faithfulness"]["compared"] == 1 and agree["faithfulness"]["agree"] == 0
    [disagreement] = agree["disagreements"]
    assert disagreement["id"] == "q1" and disagreement["judge"] == "unsupported"
    assert disagreement["note"] == "all in the passage"


def test_labels_are_read_and_checked(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"id": "a", "correctness": "partial", "note": "half"}\n\n'
                    '{"id": "b", "correctness": "correct", "faithfulness": "supported"}\n',
                    encoding="utf-8")
    assert set(load_labels(path)) == {"a", "b"}
    path.write_text('{"id": "a", "correctness": "mostly right"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_labels(path)


def pdfs_missing() -> bool:
    return not any((PROJECT_ROOT / load_config()["data"]["raw_dir"]).glob("*.pdf"))


@pytest.mark.skipif(pdfs_missing(), reason="PDFs not downloaded (python -m scripts.download_data)")
def test_passages_are_rebuilt_as_the_answer_check_chose_them():
    config = load_config()
    questions = load_questions(PROJECT_ROOT / config["data"]["dev_set"])
    evidence = load_evidence_chunks(questions, PROJECT_ROOT / config["data"]["raw_dir"],
                                    config["chunking"]["chunk_words"],
                                    config["chunking"]["overlap_words"])
    chosen = choose_passages(questions, evidence, config["retrieval"]["top_k"])
    rows = [{"id": q.id, "passages": [[c.doc_name, c.page] for c in chosen[q.id]]}
            for q in questions]

    passages = rebuild_passages(rows, config)
    assert [p.text for p in passages["dev-01"]] == [c.text for c in chosen["dev-01"]]

    rows[0]["passages"] = rows[0]["passages"][::-1] + [["other_doc", 1]]
    with pytest.raises(ValueError, match="differ"):
        rebuild_passages(rows, config)


def test_a_missing_api_key_stops_the_script_with_a_clear_message(tmp_path):
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"model": "m", "answers": []}), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
    result = subprocess.run(
        [sys.executable, "-m", "scripts.judge_answers", str(answers)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False, env=env,
    )
    assert result.returncode == 1 and "GROQ_API_KEY" in result.stderr
