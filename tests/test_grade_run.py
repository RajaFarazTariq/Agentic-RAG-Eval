"""Tests for scripts/grade_run.py, with a fake model in place of the judge."""

import json
import sys
from pathlib import Path

import pytest

import scripts.common as common
import scripts.grade_run as grade_run
from scripts.common import write_json
from scripts.grade_run import grade_record, graded_path, match_questions, reusable
from src.judge import Judge
from src.prompts import REFUSAL
from src.questions import Question, Source
from tests.test_judge import FakeClient

FACTUAL = Question(id="q1", question="Below what CGPA?", type="factual", reference_answer="Below 2.00.",
                   sources=(Source("nust", 23, "less than 2.00"),))
UNANSWERABLE = Question(id="q2", question="IELTS score?", type="unanswerable",
                        reference_answer="Not in the documents.")
CORRECT = '{"reason": "Same.", "verdict": "correct"}'
SUPPORTED = '{"unsupported_claims": [], "verdict": "supported"}'


def record(q, answer, retrieved=True, error=""):
    return {"id": q.id, "type": q.type, "question": q.question, "answer": answer, "error": error,
            "citations": [["nust", 23]] if "[nust" in answer else [],
            "retrieved": [{"id": "c", "doc": "nust", "page": 23, "score": 0.7,
                           "text": "Probation if CGPA is less than 2.00."}] if retrieved else None,
            "seconds": 12.0, "llm_calls": 1, "prompt_tokens": 900, "completion_tokens": 30}


def test_an_answer_gets_code_scores_and_both_judge_grades():
    client = FakeClient(CORRECT, SUPPORTED)
    row = grade_record(FACTUAL, record(FACTUAL, "Below 2.00 [nust, p. 23]."), Judge(client))
    assert (row["correctness"], row["correctness_by"], row["faithfulness"]) == ("correct", "judge", "supported")
    assert row["scores"]["context_recall"] == 1.0 and row["scores"]["cited_source"] is True
    assert row["judge_tokens"] == 240  # two calls of 100 + 20 tokens
    assert "[1] Source: nust, page 23" in client.calls[1][1]["content"]  # the retrieved passage


def test_without_retrieval_only_correctness_is_judged():
    client = FakeClient(CORRECT)
    row = grade_record(FACTUAL, record(FACTUAL, "Below 2.00.", retrieved=False), Judge(client))
    assert row["faithfulness"] is None and row["scores"]["context_recall"] is None
    assert len(client.calls) == 1


def test_refusals_and_run_errors_need_no_judge_call():
    client = FakeClient()
    refused = grade_record(UNANSWERABLE, record(UNANSWERABLE, REFUSAL), Judge(client))
    failed = grade_record(FACTUAL, record(FACTUAL, "", error="timeout"), Judge(client))
    assert (refused["correctness"], refused["correctness_by"]) == ("correct", "rule")
    assert failed["correctness"] is None and failed["error"] == "timeout"
    assert client.calls == []


def test_records_must_match_the_question_file():
    good = record(FACTUAL, "x")
    assert match_questions([good], [FACTUAL, UNANSWERABLE]) == {"q1": FACTUAL}
    with pytest.raises(ValueError, match="q1"):
        match_questions([{**good, "question": "Something else?"}], [FACTUAL])


def test_earlier_grades_are_reused_only_for_the_same_answer_without_judge_errors():
    rec = record(FACTUAL, "Below 2.00.")
    old = {"answer": "Below 2.00.", "correctness": "correct", "faithfulness": "supported"}
    assert reusable(old, rec)
    assert not reusable({**old, "answer": "Below 2.50."}, rec)
    assert not reusable({**old, "faithfulness": "error"}, rec)
    assert not reusable(None, rec)


def write_run(tmp_path, records):
    """A question file with both questions, and a run file with the given answers."""
    questions_file = tmp_path / "questions.jsonl"
    questions_file.write_text("\n".join(json.dumps({
        "id": q.id, "question": q.question, "type": q.type, "reference_answer": q.reference_answer,
        "sources": [vars(s) for s in q.sources]}) for q in (FACTUAL, UNANSWERABLE)), encoding="utf-8")
    run_file = tmp_path / "vanilla.json"
    run_file.write_text(json.dumps({
        "run": {"system": "vanilla_rag", "questions_file": str(questions_file), "llm": {"model": "m"}},
        "records": records}), encoding="utf-8")
    return run_file


def grade(run_file, client, monkeypatch, *options):
    """Run grade_run.py on the run file, with the fake client as the judge."""
    client.model, client.base_url, client.extra_body = "judge-model", "http://judge/v1", {}
    monkeypatch.setattr(Judge, "from_config", classmethod(lambda cls, settings: cls(client)))
    monkeypatch.setattr(sys, "argv", ["grade_run", str(run_file), *options])
    grade_run.main()


def test_grading_a_run_file_writes_grades_and_summary(tmp_path, monkeypatch):
    run_file = write_run(tmp_path, [record(FACTUAL, "Below 2.00 [nust, p. 23]."),
                                    record(UNANSWERABLE, REFUSAL)])
    grade(run_file, FakeClient(CORRECT, SUPPORTED), monkeypatch)

    report = json.loads(graded_path(run_file).read_text(encoding="utf-8"))
    assert report["summary"]["accuracy"] == 1.0 and report["summary"]["refusal_accuracy"] == 1.0
    assert [r["correctness"] for r in report["rows"]] == ["correct", "correct"]
    assert graded_path(run_file).name == "vanilla.graded.json"


def test_a_stopped_grading_keeps_the_answers_graded_so_far(tmp_path, monkeypatch):
    run_file = write_run(tmp_path, [record(FACTUAL, "Below 2.00 [nust, p. 23]."),
                                    record(UNANSWERABLE, "Band 6.5 [nust, p. 23].")])
    with pytest.raises(IndexError):  # the fake judge has no reply left for the second answer
        grade(run_file, FakeClient(CORRECT, SUPPORTED), monkeypatch)
    saved = json.loads(graded_path(run_file).read_text(encoding="utf-8"))
    assert [r["id"] for r in saved["rows"]] == ["q1"]

    client = FakeClient(SUPPORTED)  # --resume judges only the second answer
    grade(run_file, client, monkeypatch, "--resume")
    report = json.loads(graded_path(run_file).read_text(encoding="utf-8"))
    assert [(r["id"], r["correctness"]) for r in report["rows"]] == [("q1", "correct"), ("q2", "incorrect")]
    assert len(client.calls) == 1 and report["summary"]["questions"] == 2


def test_a_stopped_resume_keeps_the_earlier_grades_it_had_not_reached(tmp_path, monkeypatch):
    run_file = write_run(tmp_path, [record(FACTUAL, "Below 2.00 [nust, p. 23]."),
                                    record(UNANSWERABLE, REFUSAL)])
    grade(run_file, FakeClient(CORRECT, SUPPORTED), monkeypatch)
    path = graded_path(run_file)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["rows"][0]["faithfulness"] = "error"  # as if the judge had failed on the first answer
    path.write_text(json.dumps(report), encoding="utf-8")

    def stop_after_saving(*args, **kwargs):  # the grading stops right after its first save
        write_json(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(grade_run, "write_json", stop_after_saving)
    with pytest.raises(KeyboardInterrupt):
        grade(run_file, FakeClient(CORRECT, SUPPORTED), monkeypatch, "--resume")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [(r["id"], r["faithfulness"]) for r in saved["rows"]] == [("q1", "supported"), ("q2", None)]
    assert saved["summary"]["questions"] == 2


def test_a_newer_run_with_the_same_answers_keeps_the_grades_but_not_the_old_costs(tmp_path, monkeypatch):
    first = record(FACTUAL, "Below 2.00 [nust, p. 23].")
    run_file = write_run(tmp_path, [first, record(UNANSWERABLE, REFUSAL)])
    grade(run_file, FakeClient(CORRECT, SUPPORTED), monkeypatch)

    # The same answer from a newer run: slower, one more model call, another page found.
    moved = [{**first["retrieved"][0], "page": 40}]
    newer = {**first, "seconds": 20.0, "llm_calls": 2, "retrieved": moved}
    run_file = write_run(tmp_path, [newer, record(UNANSWERABLE, REFUSAL)])
    client = FakeClient()  # no judge call is needed
    grade(run_file, client, monkeypatch, "--resume")

    report = json.loads(graded_path(run_file).read_text(encoding="utf-8"))
    row = report["rows"][0]
    assert (row["correctness"], row["faithfulness"]) == ("correct", "supported") and client.calls == []
    assert (row["seconds"], row["llm_calls"], row["scores"]["context_recall"]) == (20.0, 2, 0.0)
    assert report["summary"]["mean_llm_calls"] == 1.5


def test_saving_tries_again_while_another_program_holds_the_file(tmp_path, monkeypatch):
    real_replace, attempts = Path.replace, []

    def held_twice(self, target):  # like an antivirus reading the file for a moment
        attempts.append(target)
        if len(attempts) <= 2:
            raise PermissionError("[WinError 5] Access is denied")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", held_twice)
    monkeypatch.setattr(common.time, "sleep", lambda seconds: None)
    write_json(tmp_path / "a.json", {"x": 1})
    assert len(attempts) == 3 and json.loads((tmp_path / "a.json").read_text(encoding="utf-8")) == {"x": 1}

    attempts.clear()
    with pytest.raises(PermissionError):  # still held after the last try: the error is not hidden
        write_json(tmp_path / "b.json", {"x": 2}, tries=2)
