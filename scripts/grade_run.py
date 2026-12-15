"""Grade a saved run (the second step of an evaluation) and print its summary.

Run from the repo root, with GROQ_API_KEY set:
    python -m scripts.grade_run results/dev/vanilla_rag.json
    python -m scripts.grade_run results/dev/vanilla_rag.json --resume   # keep earlier grades

Rules and the judge (src/judge.py) decide correctness and faithfulness; plain code measures
refusals, retrieval and citations (src/evaluate.py). Writes <run>.graded.json next to the
run file, with every grade and the summary, after each answer: a stopped grading (a rate
limit, a closed laptop) continues with --resume.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from scripts.common import use_utf8_output, write_json
from scripts.run_system import git_commit
from src.config import PROJECT_ROOT, load_config
from src.evaluate import code_scores, summarize_run
from src.judge import ERROR, Judge
from src.llm import LLMError
from src.questions import Question, load_questions
from src.search_result import SearchResult


def graded_path(run_path: Path) -> Path:
    """Where the grades of a run file go: answers.json -> answers.graded.json."""
    return run_path.with_name(run_path.stem + ".graded.json")


def match_questions(records: list[dict[str, Any]], questions: list[Question]) -> dict[str, Question]:
    """Each record's question, checked to be the same question that was answered."""
    by_id = {q.id: q for q in questions}
    for r in records:
        q = by_id.get(r["id"])
        if q is None or q.question != r["question"]:
            raise ValueError(f"{r['id']}: not the same question as in the question file")
    return {r["id"]: by_id[r["id"]] for r in records}


# What the judge decided about an answer: the only part of a row kept by --resume.
JUDGE_FIELDS = ("correctness", "correctness_by", "correctness_reason", "faithfulness",
                "unsupported_claims", "judge_tokens")


def code_row(q: Question, record: dict[str, Any]) -> dict[str, Any]:
    """One answer's row without the judge's grades: code scores, and the run's time and costs."""
    retrieved = record["retrieved"]
    scores = code_scores(q, record["answer"], [(doc, int(page)) for doc, page in record["citations"]],
                         None if retrieved is None else [(h["doc"], int(h["page"])) for h in retrieved])
    return {
        "id": q.id, "type": q.type, "question": q.question, "answer": record["answer"],
        "error": record["error"], "scores": scores, "correctness": None, "correctness_by": "",
        "correctness_reason": "", "faithfulness": None, "unsupported_claims": [],
        "judge_tokens": 0, "seconds": record["seconds"], "llm_calls": record["llm_calls"],
        "prompt_tokens": record["prompt_tokens"], "completion_tokens": record["completion_tokens"],
    }


def grade_record(q: Question, record: dict[str, Any], judge: Judge) -> dict[str, Any]:
    """Code scores and judge grades for one answer (an answer the run failed on is not judged)."""
    row = code_row(q, record)
    if record["error"]:
        return row
    retrieved = record["retrieved"]
    passages = None if retrieved is None else [
        SearchResult(h["id"], h["text"], h["score"], {"doc_name": h["doc"], "page": h["page"]})
        for h in retrieved]
    grades = judge.grade(q.question, q.reference_answer, q.type != "unanswerable",
                         record["answer"], passages)
    row.update(correctness=grades.correctness.verdict, correctness_by=grades.correctness.by,
               correctness_reason=grades.correctness.reason,
               judge_tokens=grades.correctness.prompt_tokens + grades.correctness.completion_tokens)
    if grades.faithfulness:
        row.update(faithfulness=grades.faithfulness.verdict,
                   unsupported_claims=list(grades.faithfulness.claims))
        row["judge_tokens"] += grades.faithfulness.prompt_tokens + grades.faithfulness.completion_tokens
    return row


def reusable(old: dict[str, Any] | None, record: dict[str, Any]) -> bool:
    """An earlier grade can be kept if it graded this same answer and the judge did not fail."""
    return (old is not None and old["answer"] == record["answer"] and not record["error"]
            and ERROR not in (old["correctness"], old["faithfulness"]))


def reuse_grades(old: dict[str, Any], q: Question, record: dict[str, Any]) -> dict[str, Any]:
    """The earlier row's judge grades, with this record's code scores, time and costs.

    The same answer can come from a newer run (with another time and number of model calls),
    so only the judge's verdicts are kept.
    """
    return {**code_row(q, record), **{key: old[key] for key in JUDGE_FIELDS}}


def percent(value: float | None) -> str:
    """A share as a whole percentage, e.g. "86%"; "-" when there is none."""
    return "-" if value is None else f"{value:.0%}"


def print_summary(s: dict[str, Any]) -> None:
    """Print a graded run's summary: accuracy, refusals, faithfulness, recall, citations, cost."""
    print(f"\nQuestions: {s['questions']}  (run errors: {s['errors']})")
    print(f"Accuracy (correct answers, refusals included):  {percent(s['accuracy'])}"
          f"   verdicts: {s['correctness']}")
    print(f"  answerable questions answered correctly:     {percent(s['answerable_accuracy'])}")
    print(f"  unanswerable questions refused:              {percent(s['refusal_accuracy'])}")
    print(f"  answerable questions wrongly refused:        {percent(s['false_refusal_rate'])}")
    print(f"Faithfulness (answers backed by passages):     {percent(s['faithfulness'])}")
    print(f"Context recall (source pages retrieved):       {percent(s['context_recall'])}")
    print(f"Citation accuracy (cites a source page):       {percent(s['citation_accuracy'])}"
          f"   invented citations: {s['invented_citations']}")
    print(f"Per question: {s['mean_seconds']} s mean, {s['median_seconds']} s median, "
          f"{s['mean_llm_calls']} LLM calls, {s['mean_completion_tokens']} tokens written")
    print("\nBy type:      questions  correct  partial  accuracy")
    for kind, t in s["by_type"].items():
        print(f"  {kind:13} {t['questions']:6} {t['correct']:8} {t['partial']:8}   {percent(t['accuracy'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade a saved run and print its summary.")
    parser.add_argument("run", type=Path, help="answers file written by scripts.run_system")
    parser.add_argument("--resume", action="store_true",
                        help="keep the judge's grades from an earlier grading of the same answers "
                             "(times, model calls and code scores always come from the run file)")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set judge.extra_body={reasoning_effort: medium} (repeatable)",
    )
    args = parser.parse_args()

    use_utf8_output()
    config = load_config(overrides=args.set)
    out = graded_path(args.run)
    try:
        judge = Judge.from_config(config["judge"])  # first, so a missing key stops us at once
        saved = json.loads(args.run.read_text(encoding="utf-8"))
        questions = match_questions(saved["records"],
                                    load_questions(PROJECT_ROOT / saved["run"]["questions_file"]))
    except (LLMError, OSError, ValueError, KeyError) as err:
        sys.exit(f"Cannot start: {err}")

    earlier = {}
    if args.resume and out.exists():
        earlier = {row["id"]: row for row in json.loads(out.read_text(encoding="utf-8"))["rows"]}
    print(f"Grading {len(saved['records'])} answers of {saved['run']['system']} "
          f"({saved['run']['llm']['model']}) with {judge.client.model}\n")
    judge_info = {"model": judge.client.model, "base_url": judge.client.base_url,
                  "extra_body": judge.client.extra_body, "code_version": git_commit()}
    records, rows = saved["records"], []
    for i, record in enumerate(records):
        old, q = earlier.get(record["id"]), questions[record["id"]]
        new = not reusable(old, record)
        row = grade_record(q, record, judge) if new else reuse_grades(old, q, record)
        rows.append(row)
        print(f"{row['id']:9} {row['type']:13} {str(row['correctness']):10} "
              f"{str(row['faithfulness']):12} {row['correctness_reason'][:70]}", flush=True)
        if new:  # saved after every new grade, so a stopped grading loses nothing: --resume continues it
            ahead = [reuse_grades(earlier[r["id"]], questions[r["id"]], r) for r in records[i + 1:]
                     if reusable(earlier.get(r["id"]), r)]
            write_json(out, {"run": saved["run"], "judge": judge_info,
                             "summary": summarize_run(rows + ahead), "rows": rows + ahead})
    write_json(out, {"run": saved["run"], "judge": judge_info, "summary": summarize_run(rows), "rows": rows})

    print_summary(summarize_run(rows))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
