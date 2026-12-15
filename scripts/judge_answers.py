"""Grade a saved answer check with the judge, and compare the judge with hand labels.

Takes the JSON that `python -m scripts.check_answers --json` writes, shows the judge
the same passages the model saw, and grades every answer for correctness and support
(src/judge.py). With --labels, it reports how often the judge agrees with grades
given by hand, and lists every disagreement.

Run from the repo root, with the PDFs downloaded and GROQ_API_KEY set:
    python -m scripts.judge_answers answers.json
    python -m scripts.judge_answers answers.json --labels labels.jsonl --json graded.json

A labels file has one JSON object per line:
    {"id": "dev-03", "correctness": "partial", "faithfulness": "supported", "note": "..."}
"faithfulness" may be left out where it does not apply (a refusal).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scripts.check_answers import as_search_results, choose_passages, load_evidence_chunks
from scripts.common import use_utf8_output
from src.config import PROJECT_ROOT, load_config
from src.judge import CORRECTNESS, ERROR, FAITHFULNESS, Judge
from src.llm import LLMError
from src.questions import load_questions
from src.search_result import SearchResult


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    """Hand labels by question id, checked for known verdicts."""
    labels = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        label = json.loads(line)
        if label.get("correctness") not in CORRECTNESS:
            raise ValueError(f"{path.name} line {number}: correctness must be one of {CORRECTNESS}")
        if label.get("faithfulness") not in (None, *FAITHFULNESS):
            raise ValueError(f"{path.name} line {number}: faithfulness must be one of "
                             f"{FAITHFULNESS} or left out")
        labels[label["id"]] = label
    return labels


def rebuild_passages(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, list[SearchResult]]:
    """The passages each answer was written from, rebuilt exactly as check_answers chose them.

    Raises ValueError if they differ from the pages saved with the run (another setup).
    """
    questions = load_questions(PROJECT_ROOT / config["data"]["dev_set"])
    evidence = load_evidence_chunks(
        questions, PROJECT_ROOT / config["data"]["raw_dir"],
        config["chunking"]["chunk_words"], config["chunking"]["overlap_words"],
    )
    chosen = choose_passages(questions, evidence, config["retrieval"]["top_k"])
    passages = {}
    for row in rows:
        chunks = chosen.get(row["id"])
        if chunks is None:
            raise ValueError(f"{row['id']} is not in the dev set")
        if [[c.doc_name, c.page] for c in chunks] != row["passages"]:
            raise ValueError(f"{row['id']}: the passages differ from the saved run")
        passages[row["id"]] = as_search_results(chunks)
    return passages


def grade_rows(rows: list[dict[str, Any]], judge: Judge,
               passages: dict[str, list[SearchResult]]) -> list[dict[str, Any]]:
    """Grade every answer that has no error, printing one line each."""
    graded = []
    for row in rows:
        result = {"id": row["id"], "type": row["type"], "answer": row["answer"],
                  "correctness": None, "faithfulness": None}
        if row["error"]:
            print(f"{row['id']:7} skipped: the answer run had an error")
        else:
            grades = judge.grade(row["question"], row["reference_answer"],
                                 row["type"] != "unanswerable", row["answer"],
                                 passages[row["id"]])
            result["correctness"] = asdict(grades.correctness)
            result["faithfulness"] = asdict(grades.faithfulness) if grades.faithfulness else None
            faithful = grades.faithfulness.verdict if grades.faithfulness else "-"
            print(f"{row['id']:7} {row['type']:13} {grades.correctness.verdict:9} "
                  f"({grades.correctness.by:5}) {faithful:11} {grades.correctness.reason[:90]}")
        graded.append(result)
    return graded


def summarize(graded: list[dict[str, Any]]) -> dict[str, Any]:
    """Verdict counts and the judge tokens spent."""
    done = [g for g in graded if g["correctness"]]
    grades = [g["correctness"] for g in done] + [g["faithfulness"] for g in done if g["faithfulness"]]
    return {
        "answers": len(graded),
        "graded": len(done),
        "correctness": dict(Counter(g["correctness"]["verdict"] for g in done)),
        "correctness_by_judge": sum(g["correctness"]["by"] == "judge" for g in done),
        "faithfulness": dict(Counter(g["faithfulness"]["verdict"] for g in done if g["faithfulness"])),
        "errors": sum(grade["verdict"] == ERROR for grade in grades),
        "judge_prompt_tokens": sum(grade["prompt_tokens"] for grade in grades),
        "judge_completion_tokens": sum(grade["completion_tokens"] for grade in grades),
    }


def agreement(graded: list[dict[str, Any]], labels: dict[str, dict[str, str]]) -> dict[str, Any]:
    """How often the judge's verdicts match the hand labels, and where they differ.

    Correctness is also counted on the judge's own verdicts only: rule-based grades
    match the labels by construction, so they would flatter the judge.
    """
    result: dict[str, Any] = {"disagreements": []}
    for kind in ("correctness", "faithfulness"):
        pairs = [(g, labels[g["id"]][kind]) for g in graded
                 if g["id"] in labels and g[kind] and labels[g["id"]].get(kind)
                 and g[kind]["verdict"] != ERROR]
        judged = [(g, label) for g, label in pairs if g[kind]["by"] == "judge"]
        result[kind] = {
            "compared": len(pairs), "agree": sum(g[kind]["verdict"] == label for g, label in pairs),
            "compared_judge_only": len(judged),
            "agree_judge_only": sum(g[kind]["verdict"] == label for g, label in judged),
        }
        result["disagreements"] += [
            {"id": g["id"], "kind": kind, "judge": g[kind]["verdict"], "label": label,
             "judge_reason": g[kind]["reason"], "claims": g[kind]["claims"],
             "note": labels[g["id"]].get("note", "")}
            for g, label in pairs if g[kind]["verdict"] != label
        ]
    return result


def print_summary(summary: dict[str, Any], agree: dict[str, Any] | None) -> None:
    """Print the judge's verdicts and, with hand labels, how often it agrees with them."""
    s = summary
    print(f"\nGraded {s['graded']} of {s['answers']} answers "
          f"({s['correctness_by_judge']} correctness verdicts by the judge, the rest by rule)")
    print(f"Correctness:  {s['correctness']}")
    print(f"Faithfulness: {s['faithfulness']}")
    print(f"Judge errors: {s['errors']}; judge tokens: {s['judge_prompt_tokens']:,} read, "
          f"{s['judge_completion_tokens']:,} written")
    if agree:
        for kind in ("correctness", "faithfulness"):
            a = agree[kind]
            print(f"Agreement with hand labels, {kind}: {a['agree']}/{a['compared']}"
                  f" (judge's own verdicts: {a['agree_judge_only']}/{a['compared_judge_only']})")
        for d in agree["disagreements"]:
            print(f"  {d['id']} {d['kind']}: judge {d['judge']}, label {d['label']}"
                  f" | judge: {d['judge_reason'] or '; '.join(d['claims'])}"
                  f"{' | note: ' + d['note'] if d['note'] else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade saved answers with the judge model.")
    parser.add_argument("answers", type=Path, help="JSON written by scripts.check_answers --json")
    parser.add_argument("--labels", type=Path, help="hand labels (JSONL) to compare the judge with")
    parser.add_argument("--json", type=Path, help="also save every grade and the totals here")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set judge.model=openai/gpt-oss-20b (repeatable)",
    )
    args = parser.parse_args()

    use_utf8_output()
    config = load_config(overrides=args.set)
    try:
        judge = Judge.from_config(config["judge"])  # first, so a missing key stops us at once
        run = json.loads(args.answers.read_text(encoding="utf-8"))
        labels = load_labels(args.labels) if args.labels else None
        passages = rebuild_passages(run["answers"], config)
    except (LLMError, OSError, ValueError, KeyError) as err:
        sys.exit(f"Cannot start: {err}")

    print(f"Judge: {judge.client.model} at {judge.client.base_url}")
    print(f"Answers: {run['model']} ({args.answers.name})\n")
    graded = grade_rows(run["answers"], judge, passages)
    summary = summarize(graded)
    agree = agreement(graded, labels) if labels else None
    print_summary(summary, agree)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {"judge": {"model": judge.client.model, "base_url": judge.client.base_url,
                            "extra_body": judge.client.extra_body},
                  "answers_file": args.answers.name, "answer_model": run["model"],
                  "summary": summary, "agreement": agree, "grades": graded}
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved: {args.json}")


if __name__ == "__main__":
    main()
