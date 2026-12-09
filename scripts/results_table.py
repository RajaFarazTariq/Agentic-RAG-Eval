"""Print the results of every graded run as Markdown tables, ready for the README.

Run from the repo root, after grading each run with scripts/grade_run.py:
    python -m scripts.results_table               # the test set, results/test/
    python -m scripts.results_table results/dev   # another folder of runs

Reads every <model>/<system>.graded.json in the folder: one row per system and model,
simplest system first. A run whose grading stopped early or hit errors is marked, so an
incomplete number never looks final.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from scripts.common import use_utf8_output
from scripts.grade_run import percent
from scripts.run_system import SYSTEMS
from src.config import PROJECT_ROOT
from src.judge import ERROR

LABELS = {"llm_only": "LLM only", "vanilla_rag": "Vanilla RAG", "rerank_rag": "RAG + reranker",
          "graded_rag": "+ grading and rewriting", "agentic_rag": "+ routing and answer checking"}
TYPES = ("factual", "paraphrase", "table", "multi_hop", "unanswerable")
TYPE_LABELS = {"factual": "Factual", "paraphrase": "Paraphrase", "table": "Table",
               "multi_hop": "Multi-hop", "unanswerable": "Unanswerable"}


def load_reports(folder: Path) -> list[dict[str, Any]]:
    """Every graded run in the folder, in table order: by system, then by model size."""
    reports = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(folder.glob("*/*.graded.json"))]

    def order(report: dict[str, Any]) -> tuple:
        system = report["run"]["system"]
        rank = SYSTEMS.index(system) if system in SYSTEMS else len(SYSTEMS)
        # Natural order of the model name, so 4B comes before 8B and 14B.
        model = [int(part) if part.isdigit() else part
                 for part in re.split(r"(\d+)", report["run"]["llm"]["model"].lower())]
        return rank, system, model

    return sorted(reports, key=order)


def judge_errors(report: dict[str, Any]) -> int:
    """Answers the judge could not grade (grade_run.py --resume grades them again)."""
    return sum(ERROR in (row["correctness"], row["faithfulness"]) for row in report["rows"])


def problems(report: dict[str, Any]) -> tuple[int, int, int]:
    """Judge errors, run errors, and answers a stopped grading has not reached: all 0 when done."""
    missing = max(0, report["run"].get("questions", 0) - len(report["rows"]))
    return judge_errors(report), report["summary"]["errors"], missing


def names(report: dict[str, Any]) -> tuple[str, str]:
    """The system's and the model's display names, the system marked if grading is incomplete."""
    system = report["run"]["system"]
    label = LABELS.get(system, system)
    return label + (" *" if any(problems(report)) else ""), report["run"]["llm"]["model"].split("/")[-1]


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f} s"


def main_table(reports: list[dict[str, Any]]) -> list[str]:
    lines = ["| System | Model | Accuracy | Answerable: correct | Unanswerable: refused "
             "| Answerable: wrongly refused | Faithfulness | Context recall | Cites a source page "
             "| Time per answer |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for report in reports:
        s = report["summary"]
        cells = [*names(report), f"**{percent(s['accuracy'])}**", percent(s["answerable_accuracy"]),
                 percent(s["refusal_accuracy"]), percent(s["false_refusal_rate"]),
                 percent(s["faithfulness"]), percent(s["context_recall"]),
                 percent(s["citation_accuracy"]), seconds(s["mean_seconds"])]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def type_table(reports: list[dict[str, Any]]) -> list[str]:
    """Correct answers per question type, as counts (the types have 10 to 40 questions)."""
    first = reports[0]["summary"]["by_type"]
    kinds = [k for k in TYPES if k in first] + sorted(set(first) - set(TYPES))
    header = " | ".join(f"{TYPE_LABELS.get(k, k)} ({first[k]['questions']})" for k in kinds)
    lines = [f"| System | Model | {header} |", "|---|---|" + "---|" * len(kinds)]
    for report in reports:
        by_type = report["summary"]["by_type"]
        cells = [*names(report)] + [
            f"{by_type[k]['correct']}" + (f" (+{by_type[k]['partial']} partial)" if by_type[k]["partial"] else "")
            if k in by_type else "-" for k in kinds]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def markdown(reports: list[dict[str, Any]]) -> str:
    """Both tables and their notes."""
    lines = main_table(reports) + ["", "Correct answers by question type:", ""] + type_table(reports)
    judges = sorted({report["judge"]["model"] for report in reports})
    lines += ["", f"Graded by {', '.join(judges)}."]
    for report in reports:
        judge_failed, run_errors, missing = problems(report)
        if judge_failed or run_errors or missing:
            system, model = names(report)
            lines.append(f"\\* {system.rstrip(' *')} with {model} is incomplete: {judge_failed} judge "
                         f"error(s), {run_errors} run error(s), {missing} answer(s) not graded yet.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the results of every graded run.")
    parser.add_argument("folder", type=Path, nargs="?", default=PROJECT_ROOT / "results" / "test",
                        help="folder holding <model>/<system>.graded.json (default: results/test)")
    args = parser.parse_args()

    use_utf8_output()
    reports = load_reports(args.folder)
    if not reports:
        sys.exit(f"No graded runs in {args.folder}: grade them first with scripts.grade_run")
    print(markdown(reports))


if __name__ == "__main__":
    main()
