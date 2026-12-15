"""Print the results of every graded run as Markdown tables, ready for the README.

Run from the repo root, after grading each run with scripts/grade_run.py:
    python -m scripts.results_table               # the test set, results/test/
    python -m scripts.results_table results/dev   # another folder of runs

Reads every <model>/<system>.graded.json in the folder: one row per system and model,
simplest system first. A run whose grading stopped early or hit errors is marked, so an
incomplete number never looks final. Each accuracy comes with its 95% interval, and each
system is compared with the one before it on the same questions (exact McNemar test).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from math import comb, sqrt
from pathlib import Path
from statistics import NormalDist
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
# Each system against the one it builds on, and the full agentic system against the reranker.
PAIRS = (("llm_only", "vanilla_rag"), ("vanilla_rag", "rerank_rag"), ("rerank_rag", "graded_rag"),
         ("graded_rag", "agentic_rag"), ("rerank_rag", "agentic_rag"))
Z95 = NormalDist().inv_cdf(0.975)  # about 1.96: the z-value of a 95% interval


def correct_count(report: dict[str, Any]) -> int:
    """Answers graded correct (partial ones count as not correct, as in the accuracy)."""
    return sum(row["correctness"] == "correct" for row in report["rows"])


def wilson_interval(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval of a share: how far chance alone could move it.

    With 100 questions, 86 correct could come from a system whose true accuracy is anywhere
    from about 78% to 91%. Unlike plus-or-minus around the share, the interval stays between
    0 and 1 and still works at 0% and 100%.
    """
    if total <= 0:
        raise ValueError("an interval needs at least one question")
    share = successes / total
    spread = z * z / total
    centre = (share + spread / 2) / (1 + spread)
    half = z * sqrt(share * (1 - share) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_p(gained: int, lost: int) -> float:
    """Exact two-sided McNemar test: could chance alone split the disagreements this unevenly?

    Only questions where two systems disagree count: `gained` are right only with the second,
    `lost` right only with the first. If the systems were equally good, each disagreement
    would be a coin flip, so the p-value is a binomial tail, doubled for the two sides.
    """
    disagreements = gained + lost
    if disagreements == 0:
        return 1.0
    tail = sum(comb(disagreements, k) for k in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2 ** disagreements)


def paired_counts(first: dict[str, Any], second: dict[str, Any]) -> tuple[int, int]:
    """Questions right only with the second run (gained) and only with the first (lost)."""
    before = {row["id"]: row["correctness"] == "correct" for row in first["rows"]}
    after = {row["id"]: row["correctness"] == "correct" for row in second["rows"]}
    if before.keys() != after.keys():
        raise ValueError("the two runs did not grade the same questions")
    return (sum(after[i] and not before[i] for i in before),
            sum(before[i] and not after[i] for i in before))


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
    """A time for the tables, e.g. "3.5 s"; "-" when there is none."""
    return "-" if value is None else f"{value:.1f} s"


def interval(report: dict[str, Any]) -> str:
    """The accuracy's 95% interval, e.g. "78–91%"."""
    if not report["rows"]:
        return "-"
    low, high = wilson_interval(correct_count(report), len(report["rows"]))
    return f"{low * 100:.0f}–{high * 100:.0f}%"


def p_value(p: float) -> str:
    """A p-value for the tables: "< 0.001", three decimals below 0.01, otherwise two."""
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def main_table(reports: list[dict[str, Any]]) -> list[str]:
    """The main results table: one Markdown row per graded run."""
    lines = ["| System | Model | Accuracy | 95% interval | Answerable: correct | Unanswerable: refused "
             "| Answerable: wrongly refused | Faithfulness | Context recall | Cites a source page "
             "| Time per answer |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for report in reports:
        s = report["summary"]
        cells = [*names(report), f"**{percent(s['accuracy'])}**", interval(report),
                 percent(s["answerable_accuracy"]),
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


def paired_table(reports: list[dict[str, Any]]) -> list[str]:
    """Each pair of systems in PAIRS with the same model, on the same questions.

    Runs with judge errors, run errors or ungraded answers are left out (markdown() lists them).
    """
    runs = {(report["run"]["system"], report["run"]["llm"]["model"]): report
            for report in reports if not any(problems(report))}
    models = list(dict.fromkeys(report["run"]["llm"]["model"] for report in reports))
    lines = []
    for first, second in PAIRS:
        for model in models:
            if (first, model) in runs and (second, model) in runs:
                gained, lost = paired_counts(runs[first, model], runs[second, model])
                lines.append(f"| {LABELS[first]} → {LABELS[second]} | {model.split('/')[-1]} | "
                             f"{gained} | {lost} | {p_value(mcnemar_p(gained, lost))} |")
    if not lines:
        return []
    return ["| From → to | Model | Questions gained | Questions lost | p (exact McNemar) |",
            "|---|---|---|---|---|", *lines]


def markdown(reports: list[dict[str, Any]]) -> str:
    """The tables and their notes."""
    lines = main_table(reports) + ["", "Correct answers by question type:", ""] + type_table(reports)
    paired = paired_table(reports)
    if paired:
        lines += ["", "Pairs of systems with the same model, on the same questions (gained: right only "
                      "with the second system; lost: right only with the first):",
                  "", *paired]
    judges = sorted({report["judge"]["model"] for report in reports})
    lines += ["", f"Graded by {', '.join(judges)}. The 95% interval is the Wilson score interval "
                  "of the accuracy."]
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
