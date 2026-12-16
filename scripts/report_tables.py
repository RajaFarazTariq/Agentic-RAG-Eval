"""Write the technical report's tables (LaTeX) from the graded test-set runs.

Run from the repo root:
    python -m scripts.report_tables            # writes report/tables/*.tex
    python -m scripts.report_tables --check    # exits with an error if a written table is out of date

The numbers come from results/test/ through the same functions as the README tables
(scripts/results_table.py), so the report and the README cannot disagree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from scripts.grade_run import percent
from scripts.results_table import (PAIRS, TYPES, correct_count, load_reports, mcnemar_p, paired_counts, problems,
                                   wilson_interval)
from src.config import PROJECT_ROOT

TABLES = PROJECT_ROOT / "report" / "tables"
SHORT = {"llm_only": "1 LLM only", "vanilla_rag": "2 Vanilla RAG", "rerank_rag": "3 + Reranker",
         "graded_rag": "4 + Grade, rewrite", "agentic_rag": "5 + Route, check"}
TYPE_HEADS = {"factual": "Fact.", "paraphrase": "Para.", "table": "Table", "multi_hop": "Multi-hop",
              "unanswerable": "Unans."}


def tex_percent(value: float | None) -> str:
    """A share for LaTeX, e.g. "86\\%"; "--" when there is none."""
    text = percent(value)
    return "--" if text == "-" else text.replace("%", "\\%")


def model_name(report: dict[str, Any]) -> str:
    """The model's short name, e.g. "Qwen3-8B"."""
    return report["run"]["llm"]["model"].split("/")[-1]


def complete(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs whose grading is finished; the report never shows an unfinished number."""
    done = [report for report in reports if not any(problems(report))]
    if len(done) != len(reports):
        raise ValueError("some runs are not fully graded: finish them with scripts.grade_run --resume")
    return done


def main_table(reports: list[dict[str, Any]]) -> str:
    """Accuracy with its 95% interval, the refusal and support measures, and the cost of each run."""
    lines = []
    for report in reports:
        s = report["summary"]
        low, high = wilson_interval(correct_count(report), len(report["rows"]))
        calls = s.get("mean_llm_calls")
        lines.append(" & ".join([
            SHORT[report["run"]["system"]], model_name(report), f"\\textbf{{{tex_percent(s['accuracy'])}}}",
            f"{low * 100:.0f}--{high * 100:.0f}", tex_percent(s["answerable_accuracy"]),
            tex_percent(s["refusal_accuracy"]), tex_percent(s["faithfulness"]), tex_percent(s["context_recall"]),
            "--" if calls is None else f"{calls:.1f}", f"{s['mean_seconds']:.1f}"]) + " \\\\")
    return "\n".join(lines) + "\n"


def type_table(reports: list[dict[str, Any]]) -> str:
    """Correct answers per question type (partly correct ones in brackets)."""
    lines = []
    for report in reports:
        by_type = report["summary"]["by_type"]
        cells = [SHORT[report["run"]["system"]], model_name(report)]
        for kind in TYPES:
            counts = by_type[kind]
            cells.append(f"{counts['correct']}" + (f" (+{counts['partial']})" if counts["partial"] else ""))
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


def type_header(reports: list[dict[str, Any]]) -> str:
    """The question types with their sizes, e.g. "Fact. (40)"."""
    by_type = reports[0]["summary"]["by_type"]
    return " & ".join(f"{TYPE_HEADS[kind]} ({by_type[kind]['questions']})" for kind in TYPES)


def paired_table(reports: list[dict[str, Any]]) -> str:
    """Questions gained and lost between pairs of systems with the same model, and the exact McNemar p."""
    runs = {(report["run"]["system"], model_name(report)): report for report in reports}
    models = list(dict.fromkeys(model_name(report) for report in reports))
    lines = []
    for first, second in PAIRS:
        for model in models:
            gained, lost = paired_counts(runs[first, model], runs[second, model])
            p = mcnemar_p(gained, lost)
            p_text = "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")
            lines.append(f"{SHORT[first]} $\\rightarrow$ {SHORT[second].split(' ', 1)[0]} & {model} & {gained} & "
                         f"{lost} & {p_text} \\\\")
    return "\n".join(lines) + "\n"


def tables(folder: Path) -> dict[str, str]:
    """Every table file of the report, by name."""
    reports = complete(load_reports(folder))
    return {"main.tex": main_table(reports), "types.tex": type_table(reports),
            "types_header.tex": type_header(reports) + "\n", "pairs.tex": paired_table(reports)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the technical report's tables from the graded runs.")
    parser.add_argument("--check", action="store_true", help="only check that the written tables are up to date")
    args = parser.parse_args()
    wanted = tables(PROJECT_ROOT / "results" / "test")
    if args.check:
        stale = [name for name, text in wanted.items()
                 if not (TABLES / name).exists() or (TABLES / name).read_text(encoding="utf-8") != text]
        if stale:
            sys.exit(f"Out of date: {', '.join(stale)}. Run: python -m scripts.report_tables")
        print("The report's tables are up to date.")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, text in wanted.items():
        (TABLES / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {len(wanted)} tables to {TABLES}")


if __name__ == "__main__":
    main()
