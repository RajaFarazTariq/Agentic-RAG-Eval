"""Tests for the technical report: its tables match the graded runs, and its citations and files exist."""

import re

from scripts.report_tables import TABLES, complete, main_table, mcnemar_p, paired_counts, tables, tex_percent
from scripts.results_table import load_reports
from src.config import PROJECT_ROOT

REPORT = PROJECT_ROOT / "report"
SOURCE = (REPORT / "report.tex").read_text(encoding="utf-8")


def test_the_report_tables_match_the_graded_runs():
    wanted = tables(PROJECT_ROOT / "results" / "test")
    for name, text in wanted.items():
        assert (TABLES / name).read_text(encoding="utf-8") == text, f"{name} is out of date: python -m scripts.report_tables"


def test_the_main_table_says_what_the_readme_says():
    reports = complete(load_reports(PROJECT_ROOT / "results" / "test"))
    rows = main_table(reports).splitlines()
    assert len(rows) == 10
    assert rows[4].startswith("3 + Reranker & Qwen3-4B & \\textbf{86\\%} & 78--91")
    assert rows[9].startswith("5 + Route, check & Qwen3-8B & \\textbf{85\\%} & 77--91")
    runs = {(r["run"]["system"], r["run"]["llm"]["model"].split("/")[-1]): r for r in reports}
    gained, lost = paired_counts(runs["vanilla_rag", "Qwen3-4B"], runs["rerank_rag", "Qwen3-4B"])
    assert (gained, lost) == (13, 2) and round(mcnemar_p(gained, lost), 3) == 0.007


def test_shares_are_escaped_for_latex():
    assert tex_percent(0.86) == "86\\%" and tex_percent(None) == "--"


def test_every_generated_table_and_figure_is_used_and_exists():
    used_tables = set(re.findall(r"\\tablerows\{tables/([a-z_]+\.tex)\}", SOURCE))
    assert used_tables == set(tables(PROJECT_ROOT / "results" / "test"))
    figures = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", SOURCE)
    assert figures and all((REPORT / figure).is_file() for figure in figures)
    assert (REPORT / "report.pdf").is_file()


def test_every_citation_is_in_the_bibliography_and_every_entry_is_cited():
    cited = {key.strip() for group in re.findall(r"\\citep?\{([^}]+)\}", SOURCE) for key in group.split(",")}
    entries = set(re.findall(r"^@\w+\{([^,]+),", (REPORT / "references.bib").read_text(encoding="utf-8"), re.M))
    assert cited == entries
