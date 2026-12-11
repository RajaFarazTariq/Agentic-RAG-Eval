"""Tests for scripts/results_table.py, on small hand-made graded runs."""

import json

import pytest

from scripts.results_table import load_reports, markdown, mcnemar_p, paired_counts, wilson_interval
from src.evaluate import summarize_run


def row(kind, correctness, faithfulness=None, refused=False, recall=None):
    return {"type": kind, "error": "", "correctness": correctness, "faithfulness": faithfulness,
            "scores": {"refused": refused, "context_recall": recall, "cited_source": None,
                       "invented_citations": []},
            "seconds": 3.0, "llm_calls": 1, "completion_tokens": 40}


def save(folder, system, model, rows, questions=None):
    rows = [{"id": f"q{n}", **r} for n, r in enumerate(rows, start=1)]
    report = {"run": {"system": system, "llm": {"model": model}, "questions": questions or len(rows)},
              "judge": {"model": "openai/gpt-oss-120b"},
              "summary": summarize_run(rows), "rows": rows}
    path = folder / model.split("/")[-1].lower() / f"{system}.graded.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")


def test_rows_are_ordered_by_system_then_model_size(tmp_path):
    for system in ("vanilla_rag", "llm_only"):
        for model in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "Qwen/Qwen3-4B"):
            save(tmp_path, system, model, [row("factual", "correct")])
    order = [(r["run"]["system"], r["run"]["llm"]["model"]) for r in load_reports(tmp_path)]
    assert order == [("llm_only", "Qwen/Qwen3-4B"), ("llm_only", "Qwen/Qwen3-8B"),
                     ("llm_only", "Qwen/Qwen3-14B"), ("vanilla_rag", "Qwen/Qwen3-4B"),
                     ("vanilla_rag", "Qwen/Qwen3-8B"), ("vanilla_rag", "Qwen/Qwen3-14B")]


def test_the_tables_show_rates_and_counts_per_type(tmp_path):
    save(tmp_path, "llm_only", "Qwen/Qwen3-4B",
         [row("factual", "correct"), row("factual", "partial"), row("unanswerable", "incorrect")])
    save(tmp_path, "vanilla_rag", "Qwen/Qwen3-4B",
         [row("factual", "correct", "supported", recall=1.0),
          row("factual", "correct", "unsupported", recall=0.0),
          row("unanswerable", "correct", refused=True, recall=0.0)])
    text = markdown(load_reports(tmp_path))

    assert "| LLM only | Qwen3-4B | **33%** | 6–79% | 50% | 0% | 0% | - | - | - | 3.0 s |" in text
    assert "| Vanilla RAG | Qwen3-4B | **100%** | 44–100% | 100% | 100% | 0% | 50% | 33% | - | 3.0 s |" in text
    assert "| System | Model | Factual (2) | Unanswerable (1) |" in text
    assert "| LLM only | Qwen3-4B | 1 (+1 partial) | 0 |" in text
    assert "Graded by openai/gpt-oss-120b." in text
    assert "*" not in text.replace("**", "")  # nothing incomplete


def test_a_run_the_judge_did_not_finish_is_marked(tmp_path):
    save(tmp_path, "vanilla_rag", "Qwen/Qwen3-8B",
         [row("factual", "correct", "supported"), row("factual", "error", "error")])
    text = markdown(load_reports(tmp_path))
    assert "| Vanilla RAG * | Qwen3-8B |" in text
    assert "Vanilla RAG with Qwen3-8B is incomplete: 1 judge error(s), 0 run error(s)" in text


def test_a_grading_that_stopped_partway_is_marked(tmp_path):
    save(tmp_path, "vanilla_rag", "Qwen/Qwen3-4B", [row("factual", "correct", "supported")], questions=3)
    text = markdown(load_reports(tmp_path))
    assert "| Vanilla RAG * | Qwen3-4B |" in text
    assert "0 run error(s), 2 answer(s) not graded yet." in text


def test_the_wilson_interval_matches_known_values():
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)  # still works at 0%
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_the_exact_mcnemar_test_counts_only_disagreements():
    assert mcnemar_p(2, 6) == pytest.approx(74 / 256)  # 2 x P(at most 2 heads in 8 flips)
    assert mcnemar_p(0, 3) == 0.25
    assert mcnemar_p(13, 2) == pytest.approx(0.0073853, abs=1e-7)
    assert mcnemar_p(5, 5) == 1.0 and mcnemar_p(0, 0) == 1.0


def test_pairs_of_systems_are_compared_on_the_same_questions(tmp_path):
    save(tmp_path, "vanilla_rag", "Qwen/Qwen3-4B",
         [row("factual", "correct"), row("factual", "incorrect"), row("table", "partial")])
    save(tmp_path, "rerank_rag", "Qwen/Qwen3-4B",
         [row("factual", "incorrect"), row("factual", "correct"), row("table", "correct")])
    reports = load_reports(tmp_path)
    assert paired_counts(reports[0], reports[1]) == (2, 1)  # q2 and q3 gained, q1 lost
    assert "| Vanilla RAG → RAG + reranker | Qwen3-4B | 2 | 1 | 1.00 |" in markdown(reports)

    other = {**reports[1], "rows": reports[1]["rows"][:2]}
    with pytest.raises(ValueError, match="same questions"):
        paired_counts(reports[0], other)


def test_an_incomplete_run_is_left_out_of_the_comparisons(tmp_path):
    save(tmp_path, "vanilla_rag", "Qwen/Qwen3-4B", [row("factual", "correct", "supported")])
    save(tmp_path, "rerank_rag", "Qwen/Qwen3-4B", [row("factual", "error", "error")])
    assert "From → to" not in markdown(load_reports(tmp_path))


def test_the_readmes_results_at_a_glance_are_the_graded_runs():
    import re

    from scripts.grade_run import percent
    from scripts.run_system import SYSTEMS
    from src.config import PROJECT_ROOT

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    glance = readme.split("## Results at a glance", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| (\d)\. [^|]+\|[^|]+\| \**(\d+%)\** \| \**(\d+%)\** \|", glance, re.M)
    shown = {(SYSTEMS[int(number) - 1], model): value for number, four, eight in rows
             for model, value in (("Qwen3-4B", four), ("Qwen3-8B", eight))}
    graded = {(report["run"]["system"], report["run"]["llm"]["model"].split("/")[-1]):
              percent(report["summary"]["accuracy"]) for report in load_reports(PROJECT_ROOT / "results" / "test")}
    assert len(shown) == 10 and shown == graded
