"""Tests for scripts/results_table.py, on small hand-made graded runs."""

import json

from scripts.results_table import load_reports, markdown
from src.evaluate import summarize_run


def row(kind, correctness, faithfulness=None, refused=False, recall=None):
    return {"type": kind, "error": "", "correctness": correctness, "faithfulness": faithfulness,
            "scores": {"refused": refused, "context_recall": recall, "cited_source": None,
                       "invented_citations": []},
            "seconds": 3.0, "llm_calls": 1, "completion_tokens": 40}


def save(folder, system, model, rows, questions=None):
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

    assert "| LLM only | Qwen3-4B | **33%** | 50% | 0% | 0% | - | - | - | 3.0 s |" in text
    assert "| Vanilla RAG | Qwen3-4B | **100%** | 100% | 100% | 0% | 50% | 33% | - | 3.0 s |" in text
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
