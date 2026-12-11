"""Tests for scripts/results_charts.py, on small hand-made graded runs."""

import sys
import xml.etree.ElementTree as ET

import pytest

import scripts.results_charts as results_charts
from scripts.results_charts import accuracy_time_chart, by_type_chart, model_names
from scripts.results_table import load_reports
from tests.test_results_table import row, save

SVG = "{http://www.w3.org/2000/svg}"


def two_systems_two_models(folder):
    for model in ("Qwen/Qwen3-8B", "Qwen/Qwen3-4B"):
        save(folder, "llm_only", model, [row("factual", "incorrect"), row("unanswerable", "incorrect")])
        save(folder, "vanilla_rag", model, [row("factual", "correct", "supported", recall=1.0),
                                            row("unanswerable", "correct", refused=True)])
    return load_reports(folder)


def test_the_accuracy_chart_shows_every_run_with_its_interval_and_time(tmp_path):
    root = ET.fromstring(accuracy_time_chart(two_systems_two_models(tmp_path)))
    assert root.find(f"{SVG}title").text == "Accuracy and time per answer, by system"
    dots = root.findall(f"{SVG}circle")
    assert len(dots) == 2 + 4 * 2  # the legend, then an accuracy and a time dot per run
    # 100% sits at the right end of the accuracy axis and 0% at its left end; every answer took
    # 3.0 s, the longest time, which sits at the right end of the time axis.
    places = [d.get("cx") for d in dots[2:]]
    assert (places.count("660.0"), places.count("260.0"), places.count("936.0")) == (2, 2, 4)
    description = root.find(f"{SVG}desc").text
    assert "Vanilla RAG with Qwen3-4B: accuracy 100% (95% interval 34% to 100%), 3.0 s per answer." in description
    assert "LLM only with Qwen3-8B: accuracy 0% (95% interval 0% to 66%)" in description
    assert len(root.findall(f"{SVG}line[@class='line interval l1']")) == 2  # Qwen3-8B's intervals


def test_the_type_chart_has_one_panel_per_question_type(tmp_path):
    svg = by_type_chart(two_systems_two_models(tmp_path))
    root = ET.fromstring(svg)
    labels = [t.text for t in root.iter(f"{SVG}text")]
    assert "Factual (1)" in labels and "Unanswerable (1)" in labels
    assert len(root.findall(f"{SVG}polyline")) == 2 * 2  # a line per model in each of 2 panels
    assert "Systems: 1 LLM only · 2 Vanilla RAG" in labels
    description = root.find(f"{SVG}desc").text
    assert "Factual (1), Qwen3-4B: 0 correct with system 1, 1 correct with system 2." in description
    assert "prefers-color-scheme: dark" in svg  # follows the reader's dark mode


def test_more_models_than_colours_are_refused(tmp_path):
    for model in ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"):
        save(tmp_path, "vanilla_rag", model, [row("factual", "correct")])
    with pytest.raises(ValueError, match="at most 3 models"):
        model_names(load_reports(tmp_path))


def test_charts_are_only_drawn_when_every_run_is_fully_graded(tmp_path, monkeypatch):
    runs, out = tmp_path / "runs", tmp_path / "out"
    save(runs, "vanilla_rag", "Qwen/Qwen3-4B", [row("factual", "correct"), row("factual", "error", "error")])
    monkeypatch.setattr(sys, "argv", ["results_charts", str(runs), "--out", str(out)])
    with pytest.raises(SystemExit, match="incomplete for: Vanilla RAG with Qwen3-4B"):
        results_charts.main()
    assert not out.exists()

    save(runs, "vanilla_rag", "Qwen/Qwen3-4B", [row("factual", "correct"), row("factual", "incorrect")])
    results_charts.main()
    assert sorted(p.name for p in out.iterdir()) == ["results_accuracy_time.svg", "results_by_type.svg"]
