"""The failure analysis labels exactly the answers system 5 got wrong, each with one known cause."""

import csv
import json

from src.config import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results" / "test"
CAUSES = {"search_missed_page", "grader_dropped_page", "misread_passage",
          "unanswerable_wrong_figure", "unanswerable_own_words"}


def test_every_failed_answer_of_system_5_has_one_cause():
    with (RESULTS / "failure_analysis.csv").open(encoding="utf-8", newline="") as file:
        labels = list(csv.DictReader(file))
    keys = [(label["model"], label["id"]) for label in labels]
    assert len(keys) == len(set(keys))  # one label per answer

    graded = {}
    for model in ("qwen3-4b", "qwen3-8b"):
        report = json.loads((RESULTS / model / "agentic_rag.graded.json").read_text(encoding="utf-8"))
        graded |= {(model, row["id"]): row for row in report["rows"]}
    failed = {key for key, row in graded.items() if row["correctness"] != "correct"}
    assert set(keys) == failed  # no failure left out, no correct answer labelled

    for label in labels:
        row = graded[label["model"], label["id"]]
        assert (label["type"], label["verdict"]) == (row["type"], row["correctness"])
        assert label["cause"] in CAUSES and label["note"]
        # A cause about questions without an answer only fits those questions, and the reverse.
        assert label["cause"].startswith("unanswerable") == (row["type"] == "unanswerable")
