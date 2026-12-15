"""A blind hand check of the judge's correctness verdicts on the test set.

Run from the repo root:
    python -m scripts.hand_check sheet
    python -m scripts.hand_check report results/test/hand_check/labels.jsonl

`sheet` draws a fixed random sample of the correctness verdicts the judge gave itself (not
the clear-cut ones the rules give) in the graded test runs of the four RAG systems: for each
verdict, a few questions with one answer each. The rarer verdicts get more than their share,
so partial and incorrect verdicts are checked too. It writes sample.jsonl and sheet.html into
results/test/hand_check/. The sheet shows each question, its reference answer and the
system's answer, in shuffled order and without the judge's verdict, so every label is given
blind. Choices are kept in the browser as you go, and "Download labels" saves labels.jsonl.

`report` compares the labels with the judge: agreement for each of the judge's verdicts, the
overall agreement weighted by how often the judge gives each verdict, and every disagreement.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.common import use_utf8_output
from src.config import PROJECT_ROOT, load_config
from src.judge import CORRECTNESS
from src.questions import load_questions

FOLDER = PROJECT_ROOT / "results" / "test"
OUT = FOLDER / "hand_check"
# LLM only is left out: without documents its answers are plainly wrong, so checking them
# would say little about the judge.
SYSTEMS = ("vanilla_rag", "rerank_rag", "graded_rag", "agentic_rag")
PER_VERDICT = {"correct": 16, "partial": 9, "incorrect": 15}
SEED = 20261211
# The judge's own definitions (src/prompts.py), shown on the sheet so both grade by one rule.
RUBRIC = {
    "correct": "the answer gives every fact that the question asks for, matching the reference. "
               "Different wording, extra correct detail and citations in square brackets are fine.",
    "partial": "nothing in the answer contradicts the reference, but part of what the question asks "
               "for is missing.",
    "incorrect": "the answer contradicts the reference (for example a different number, limit or rule), "
                 "answers a different question, or gives no answer.",
}


def judge_verdicts(folder: Path = FOLDER) -> list[dict[str, Any]]:
    """Every correctness verdict the judge gave itself in the RAG systems' graded runs."""
    verdicts = []
    for path in sorted(folder.glob("*/*.graded.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        system = report["run"]["system"]
        if system not in SYSTEMS:
            continue
        for row in report["rows"]:
            if row.get("correctness_by") == "judge" and row["correctness"] in CORRECTNESS:
                verdicts.append({"run": f"{path.parent.name}/{system}", "id": row["id"],
                                 "answer": row["answer"], "verdict": row["correctness"]})
    return verdicts


def draw_sample(verdicts: list[dict[str, Any]], per_verdict: dict[str, int] = PER_VERDICT,
                seed: int = SEED) -> list[dict[str, Any]]:
    """A fixed random sample: for each verdict, up to n questions with one answer each, shuffled.

    The same answer to the same question is never drawn twice (systems often give word for word
    the same one). The judge's verdict is not kept, so nothing downstream can show it.
    """
    rng = random.Random(seed)
    chosen, seen = [], set()
    ordered = sorted(verdicts, key=lambda v: (v["id"], v["run"]))
    for verdict, wanted in per_verdict.items():
        by_question = defaultdict(list)
        for v in ordered:
            if v["verdict"] == verdict:
                by_question[v["id"]].append(v)
        questions = sorted(by_question)
        rng.shuffle(questions)
        taken = 0
        for question in questions:
            options = [v for v in by_question[question] if (question, v["answer"]) not in seen]
            if taken == wanted or not options:
                continue
            pick = rng.choice(options)
            seen.add((question, pick["answer"]))
            chosen.append(pick)
            taken += 1
    rng.shuffle(chosen)
    return [{"item": n, "run": v["run"], "id": v["id"], "answer": v["answer"]}
            for n, v in enumerate(chosen, start=1)]


def sheet_html(sample: list[dict[str, Any]], questions: dict[str, Any]) -> str:
    """The tick sheet: one card per answer, choices saved in the browser, labels downloadable."""
    items = [{"item": s["item"], "run": s["run"], "id": s["id"], "question": questions[s["id"]].question,
              "reference": questions[s["id"]].reference_answer, "answer": s["answer"]} for s in sample]
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    rubric = "".join(f"<li><b>{verdict.capitalize()}</b>: {text}</li>" for verdict, text in RUBRIC.items())
    key = f"hand-check-{SEED}-{len(items)}"
    return SHEET.replace("%RUBRIC%", rubric).replace("%ITEMS%", data).replace("%KEY%", key)


SHEET = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Judge hand check</title>
<style>
  :root { --surface: #fcfcfb; --card: #ffffff; --ink: #0b0b0b; --ink-2: #52514e; --line: #e1e0d9;
          --accent: #2a78d6; --done: #e8f1fb; color-scheme: light; }
  @media (prefers-color-scheme: dark) {
    :root { --surface: #1a1a19; --card: #232321; --ink: #f0efec; --ink-2: #c3c2b7; --line: #383835;
            --accent: #3987e5; --done: #1f2a38; color-scheme: dark; }
  }
  body { margin: 0; background: var(--surface); color: var(--ink);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 860px; margin: 0 auto; padding: 24px 16px 96px; }
  h1 { font-size: 24px; margin: 0 0 8px; }
  .intro, .card { background: var(--card); border: 1px solid var(--line); border-radius: 8px;
                  padding: 16px 20px; margin-bottom: 16px; }
  .intro li { margin: 4px 0; }
  .card.done { background: var(--done); }
  .label { font-size: 13px; font-weight: 600; color: var(--ink-2); text-transform: uppercase;
           letter-spacing: .04em; margin-top: 12px; }
  .label:first-of-type { margin-top: 0; }
  .text { white-space: pre-wrap; }
  .number { color: var(--ink-2); font-size: 14px; }
  .choices { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .choices label { border: 1px solid var(--line); border-radius: 6px; padding: 6px 14px; cursor: pointer; }
  .choices input { margin-right: 6px; }
  .choices label:has(input:checked) { border-color: var(--accent); outline: 2px solid var(--accent); }
  textarea { width: 100%; box-sizing: border-box; margin-top: 10px; min-height: 44px; font: inherit;
             color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 6px;
             padding: 6px 8px; }
  .bar { position: fixed; left: 0; right: 0; bottom: 0; background: var(--card); border-top: 1px solid var(--line);
         padding: 12px 16px; display: flex; justify-content: center; gap: 16px; align-items: center; }
  button { font: inherit; padding: 8px 18px; border-radius: 6px; border: 0; background: var(--accent);
           color: #fff; cursor: pointer; }
</style>
</head>
<body>
<main>
  <h1>Judge hand check</h1>
  <div class="intro">
    <p>For each answer, compare the <b>system's answer</b> with the <b>reference answer</b> and pick the
    verdict you think is right. The judge's verdict is hidden, so your choice is your own. These are the
    judge's own definitions:</p>
    <ul>%RUBRIC%</ul>
    <p>Grade only the facts the question asks for, not the style. Do not use outside knowledge: if the
    answer disagrees with the reference, the reference is right. A note is optional: use it when a case
    is borderline.</p>
    <p>Your choices are saved in this browser as you go, so you can stop and come back. When you are done,
    click <b>Download labels</b> and keep the file <b>labels.jsonl</b>.</p>
  </div>
  <div id="cards"></div>
</main>
<div class="bar"><span id="progress"></span><button id="download" type="button">Download labels</button></div>
<script type="application/json" id="items">%ITEMS%</script>
<script>
  const items = JSON.parse(document.getElementById("items").textContent);
  const KEY = "%KEY%";
  const VERDICTS = ["correct", "partial", "incorrect"];
  let state = {};
  try { state = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { state = {}; }

  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* the page still works */ }
    update();
  }

  function block(label, text) {
    const head = document.createElement("div");
    head.className = "label";
    head.textContent = label;
    const body = document.createElement("div");
    body.className = "text";
    body.textContent = text;
    return [head, body];
  }

  const cards = document.getElementById("cards");
  for (const item of items) {
    const card = document.createElement("section");
    card.className = "card";
    card.id = "item-" + item.item;
    const number = document.createElement("div");
    number.className = "number";
    number.textContent = "Answer " + item.item + " of " + items.length;
    card.append(number, ...block("Question", item.question), ...block("Reference answer", item.reference),
                ...block("System's answer", item.answer));
    const choices = document.createElement("div");
    choices.className = "choices";
    for (const verdict of VERDICTS) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "v" + item.item;
      input.value = verdict;
      input.checked = state[item.item] && state[item.item].correctness === verdict;
      input.addEventListener("change", () => {
        state[item.item] = Object.assign(state[item.item] || {}, { correctness: verdict });
        save();
      });
      label.append(input, verdict.charAt(0).toUpperCase() + verdict.slice(1));
      choices.append(label);
    }
    const note = document.createElement("textarea");
    note.placeholder = "Note (optional)";
    note.value = (state[item.item] && state[item.item].note) || "";
    note.addEventListener("input", () => {
      state[item.item] = Object.assign(state[item.item] || {}, { note: note.value });
      save();
    });
    card.append(choices, note);
    cards.append(card);
  }

  function update() {
    let done = 0;
    for (const item of items) {
      const chosen = Boolean(state[item.item] && state[item.item].correctness);
      document.getElementById("item-" + item.item).classList.toggle("done", chosen);
      done += chosen;
    }
    document.getElementById("progress").textContent = "Done: " + done + " of " + items.length;
  }

  document.getElementById("download").addEventListener("click", () => {
    const lines = items.filter(item => state[item.item] && state[item.item].correctness).map(item =>
      JSON.stringify({ item: item.item, run: item.run, id: item.id,
                       correctness: state[item.item].correctness, note: (state[item.item].note || "").trim() }));
    if (lines.length < items.length &&
        !confirm(lines.length + " of " + items.length + " answers have a verdict. Download them anyway?")) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], { type: "application/json" }));
    link.download = "labels.jsonl";
    link.click();
    URL.revokeObjectURL(link.href);
  });
  update();
</script>
</body>
</html>
"""


def load_hand_labels(path: Path) -> dict[int, dict[str, Any]]:
    """Hand labels by item number, checked for known verdicts."""
    labels = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        label = json.loads(line)
        if label.get("correctness") not in CORRECTNESS:
            raise ValueError(f"{path.name} line {number}: correctness must be one of {CORRECTNESS}")
        labels[label["item"]] = label
    return labels


def compare(sample: list[dict[str, Any]], labels: dict[int, dict[str, Any]],
            verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Agreement of the hand labels with the judge, for each of its verdicts and weighted overall.

    The sample holds more partial and incorrect verdicts than the runs do, so the overall
    agreement weights each verdict's agreement by how often the judge gives that verdict.
    """
    judged = {(v["run"], v["id"]): v for v in verdicts}
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # agreed, labelled
    same_side = 0  # both say correct, or both say not correct: all that accuracy counts
    disagreements = []
    for item in sample:
        label = labels.get(item["item"])
        if label is None:
            continue
        if (label["run"], label["id"]) != (item["run"], item["id"]):
            raise ValueError(f"item {item['item']}: the label is for another answer")
        judge = judged.get((item["run"], item["id"]))
        if judge is None or judge["answer"] != item["answer"]:
            raise ValueError(f"item {item['item']}: the graded run changed after the sample was drawn")
        counts[judge["verdict"]][1] += 1
        same_side += (label["correctness"] == "correct") == (judge["verdict"] == "correct")
        if label["correctness"] == judge["verdict"]:
            counts[judge["verdict"]][0] += 1
        else:
            disagreements.append({"item": item["item"], "run": item["run"], "id": item["id"],
                                  "judge": judge["verdict"], "hand": label["correctness"],
                                  "note": label.get("note", "")})
    share = Counter(v["verdict"] for v in verdicts)
    checked = [verdict for verdict, (_, labelled) in counts.items() if labelled]
    weight = sum(share[verdict] for verdict in checked)
    return {
        "labelled": sum(labelled for _, labelled in counts.values()),
        "agreed": sum(agreed for agreed, _ in counts.values()),
        "agreed_on_correct_or_not": same_side,
        "by_verdict": {verdict: {"agreed": counts[verdict][0], "labelled": counts[verdict][1],
                                 "share_of_verdicts": share[verdict] / len(verdicts) if verdicts else 0.0}
                       for verdict in CORRECTNESS if counts[verdict][1]},
        "weighted_agreement": (sum(share[v] / weight * counts[v][0] / counts[v][1] for v in checked)
                               if weight else None),
        "disagreements": disagreements,
    }


def write_sample(out: Path) -> None:
    """Draw the blind sample of the judge's verdicts and write it, with its tick sheet, to `out`."""
    config = load_config()
    questions = {q.id: q for q in load_questions(PROJECT_ROOT / config["data"]["test_set"])}
    sample = draw_sample(judge_verdicts())
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sample),
                                      encoding="utf-8", newline="\n")
    (out / "sheet.html").write_text(sheet_html(sample, questions), encoding="utf-8", newline="\n")
    print(f"{len(sample)} answers drawn. Open the sheet in a browser: {out / 'sheet.html'}")


def print_report(labels_path: Path, out: Path) -> None:
    """Print how often the hand labels agree with the judge, and every disagreement."""
    sample = [json.loads(line) for line in (out / "sample.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    result = compare(sample, load_hand_labels(labels_path), judge_verdicts())
    print(f"Labelled: {result['labelled']} of {len(sample)} answers; "
          f"the hand label matches the judge on {result['agreed']}, and on "
          f"{result['agreed_on_correct_or_not']} for correct against not correct (all that accuracy counts).")
    for verdict, r in result["by_verdict"].items():
        print(f"  judge said {verdict:9}: hand agrees on {r['agreed']} of {r['labelled']} "
              f"({r['share_of_verdicts']:.0%} of the judge's verdicts are {verdict})")
    if result["weighted_agreement"] is not None:
        print(f"Agreement weighted by how often the judge gives each verdict: {result['weighted_agreement']:.0%}")
    for d in result["disagreements"]:
        print(f"  item {d['item']:2} {d['run']:22} {d['id']}: judge {d['judge']}, hand {d['hand']}"
              + (f" ({d['note']})" if d["note"] else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind hand check of the judge's correctness verdicts.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sheet", help="draw the sample and write the tick sheet")
    report = commands.add_parser("report", help="compare hand labels with the judge")
    report.add_argument("labels", type=Path, help="the labels.jsonl downloaded from the sheet")
    args = parser.parse_args()

    use_utf8_output()
    if args.command == "sheet":
        write_sample(OUT)
    else:
        if not (OUT / "sample.jsonl").exists():
            sys.exit("No sample yet: run `python -m scripts.hand_check sheet` first")
        print_report(args.labels, OUT)


if __name__ == "__main__":
    main()
