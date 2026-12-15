"""Build the static results explorer: one web page with every official test-set answer.

Run from the repo root:
    python -m scripts.build_explorer                 # writes build/explorer/

For each of the 100 test questions and both models, the page shows the answer key and
every system's official answer, unchanged, with the judge's verdicts, the steps the
system took and the passages it read; above them, the accuracy of each system. It needs
no server and no GPU, so it is hosted for free as a static Hugging Face Space. The
wording is that of the web demo (src/demo.py). Uploading is done by hand, logged in to
Hugging Face (the command is printed at the end).

At the top, the page plays a recording of the live demo, demo.mp4, from the Space itself.
The video is not in this repository: it is uploaded to the Space once, and the page hides
its player where the file is missing. Its poster image is assets/demo_poster.jpg.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any

from scripts.common import use_utf8_output
from scripts.grade_run import percent
from scripts.results_table import interval, load_reports, names, problems
from src.config import PROJECT_ROOT, load_config
from src.demo import (HTML, SYSTEM_LABELS, Document, answer_key, baseline_steps, link_citations,
                      load_official, page_link, question_choice, read_documents, step_line, verdict_line)
from src.questions import Question, load_questions

REPO = "https://github.com/RajaFarazTariq/Agentic-RAG-Eval"
TYPE_LABELS = {"factual": "Factual", "paraphrase": "Paraphrase", "table": "Table", "multi_hop": "Multi-hop",
               "unanswerable": "Unanswerable"}
MARKER = ".explorer-build"  # marks a folder this script wrote, so only such a folder is replaced
VIDEO = "demo.mp4"  # the recording of the live demo, uploaded to the Space by hand
POSTER = Path("assets") / "demo_poster.jpg"  # the frame shown before the video plays

README = """---
title: Agentic RAG Eval
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: other
short_description: Agentic RAG over Pakistani university and HEC rules
---

# Agentic RAG over Pakistani university and HEC rules

Every official test-set answer of [Agentic-RAG-Eval](https://github.com/RajaFarazTariq/Agentic-RAG-Eval):
five systems, two models, 100 questions, with the judge's verdicts, the steps each system took and the
passages it read, below a short recording of the live demo. The code, the method and the full results
are in the GitHub repository.

Copyright (c) 2026 Raja Faraz Tariq. All rights reserved: see LICENSE. The HEC and university
documents belong to their publishers; each passage links to its official PDF.
"""


def steps(system: str, row: dict[str, Any], documents: dict[str, Document], settings: dict[str, Any]) -> list[str]:
    """The steps one answer took, in plain words."""
    if row["trace"]:
        return [step_line(step, documents, HTML) for step in row["trace"]]
    if system == "llm_only":
        return [f"{HTML.bold('Answer')} from the model's memory, without searching the documents."]
    return baseline_steps(system, settings["top_k"], settings["rerank_candidates"], HTML)


def answer_view(system: str, row: dict[str, Any], documents: dict[str, Document],
                settings: dict[str, Any]) -> dict[str, Any]:
    """One official answer, ready for the page: every part already written as safe HTML."""
    plural = "" if row["llm_calls"] == 1 else "s"
    return {"kind": row["correctness"], "verdict": html.escape(verdict_line(row)),
            "answer": link_citations(row["answer"], documents, HTML),
            "cost": f"{row['seconds']:.1f} s · {row['llm_calls']} model call{plural}",
            "steps": steps(system, row, documents, settings),
            "passages": [passage["id"] for passage in row["passages"]]}


def passage_view(passage: dict[str, Any], documents: dict[str, Document]) -> dict[str, str]:
    """One passage: a link to its page and its text."""
    doc, page = passage["doc"], int(passage["page"])
    title = documents[doc].title if doc in documents else doc
    return {"label": page_link(doc, page, documents, f"{title}, p. {page}", HTML), "text": HTML.escape(passage["text"])}


def results_table(reports: list[dict[str, Any]]) -> str:
    """Each system's accuracy with each model (and its 95% interval), as an HTML table."""
    models: list[str] = []
    cells: dict[str, dict[str, str]] = {}
    for report in reports:
        system, model = report["run"]["system"], names(report)[1]
        if system not in SYSTEM_LABELS or any(problems(report)):
            continue  # unfinished grading: not shown, as in the explorer's answers
        if model not in models:
            models.append(model)
        cells.setdefault(system, {})[model] = (f"<b>{percent(report['summary']['accuracy'])}</b> "
                                               f"<span class=\"muted\">({interval(report)})</span>")
    head = "".join(f"<th>{html.escape(model)}</th>" for model in models)
    rows = "".join(f"<tr><td>{html.escape(SYSTEM_LABELS[system])}</td>"
                   + "".join(f"<td>{cells[system].get(model, '-')}</td>" for model in models) + "</tr>"
                   for system in SYSTEM_LABELS if system in cells)
    return f"<table><thead><tr><th>System</th>{head}</tr></thead><tbody>{rows}</tbody></table>"


def explorer_data(questions: list[Question], official: dict[str, Any], documents: dict[str, Document],
                  settings: dict[str, Any]) -> dict[str, Any]:
    """Everything the page shows, by question, model and system. Passages are stored once."""
    models = sorted({model for by_model in official.values() for model in by_model}, reverse=True)
    passages: dict[str, dict[str, str]] = {}
    answers: dict[str, dict[str, dict[str, Any]]] = {}
    for question in questions:
        for model, by_system in official.get(question.id, {}).items():
            for system in SYSTEM_LABELS:
                row = by_system.get(system)
                if row is None:
                    continue
                for passage in row["passages"]:
                    passages.setdefault(passage["id"], passage_view(passage, documents))
                answers.setdefault(question.id, {}).setdefault(model, {})[system] = answer_view(
                    system, row, documents, settings)
    return {"models": models, "systems": [[key, label] for key, label in SYSTEM_LABELS.items()],
            "types": TYPE_LABELS,
            "questions": [{"id": q.id, "type": q.type, "choice": html.escape(question_choice(q)),
                           "question": HTML.escape(q.question), "key": answer_key(q, documents, HTML)}
                          for q in questions if q.id in answers],
            "answers": answers, "passages": passages}


def page_html(data: dict[str, Any], table: str) -> str:
    """The page: the template, the results table and the data (safe inside a script tag)."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (PAGE.replace("%RESULTS%", table).replace("%REPO%", REPO).replace("%VIDEO%", VIDEO)
            .replace("%POSTER%", POSTER.name).replace("%DATA%", payload))


def build(out: Path, root: Path = PROJECT_ROOT) -> list[Path]:
    """Write the explorer's folder and return the files written, relative to it."""
    if out.exists():
        if not (out / MARKER).is_file():
            raise FileExistsError(f"{out} exists and was not written by this script: choose another --out.")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    config = load_config(root / "configs" / "base.yaml")
    questions = load_questions(root / config["data"]["test_set"])
    documents = read_documents(root / "data" / "sources.csv")
    results = root / "results" / "test"
    data = explorer_data(questions, load_official(results), documents, config["retrieval"])
    page = page_html(data, results_table(load_reports(results)))
    for name, text in (("index.html", page), ("README.md", README),
                       (MARKER, "Written by scripts/build_explorer.py; replaced on every run.\n")):
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    shutil.copyfile(root / "LICENSE", out / "LICENSE")
    shutil.copyfile(root / POSTER, out / POSTER.name)
    return [Path("index.html"), Path("README.md"), Path("LICENSE"), Path(POSTER.name)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the static explorer of the official answers.")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "build" / "explorer")
    args = parser.parse_args()
    use_utf8_output()
    written = build(args.out)
    size = (args.out / "index.html").stat().st_size / 1e6
    print(f"Wrote {len(written)} files to {args.out} (index.html: {size:.1f} MB)")
    print("\nUpload them, logged in to Hugging Face (hf auth login), with:")
    print(f'    hf upload <your-name>/<space-name> "{args.out}" . --repo-type space --exclude {MARKER}')
    print(f"The recording of the live demo is uploaded once, the same way, as {VIDEO}; this upload keeps it.")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agentic RAG Eval: official answers</title>
<style>
:root { --bg: #ffffff; --text: #1f2328; --muted: #59636e; --line: #d8dee4; --card: #f6f8fa;
        --link: #0b62c4; --good: #1a7f37; --mid: #9a6700; --bad: #cf222e; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d1117; --text: #e6edf3; --muted: #9198a1; --line: #30363d; --card: #161b22;
          --link: #4493f8; --good: #3fb950; --mid: #d29922; --bad: #f85149; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
       font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 1.6rem; margin: 0 0 8px; }
h2 { font-size: 1.15rem; margin: 28px 0 10px; }
h3 { font-size: 1.02rem; margin: 0 0 6px; }
a { color: var(--link); }
.muted { color: var(--muted); }
table { border-collapse: collapse; width: 100%; font-size: .95rem; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); }
th { font-weight: 600; }
td .muted { white-space: nowrap; }
.scroll { overflow-x: auto; }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 12px 0; }
select, button { font: inherit; color: var(--text); background: var(--card); border: 1px solid var(--line);
                 border-radius: 6px; padding: 6px 10px; }
select#question { flex: 1 1 420px; min-width: 0; }
button { cursor: pointer; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; margin: 12px 0; }
.verdict { font-weight: 600; margin: 0 0 8px; }
.verdict.correct { color: var(--good); } .verdict.partial { color: var(--mid); } .verdict.incorrect { color: var(--bad); }
.answer { white-space: pre-line; margin: 0 0 8px; }
.cost { color: var(--muted); font-size: .9rem; margin: 0; }
details { margin-top: 8px; }
summary { cursor: pointer; color: var(--muted); }
ol { padding-left: 1.4em; margin: 8px 0 0; }
li { margin: 4px 0; }
blockquote { margin: 4px 0 12px; padding: 0 0 0 12px; border-left: 3px solid var(--line); color: var(--muted); }
footer { margin-top: 32px; color: var(--muted); font-size: .9rem; }
video { display: block; width: 100%; height: auto; border-radius: 6px; background: #000; margin: 4px 0 10px; }
#live-demo ol { margin-top: 0; }
</style>
</head>
<body>
<main>
<h1>Agentic RAG over Pakistani university and HEC rules</h1>
<p>The official answers of five systems, from a plain model to an agentic one, with two small open models
(Qwen3-4B and Qwen3-8B), to a hand-built test set of 100 questions about 42 official documents: 19 HEC
policies and the regulations of 11 universities. Every answer is shown unchanged, with the judge's verdict,
the steps the system took and the passages it read. <a href="%REPO%" target="_blank" rel="noopener">Code,
method and full results on GitHub</a>.</p>

<section id="live-demo">
<h2>Watch the live demo</h2>
<!-- Without the recording next to the page (it is uploaded to the Space separately), the player is hidden. -->
<video controls preload="metadata" poster="%POSTER%"><source src="%VIDEO%" type="video/mp4"
  onerror="document.getElementById('live-demo').hidden = true"></video>
<ol class="muted">
  <li>A factual question: one search, a cited answer, and the citation opening the official PDF at its page.</li>
  <li>A two-part question: the grader finds a part missing, and the system searches again.</li>
  <li>A question the documents cannot answer: two searches find nothing, and it refuses.</li>
  <li>An off-topic message: the router replies without searching.</li>
</ol>
<p class="muted">Recorded on Kaggle's free T4 GPUs, with Qwen3-8B and system 5. The first three questions come from
the development set, which is not scored. The answers are not edited; the waiting while the model works is cut,
and each answer shows its real time.</p>
</section>

<h2>Accuracy on the 100 test questions</h2>
<p class="muted">Correct answers, refusals of unanswerable questions included; in brackets, the 95% interval.</p>
<div class="scroll">%RESULTS%</div>

<h2>Browse the answers</h2>
<div class="controls">
  <label for="question" class="muted">Question</label>
  <select id="question"></select>
  <label for="model" class="muted">Model</label>
  <select id="model"></select>
  <button id="previous" type="button">Previous</button>
  <button id="next" type="button">Next</button>
</div>
<div id="view"></div>

<footer>
<p>The answers come from the repository's <code>results/test/</code>, unchanged. To ask your own question, run the
live demo (<code>app.py</code>) as described in the <a href="%REPO%#quick-start-windows-python-314" target="_blank"
rel="noopener">README</a>. The documents belong to their publishers; each passage links to its official PDF.</p>
<p>Copyright (c) 2026 Raja Faraz Tariq. All rights reserved.</p>
</footer>
</main>
<script type="application/json" id="data">%DATA%</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const questionSelect = document.getElementById("question");
const modelSelect = document.getElementById("model");
const view = document.getElementById("view");
const ids = [];  // the questions in the order of the list, for Previous and Next

for (const [type, label] of Object.entries(data.types)) {
  const group = document.createElement("optgroup");
  const ofType = data.questions.filter(q => q.type === type);
  group.label = `${label} (${ofType.length})`;
  for (const q of ofType) {
    const option = document.createElement("option");
    option.value = q.id;
    option.innerHTML = q.choice;
    group.appendChild(option);
    ids.push(q.id);
  }
  if (ofType.length) questionSelect.appendChild(group);
}
for (const model of data.models) {
  const option = document.createElement("option");
  option.value = option.textContent = model;
  modelSelect.appendChild(option);
}

function card(label, answer) {
  const steps = answer.steps.map(step => `<li>${step}</li>`).join("");
  const passages = answer.passages.map((id, n) =>
    `<p><b>[${n + 1}]</b> ${data.passages[id].label}</p><blockquote>${data.passages[id].text}</blockquote>`).join("");
  return `<section class="card"><h3>${label}</h3>` +
    `<p class="verdict ${answer.kind}">${answer.verdict}</p>` +
    `<p class="answer">${answer.answer}</p><p class="cost">${answer.cost}</p>` +
    `<details><summary>Steps the system took (${answer.steps.length})</summary><ol>${steps}</ol></details>` +
    (passages ? `<details><summary>Passages it read (${answer.passages.length})</summary>${passages}</details>` : "") +
    `</section>`;
}

function render() {
  const q = data.questions.find(q => q.id === questionSelect.value);
  const answers = (data.answers[q.id] || {})[modelSelect.value] || {};
  view.innerHTML = `<section class="card"><h3>${q.id}: ${q.question}</h3>` +
    `<p><b>Answer key:</b> ${q.key}</p></section>` +
    data.systems.filter(([key]) => answers[key]).map(([key, label]) => card(label, answers[key])).join("");
  history.replaceState(null, "", `#${q.id}/${modelSelect.value}`);
}

function step(by) {
  const next = ids.indexOf(questionSelect.value) + by;
  if (next >= 0 && next < ids.length) { questionSelect.value = ids[next]; render(); }
}

const [hashId, hashModel] = decodeURIComponent(location.hash.slice(1)).split("/");
if (ids.includes(hashId)) questionSelect.value = hashId;
if (data.models.includes(hashModel)) modelSelect.value = hashModel;
questionSelect.addEventListener("change", render);
modelSelect.addEventListener("change", render);
document.getElementById("previous").addEventListener("click", () => step(-1));
document.getElementById("next").addEventListener("click", () => step(1));
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
