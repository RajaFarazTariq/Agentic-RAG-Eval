"""What the web demo (app.py) shows, written as Markdown.

- An answer, with each citation linked to the official PDF at that page.
- The passages the answer was written from.
- The steps the system took (the graph's searches, grades, rewrites and checks).
- The official test-set answers of every system, with the judge's verdicts.

Plain functions, so they are tested without a browser or a model.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.citations import PAGE_CITATION
from src.config import PROJECT_ROOT
from src.questions import Question
from src.search_result import SearchResult

SOURCES_CSV = PROJECT_ROOT / "data" / "sources.csv"
SYSTEM_LABELS = {
    "llm_only": "System 1: LLM only (no documents)",
    "vanilla_rag": "System 2: vanilla RAG",
    "rerank_rag": "System 3: RAG + reranker",
    "graded_rag": "System 4: + grading and rewriting",
    "agentic_rag": "System 5: + routing and answer checking",
}
VERDICTS = {"correct": "✔️ Correct", "partial": "◐ Partly correct", "incorrect": "✗ Incorrect"}
FAITHFULNESS = {"supported": "every claim is backed by its passages",
                "unsupported": "makes a claim its passages do not back"}
FALLBACK = " _(the model's reply was unusable, so this step did what the system without it does)_"
MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~$])")
LIST_START = re.compile(r"^(\s*)(\d+)([.)])|^(\s*)([-+])")  # "8. " or "- " would start a list


@dataclass(frozen=True)
class Document:
    """One source document: its title and official link."""

    title: str
    url: str


def read_documents(path: Path = SOURCES_CSV) -> dict[str, Document]:
    """Every document's title and link, by doc name (the file name without ".pdf")."""
    with path.open(encoding="utf-8", newline="") as file:
        return {Path(row["file"]).stem: Document(row["title"], row["url"]) for row in csv.DictReader(file)}


def escape(text: str) -> str:
    """Show text from a document or a model as it is, not as Markdown formatting."""
    text = MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(text.split()))
    return LIST_START.sub(lambda m: f"{m[1]}{m[2]}\\{m[3]}" if m[2] else f"{m[4]}\\{m[5]}", text)


def page_link(doc: str, page: int, documents: dict[str, Document], text: str | None = None) -> str:
    """A Markdown link to the official PDF at that page, e.g. [doc, p. 4](https://...pdf#page=4)."""
    label = text or f"{doc}, p. {page}"
    document = documents.get(doc)
    if document is None or not document.url:
        return f"\\[{escape(label)}\\]"
    return f"[{escape(label)}]({document.url}#page={page})"


def link_citations(text: str, documents: dict[str, Document]) -> str:
    """The answer with each [doc_name, p. N] turned into a link to that page."""
    return PAGE_CITATION.sub(lambda m: page_link(m[1].strip(), int(m[2]), documents), text)


def passages_markdown(sources: list[SearchResult], documents: dict[str, Document]) -> str:
    """The passages an answer was written from, numbered as the model saw them."""
    if not sources:
        return "No passages: this answer was not written from the documents."
    parts = []
    for number, hit in enumerate(sources, start=1):
        doc, page = hit.metadata["doc_name"], int(hit.metadata["page"])
        title = documents[doc].title if doc in documents else doc
        parts.append(f"**[{number}]** {page_link(doc, page, documents, f'{title}, p. {page}')}\n\n"
                     f"> {escape(hit.text)}")
    return "\n\n".join(parts)


def pages(passages: list[list[Any]], documents: dict[str, Document]) -> str:
    """A list of [doc, page] pairs as links: "[a, p. 1](...), [b, p. 7](...)"."""
    return ", ".join(page_link(doc, int(page), documents) for doc, page in passages) or "none"


def baseline_steps(system: str, top_k: int, candidates: int) -> list[str]:
    """What systems 2 and 3 always do: they have no graph, so they leave no trace."""
    if system == "vanilla_rag":
        return [f"**Search**: the question finds the {top_k} closest passages.",
                "**Answer** from them."]
    return [f"**Search**: the question finds {candidates} candidate passages.",
            f"**Rerank**: the reranker keeps the best {top_k}.",
            "**Answer** from them."]


def step_line(step: dict[str, Any], documents: dict[str, Document]) -> str:
    """One of the graph's steps in plain words."""
    name = step["step"]
    if name == "route_question":
        where = ("search the documents" if step["route"] == "documents"
                 else "reply directly: the message is not about the documents")
        line = f"**Route**: {where}." + (f" _{escape(step['reason'])}_" if step.get("reason") else "")
    elif name == "direct_answer":
        line = "**Reply** without searching (not from the documents)."
    elif name == "retrieve":
        line = f"**Search** for “{escape(step['query'])}”: {step['found']} passages."
        if "passages" in step:
            line += f" The closest: {pages(step['passages'], documents)}."
    elif name == "rerank":
        line = f"**Rerank**: keeps the best {len(step['passages'])}: {pages(step['passages'], documents)}."
    elif name == "grade_documents":
        relevant = step["relevant"]
        kept = pages([step["passages"][number - 1] for number in relevant], documents) if relevant else "none"
        enough = ("enough to answer" if step["complete"]
                  else f"not enough; missing: {escape(step['missing'] or 'the rest of the answer')}")
        line = f"**Grade**: {len(relevant)} of {len(step['passages'])} passages are relevant ({kept}); {enough}."
        if step.get("reason"):
            line += f" _{escape(step['reason'])}_"
    elif name == "rewrite_query":
        line = f"**Rewrite**: the next search looks for “{escape(step['query'])}”."
    elif name == "generate":
        again = " again, fixing what the check found" if step.get("attempt", 1) > 1 else ""
        line = f"**Answer**{again}, from {step['passages']} passages."
    elif name == "check_hallucination":
        if step["supported"]:
            line = "**Check**: every claim is backed by the passages."
        else:
            claims = "; ".join(f"“{escape(claim)}”" for claim in step["unsupported"]) or "a claim"
            line = f"**Check**: not backed by the passages: {claims}."
    elif name == "refuse":
        line = "**Refuse**: nothing relevant was found, so no answer is written."
    else:
        line = f"**{escape(name)}**"
    return line + (FALLBACK if step.get("fallback") else "")


def steps_markdown(lines: list[str]) -> str:
    """Steps as a numbered list."""
    return "\n".join(f"{number}. {line}" for number, line in enumerate(lines, start=1))


def cost_markdown(model: str, seconds: float, calls: int, prompt_tokens: int, completion_tokens: int) -> str:
    """What one answer cost, in one line."""
    plural = "" if calls == 1 else "s"
    return (f"{escape(model)} · {seconds:.1f} s · {calls} model call{plural} · "
            f"{prompt_tokens:,} tokens read, {completion_tokens:,} written")


# The official test-set answers ------------------------------------------------------------

def model_label(folder: str) -> str:
    """A results folder's model name for people: "qwen3-8b" -> "Qwen3-8B"."""
    family, _, size = folder.rpartition("-")
    return f"{family.capitalize()}-{size.upper()}" if family else folder


def load_official(results_dir: Path) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """The graded test-set answers, by question id, then model label, then system.

    Each answer joins its graded row (verdicts) with its run record (the passages shown).
    Runs whose grading is incomplete are left out, as in the results tables.
    """
    official: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for graded_path in sorted(results_dir.glob("*/*.graded.json")):
        system = graded_path.name.removesuffix(".graded.json")
        if system not in SYSTEM_LABELS:
            continue
        graded = json.loads(graded_path.read_text(encoding="utf-8"))
        rows = graded["rows"]
        if any(row["correctness"] not in VERDICTS for row in rows):
            continue  # not fully graded
        records = json.loads(graded_path.with_name(f"{system}.json").read_text(encoding="utf-8"))["records"]
        by_id = {record["id"]: record for record in records}
        model = model_label(graded_path.parent.name)
        for row in rows:
            record = by_id[row["id"]]
            official.setdefault(row["id"], {}).setdefault(model, {})[system] = {
                **row, "retrieved": [[hit["doc"], hit["page"]] for hit in record.get("retrieved") or []]}
    return official


def question_choice(question: Question) -> str:
    """How a test question is listed for choosing: its id, type and start."""
    text = question.question if len(question.question) <= 90 else question.question[:89] + "…"
    return f"{question.id} ({question.type.replace('_', '-')}): {text}"


def verdict_line(row: dict[str, Any]) -> str:
    """The judge's (or the refusal rule's) verdicts on one answer."""
    verdict = VERDICTS[row["correctness"]]
    if row["correctness_by"] == "rule":
        verdict += " (the system refused)" if row["scores"].get("refused") else ""
    faithful = FAITHFULNESS.get(row.get("faithfulness") or "")
    return verdict + (f" · {faithful}" if faithful else "")


def official_markdown(question: Question, answers: dict[str, dict[str, Any]],
                      documents: dict[str, Document]) -> str:
    """One test question with its answer key and every system's official answer."""
    if question.sources:
        key = f"{escape(question.reference_answer)} Source: " + pages(
            [[source.doc, source.page] for source in question.sources], documents) + "."
    else:
        key = "Not in the documents: the right answer is to refuse."
    parts = [f"**{question.id}** ({question.type.replace('_', '-')}): {escape(question.question)}",
             f"**Answer key:** {key}"]
    for system, label in SYSTEM_LABELS.items():
        row = answers.get(system)
        if row is None:
            continue
        plural = "" if row["llm_calls"] == 1 else "s"
        cost = f"{row['seconds']:.1f} s · {row['llm_calls']} model call{plural}"
        shown = f" · passages: {pages(row['retrieved'], documents)}" if row["retrieved"] else ""
        parts.append(f"#### {label}\n{verdict_line(row)}\n\n{link_citations(row['answer'], documents)}\n\n"
                     f"_{cost}_{shown}")
    return "\n\n".join(parts)
