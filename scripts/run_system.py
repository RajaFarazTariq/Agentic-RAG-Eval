"""Run one system over a question set and save every answer (the first step of an evaluation).

Run from the repo root, with the model server running (and the index built for RAG systems):
    python -m scripts.run_system --system vanilla_rag --out results/dev/vanilla_rag.json
    python -m scripts.run_system --system llm_only --questions test --out results/test/llm_only.json
    python -m scripts.run_system ... --resume      # continue a run that was cut off
    python -m scripts.run_system --system agentic_rag --questions routing --out results/routing/agentic_rag.json

For each question it saves the answer, the passages shown to the model, the time taken,
and the model calls and tokens used. The file is rewritten after every question, so an
interrupted run loses at most one answer. Grade the file with scripts/grade_run.py.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.common import quiet_model_loading, use_utf8_output, write_json
from src.baselines import Answer, llm_only, rerank_rag, vanilla_rag
from src.config import PROJECT_ROOT, load_config
from src.llm import CallCounter, LLMClient, LLMError
from src.questions import Question, load_questions

if TYPE_CHECKING:  # heavy libraries (LangGraph, PyTorch, Chroma): only imported when used
    from src.graph import GraphSettings
    from src.reranker import Reranker
    from src.vector_store import VectorStore

SYSTEMS = ("llm_only", "vanilla_rag", "rerank_rag", "graded_rag", "agentic_rag")
RETRIEVAL_SYSTEMS = frozenset(SYSTEMS) - {"llm_only"}  # systems that search
# --questions choice -> its file in the config's `data` section
QUESTION_SETS = {"dev": "dev_set", "test": "test_set", "routing": "routing_set"}
WARM_UP = [{"role": "user", "content": "Reply with the single word: ready"}]


def git_commit() -> str:
    """The code version that made the run ("+changes" if files were edited since)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=False).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    return commit + ("+changes" if git("status", "--porcelain", "--untracked-files=no") else "")


def index_info(index_dir: Path) -> dict[str, Any]:
    """The parts of the index manifest that affect retrieval."""
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    keys = ("built_at", "embeddings", "chunking", "index", "total_chunks")
    return {key: manifest.get(key) for key in keys}


def build_system(name: str, config: dict[str, Any], llm: CallCounter
                 ) -> tuple[Callable[[str], Answer], dict[str, Any]]:
    """The system as a function question -> Answer, plus the settings that define it.

    The settings' "retrieval" says whether the system searches the documents at all.
    """
    if name == "llm_only":
        return system_function(name, config, llm), {"retrieval": False}
    if name not in RETRIEVAL_SYSTEMS:
        raise ValueError(f"Unknown system {name!r}; choose from {SYSTEMS}")
    from src.embeddings import Embedder  # heavy libraries: only when needed
    from src.vector_store import VectorStore

    index_dir = PROJECT_ROOT / config["index"]["path"]
    if not (index_dir / "manifest.json").exists():
        raise FileNotFoundError("No saved index found. Build it first: python -m scripts.build_index")
    store = VectorStore(Embedder.from_config(config["embeddings"]),
                        collection_name=config["index"]["collection"], path=str(index_dir))
    settings = {"retrieval": True, "top_k": config["retrieval"]["top_k"], "index": index_info(index_dir)}
    reranker = None
    if uses_reranker(name, config):
        reranker = load_reranker(config)
        settings.update(rerank_candidates=config["retrieval"]["rerank_candidates"],
                        reranker=dict(config["reranker"]))
    if name in ("graded_rag", "agentic_rag"):
        graph = graph_settings(name, config)
        settings["agentic"] = {**config["agentic"], "route_question": graph.route_question,
                               "check_hallucination": graph.check_hallucination}
    return system_function(name, config, llm, store, reranker), settings


def uses_reranker(name: str, config: dict[str, Any]) -> bool:
    """Does the system re-order its searches with the reranker? System 3 always, 4 and 5 if set."""
    return name == "rerank_rag" or (name in ("graded_rag", "agentic_rag") and config["agentic"]["rerank"])


def load_reranker(config: dict[str, Any]) -> Reranker:
    """The reranker, reading each passage with its document's title when the index was built so."""
    from scripts.download_data import document_titles
    from src.reranker import Reranker

    titles = document_titles() if config["index"]["add_document_title"] else None
    return Reranker.from_config(config["reranker"], titles=titles)


def system_function(name: str, config: dict[str, Any], llm: CallCounter,
                    store: VectorStore | None = None, reranker: Reranker | None = None
                    ) -> Callable[[str], Answer]:
    """The system as a function question -> Answer, over an open index and reranker.

    The official runs and the web demo (app.py) both build their systems here, so the demo
    answers with exactly the systems that were evaluated.
    """
    if name not in SYSTEMS:
        raise ValueError(f"Unknown system {name!r}; choose from {SYSTEMS}")
    if name == "llm_only":
        return lambda question: llm_only(question, llm)
    if store is None:
        raise ValueError(f"{name} searches the documents: it needs the index.")
    if reranker is None and uses_reranker(name, config):
        raise ValueError(f"{name} re-orders its searches: it needs the reranker.")
    top_k = config["retrieval"]["top_k"]
    if name == "vanilla_rag":
        return lambda question: vanilla_rag(question, store, llm, top_k)
    if name == "rerank_rag":
        candidates = config["retrieval"]["rerank_candidates"]
        return lambda question: rerank_rag(question, store, reranker, llm, candidates, top_k)
    from src.graph import AgenticRAG

    return AgenticRAG(store, llm, reranker, graph_settings(name, config))


def graph_settings(name: str, config: dict[str, Any]) -> GraphSettings:
    """The graph's steps for system 4 (graded_rag: no routing, no answer check) or 5 (agentic_rag)."""
    from src.graph import GraphSettings

    settings = GraphSettings.from_config(config)
    if name == "graded_rag":
        return replace(settings, route_question=False, check_hallucination=False)
    return settings


def answer_record(q: Question, answer_fn: Callable[[str], Answer], llm: CallCounter,
                  retrieval: bool = True) -> dict[str, Any]:
    """Answer one question and describe the result (an LLM error is recorded, not raised).

    "retrieved" is None for a system without retrieval, so it is not scored on retrieval.
    """
    llm.reset()
    record: dict[str, Any] = {"id": q.id, "type": q.type, "question": q.question, "answer": "",
                              "raw_answer": "", "citations": [], "retrieved": None, "error": "",
                              "seconds": 0.0, "retrieval_seconds": 0.0, "finish_reason": ""}
    start = time.perf_counter()
    try:
        answer = answer_fn(q.question)
    except LLMError as err:
        record["error"] = str(err)
    else:
        record.update(
            answer=answer.text, raw_answer=answer.llm.text if answer.llm else answer.text,
            citations=[[doc, page] for doc, page in answer.citations],
            retrieved=[
                {"id": hit.id, "doc": hit.metadata["doc_name"], "page": hit.metadata["page"],
                 "score": round(hit.score, 4),
                 **({"search_rank": hit.metadata["search_rank"]} if "search_rank" in hit.metadata else {}),
                 "text": hit.text} for hit in answer.sources
            ] if retrieval else None,
            retrieval_seconds=round(answer.retrieval_seconds, 3),
            finish_reason=answer.llm.finish_reason if answer.llm else "",
        )
        if answer.trace:  # the graph's steps: searches, grades, rewritten queries
            record["trace"] = answer.trace
    record.update(seconds=round(time.perf_counter() - start, 3), llm_calls=llm.calls,
                  prompt_tokens=llm.prompt_tokens, completion_tokens=llm.completion_tokens)
    return record


def save(path: Path, run: dict[str, Any], records: list[dict[str, Any]]) -> None:
    """Write the run file in one go, so it is never half-written."""
    write_json(path, {"run": run, "records": records})


def run_questions(questions: list[Question], answer_fn: Callable[[str], Answer], llm: CallCounter,
                  out: Path, run: dict[str, Any], records: list[dict[str, Any]] | None = None
                  ) -> list[dict[str, Any]]:
    """Answer every question not already in `records`, saving after each one."""
    records = list(records or [])
    done = {r["id"] for r in records}
    for q in questions:
        if q.id in done:
            continue
        record = answer_record(q, answer_fn, llm, retrieval=run.get("retrieval", True))
        records.append(record)
        save(out, run, records)
        status = f"ERROR: {record['error'][:80]}" if record["error"] else record["answer"][:90]
        print(f"{q.id:9} {q.type:13} {record['seconds']:6.1f} s {record['llm_calls']} call(s)  {status}",
              flush=True)
    order = {q.id: n for n, q in enumerate(questions)}
    records.sort(key=lambda r: order.get(r["id"], len(order)))
    save(out, run, records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one system over a question set.")
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--questions", choices=tuple(QUESTION_SETS), default="dev",
                        help="dev for trying things (default); test only for scored runs; "
                             "routing to check agentic_rag's router (not graded)")
    parser.add_argument("--out", type=Path, required=True, help="where to save the answers (.json)")
    parser.add_argument("--limit", type=int, help="answer only the first N questions")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run in --out")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set llm.model=qwen3:4b-q4_K_M (repeatable)",
    )
    args = parser.parse_args()

    use_utf8_output()
    quiet_model_loading()
    config = load_config(overrides=args.set)
    questions_file = config["data"][QUESTION_SETS[args.questions]]
    questions = load_questions(PROJECT_ROOT / questions_file)[: args.limit]

    records = None
    if args.out.exists():
        if not args.resume:
            sys.exit(f"{args.out} already exists: add --resume to continue it, or choose another --out")
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        if saved["run"]["system"] != args.system or saved["run"]["llm"]["model"] != config["llm"]["model"]:
            sys.exit(f"{args.out} is a run of another system or model; choose another --out")
        records = [r for r in saved["records"] if not r["error"]]  # retry the failed ones
    args.out.parent.mkdir(parents=True, exist_ok=True)

    client = LLMClient.from_config(config["llm"])
    llm = CallCounter(client)
    try:
        answer_fn, system_settings = build_system(args.system, config, llm)
        client.chat(WARM_UP)  # load the model before timing anything
    except (FileNotFoundError, LLMError) as err:
        sys.exit(str(err))

    run = {
        "system": args.system, **system_settings,
        "questions_file": questions_file, "questions": len(questions),
        "llm": {"base_url": client.base_url, "model": client.model,
                "temperature": client.temperature, "extra_body": client.extra_body},
        "code_version": git_commit(), "python": platform.python_version(),
        "machine": platform.platform(), "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    print(f"{args.system} on {len(questions)} {args.questions} questions with {client.model}\n")
    records = run_questions(questions, answer_fn, llm, args.out, run, records)
    run["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    save(args.out, run, records)

    errors = sum(bool(r["error"]) for r in records)
    print(f"\nSaved {len(records)} answers ({errors} errors) to {args.out}")
    if errors == len(records):
        sys.exit("Every question failed: is the model server running?")


if __name__ == "__main__":
    main()
