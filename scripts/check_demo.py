"""Check that the web demo answers like the official runs, before it goes online.

The demo runs the models with Transformers (src/local_llm.py) instead of vLLM, and cannot
force the graph's JSON replies into form. This script runs the demo's own code on the first
test questions, with each model and each system the demo offers, and compares every answer
with the official one. It also records how long each question takes, to set the demo's
gpu_seconds. Nothing is tuned on these questions: the answers are only compared.

On Kaggle (two T4 GPUs; Qwen3-8B is spread over both), after the index is built:
    python -m scripts.check_demo --out /kaggle/working/demo_check --limit 20
Running it again continues an unfinished check.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
from pathlib import Path
from typing import Any

from scripts.common import quiet_model_loading, use_utf8_output, write_json
from scripts.run_system import git_commit, index_info, load_reranker, run_questions, system_function
from src.config import PROJECT_ROOT, load_config
from src.llm import CallCounter
from src.questions import load_questions

DEMO_SYSTEMS = ("vanilla_rag", "rerank_rag", "graded_rag", "agentic_rag")  # as app.LIVE_SYSTEMS


def folder_name(model: str) -> str:
    """The results folder of a model: "Qwen/Qwen3-8B" -> "qwen3-8b"."""
    return model.split("/")[-1].lower()


def compare(records: list[dict[str, Any]], official: list[dict[str, Any]]) -> dict[str, Any]:
    """How the demo's answers compare with the official answers to the same questions."""
    by_id = {record["id"]: record for record in official}
    missing = [record["id"] for record in records if record["id"] not in by_id]
    if missing:
        raise ValueError(f"No official answer for {missing}")
    answered = [record for record in records if not record["error"]]
    different = [record["id"] for record in answered if record["answer"] != by_id[record["id"]]["answer"]]
    fallbacks = sum(bool(step.get("fallback")) for record in answered for step in record.get("trace", []))
    seconds = [record["seconds"] for record in answered]
    return {"questions": len(records), "errors": len(records) - len(answered),
            "same_answer": len(answered) - len(different), "different": different,
            "unusable_json_replies": fallbacks,  # steps that fell back because a reply was not valid JSON
            "same_search_pages": sum(pages(record) == pages(by_id[record["id"]]) for record in answered),
            "mean_seconds": round(sum(seconds) / len(seconds), 1) if seconds else None,
            "max_seconds": max(seconds, default=None),
            "mean_llm_calls": round(sum(r["llm_calls"] for r in answered) / len(answered), 2) if answered else None}


def pages(record: dict[str, Any]) -> list[tuple[str, int]]:
    """The pages an answer was written from, in order."""
    return [(hit["doc"], hit["page"]) for hit in record.get("retrieved") or []]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the demo's answers with the official ones.")
    parser.add_argument("--out", type=Path, required=True, help="folder for the answers and the summary")
    parser.add_argument("--limit", type=int, default=20, help="the first N test questions (default 20)")
    parser.add_argument("--systems", nargs="+", choices=DEMO_SYSTEMS, default=list(DEMO_SYSTEMS))
    parser.add_argument("--device", default="auto", help='"auto" spreads a model over all GPUs (default)')
    args = parser.parse_args()

    use_utf8_output()
    quiet_model_loading()
    import torch  # heavy libraries: only once the arguments are fine

    from src.embeddings import Embedder
    from src.local_llm import LocalLLM
    from src.vector_store import VectorStore

    # As on the Space: no server to force the JSON form of the graph's replies.
    config = load_config(overrides=["agentic.json_schema=false", f"demo.device={args.device}"])
    questions = load_questions(PROJECT_ROOT / config["data"]["test_set"])[: args.limit]
    index_dir = PROJECT_ROOT / config["index"]["path"]
    store = VectorStore(Embedder.from_config(config["embeddings"]),
                        collection_name=config["index"]["collection"], path=str(index_dir))
    reranker = load_reranker(config)
    summary: dict[str, Any] = {"questions_file": config["data"]["test_set"], "limit": args.limit,
                               "demo": config["demo"], "code_version": git_commit(),
                               "torch": torch.__version__, "machine": platform.platform(), "results": {}}
    for model in config["demo"]["models"]:
        llm = CallCounter(LocalLLM.from_config(model, config["demo"]))
        folder = folder_name(model["name"])
        for system in args.systems:
            out = args.out / folder / f"{system}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            saved = json.loads(out.read_text(encoding="utf-8"))["records"] if out.exists() else None
            run = {"system": system, "retrieval": True, "backend": "transformers", "llm": model,
                   "index": index_info(index_dir), "agentic": config["agentic"]}
            print(f"\n{system} with {model['name']} on {len(questions)} test questions")
            records = run_questions(questions, system_function(system, config, llm, store, reranker), llm,
                                    out, run, [r for r in saved or [] if not r["error"]])
            official_path = PROJECT_ROOT / "results" / "test" / folder / f"{system}.json"
            official = json.loads(official_path.read_text(encoding="utf-8"))["records"]
            result = compare(records, official)
            summary["results"][f"{folder}/{system}"] = result
            print(f"Same answer as the official run: {result['same_answer']} of {result['questions']}; "
                  f"different: {result['different']}; slowest question {result['max_seconds']} s")
            write_json(args.out / "summary.json", summary)
        del llm  # free the GPUs for the next model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"\nSaved the answers and summary.json to {args.out}")


if __name__ == "__main__":
    main()
