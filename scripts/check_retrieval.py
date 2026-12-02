"""Check retrieval on the dev set: at what rank does each question's source page appear?

Run from the repo root, after building the index:
    python -m scripts.check_retrieval
    python -m scripts.check_retrieval --set index.path=data/index_titles   # another index

Only searches (no LLM), so it is quick even on a laptop CPU.
"""

import argparse
import sys

from scripts.common import quiet_model_loading, use_utf8_output
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder
from src.evaluate import source_rank
from src.questions import load_questions
from src.vector_store import VectorStore

SEARCH_DEPTH = 10  # look this far down the results for the source page


def main() -> None:
    parser = argparse.ArgumentParser(description="Check retrieval on the dev set.")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set index.path=data/index_titles (repeatable)",
    )
    args = parser.parse_args()

    use_utf8_output()
    quiet_model_loading()
    config = load_config(overrides=args.set)

    index_dir = PROJECT_ROOT / config["index"]["path"]
    print(f"Index: {index_dir}")
    if not (index_dir / "manifest.json").exists():
        sys.exit("No saved index found. Build it first: python -m scripts.build_index")
    store = VectorStore(
        Embedder.from_config(config["embeddings"]),
        collection_name=config["index"]["collection"],
        path=str(index_dir),
    )
    questions = load_questions(PROJECT_ROOT / config["data"]["dev_set"])
    top_k = config["retrieval"]["top_k"]

    ranks = []
    print(f"{'id':7} {'type':13} source-page rank (- = not in top {SEARCH_DEPTH})")
    for q in questions:
        results = store.search(q.question, SEARCH_DEPTH)
        if not q.sources:
            print(f"{q.id:7} {q.type:13} (no source; best score {results[0].score:.2f})")
            continue
        found = [source_rank(results, source) for source in q.sources]
        ranks += found
        shown = ", ".join("-" if r is None else str(r) for r in found)
        print(f"{q.id:7} {q.type:13} {shown}")

    in_top_k = sum(r is not None and r <= top_k for r in ranks)
    in_depth = sum(r is not None for r in ranks)
    print(f"\nSource pages in the top {top_k} (what the LLM sees): {in_top_k}/{len(ranks)}")
    print(f"Source pages in the top {SEARCH_DEPTH}: {in_depth}/{len(ranks)}")


if __name__ == "__main__":
    main()
