"""Check retrieval on the dev set: at what rank does each question's source page appear?

Run from the repo root, after building the index:
    python -m scripts.check_retrieval
    python -m scripts.check_retrieval --set index.path=data/index_titles   # another index
    python -m scripts.check_retrieval --rerank   # also re-order the candidates with the reranker

Only searches (no LLM), so it is quick even on a laptop CPU. With --rerank it shows each
source page's rank before and after the reranker (the first run downloads it, about 2.3 GB).
"""

import argparse
import sys

from scripts.common import quiet_model_loading, use_utf8_output
from scripts.download_data import document_titles
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder
from src.evaluate import source_rank
from src.questions import load_questions
from src.vector_store import VectorStore

SEARCH_DEPTH = 10  # look this far down the results for the source page
CUTOFFS = (3, 5, 10, 20)  # reported with --rerank


def rank_text(rank: int | None) -> str:
    """A source page's rank for printing: "-" when it was not found."""
    return "-" if rank is None else str(rank)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check retrieval on the dev set.")
    parser.add_argument("--rerank", action="store_true",
                        help="re-order retrieval.rerank_candidates results with the reranker")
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
    depth = config["retrieval"]["rerank_candidates"] if args.rerank else SEARCH_DEPTH
    reranker = None
    if args.rerank:
        from src.reranker import Reranker  # loads the cross-encoder: only when asked for

        titles = document_titles() if config["index"]["add_document_title"] else None
        reranker = Reranker.from_config(config["reranker"], titles=titles)
        print(f"Reranker: {config['reranker']['model_name']} on the top {depth} search results")

    before, after = [], []
    header = "search rank → reranked rank" if reranker else "source-page rank"
    print(f"{'id':7} {'type':13} {header} (- = not in the top {depth})")
    for q in questions:
        results = store.search(q.question, depth)
        if not q.sources:
            print(f"{q.id:7} {q.type:13} (no source; best search score {results[0].score:.2f})")
            continue
        found = [source_rank(results, source) for source in q.sources]
        before += found
        if reranker is None:
            print(f"{q.id:7} {q.type:13} {', '.join(rank_text(r) for r in found)}")
            continue
        reranked = reranker.rerank(q.question, results, depth)
        moved = [source_rank(reranked, source) for source in q.sources]
        after += moved
        print(f"{q.id:7} {q.type:13} " + ", ".join(f"{rank_text(a)} → {rank_text(b)}"
                                                    for a, b in zip(found, moved)))

    def count(ranks: list[int | None], cutoff: int) -> int:
        return sum(r is not None and r <= cutoff for r in ranks)

    if reranker is None:
        print(f"\nSource pages in the top {top_k} (what the LLM sees): {count(before, top_k)}/{len(before)}")
        print(f"Source pages in the top {SEARCH_DEPTH}: {count(before, SEARCH_DEPTH)}/{len(before)}")
        return
    print(f"\nSource pages found (of {len(before)}):   search   reranked")
    for cutoff in CUTOFFS:
        if cutoff <= depth:
            print(f"  in the top {cutoff:<2}{' (what the LLM sees)' if cutoff == top_k else '':20}"
                  f" {count(before, cutoff):6}   {count(after, cutoff):8}")


if __name__ == "__main__":
    main()
