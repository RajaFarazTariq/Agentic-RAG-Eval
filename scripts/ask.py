"""Ask a question about the indexed documents (vanilla RAG, with page citations).

Run from the repo root, after python -m scripts.build_index:
    python -m scripts.ask "What is the minimum CGPA for an Associate Degree?"
    python -m scripts.ask "..." --retrieve-only   # only show the closest chunks, no LLM
"""

import argparse
import sys

from scripts.common import quiet_model_loading, use_utf8_output
from src.baselines import vanilla_rag
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder
from src.llm import LLMClient, LLMError
from src.vector_store import SearchResult, VectorStore


def label(hit: SearchResult) -> str:
    """A chunk's citation and similarity score, e.g. '[policy, p. 10] (0.71)'."""
    return f"[{hit.metadata['doc_name']}, p. {hit.metadata['page']}] ({hit.score:.2f})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the indexed documents.")
    parser.add_argument("question")
    parser.add_argument(
        "--retrieve-only", action="store_true", help="show the closest chunks without the LLM"
    )
    args = parser.parse_args()

    use_utf8_output()
    quiet_model_loading()
    config = load_config()

    index_dir = PROJECT_ROOT / config["index"]["path"]
    if not (index_dir / "manifest.json").exists():
        sys.exit("No saved index found. Build it first: python -m scripts.build_index")
    store = VectorStore(
        Embedder.from_config(config["embeddings"]),
        collection_name=config["index"]["collection"],
        path=str(index_dir),
    )
    top_k = config["retrieval"]["top_k"]

    if args.retrieve_only:
        for rank, hit in enumerate(store.search(args.question, top_k), start=1):
            print(f"{rank}. {label(hit)}\n   {hit.text[:300]}...\n")
        return

    try:
        answer = vanilla_rag(args.question, store, LLMClient.from_config(config["llm"]), top_k)
    except LLMError as err:
        sys.exit(str(err))
    cited = ", ".join(f"[{doc}, p. {page}]" for doc, page in answer.citations) or "none"
    print(f"Q: {answer.question}\nA: {answer.text}\n\nCited: {cited}\nRetrieved:")
    for hit in answer.sources:
        print(f"  {label(hit)}")


if __name__ == "__main__":
    main()
