"""Build the saved search index from every document listed in data/sources.csv.

Run from the repo root, after python -m scripts.download_data:
    python -m scripts.build_index
    python -m scripts.build_index --limit 2   # only the first 2 documents, for a quick check
    python -m scripts.build_index --set index.add_document_title=true --set index.path=data/x

On a GPU this takes minutes; on an older laptop CPU it can take hours.
The index is written to data/index/, with a manifest.json recording how it was built.
"""

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from scripts.common import quiet_model_loading, use_utf8_output
from scripts.download_data import read_sources
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder
from src.ingest import DocumentReport, index_document
from src.vector_store import VectorStore


LIBRARIES = ["torch", "sentence-transformers", "transformers", "chromadb", "pymupdf"]


def library_versions() -> dict[str, str]:
    """Installed versions of the libraries that affect the index (they can differ by machine)."""
    return {name: version(name) for name in LIBRARIES}


def write_manifest(
    path: Path,
    config: dict[str, Any],
    reports: list[DocumentReport],
    seconds: float,
    device: str,
) -> None:
    """Save the settings and per-document counts of a build, so results can be traced to it."""
    manifest = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": device,
        "python": platform.python_version(),
        "libraries": library_versions(),
        "embeddings": config["embeddings"],
        "chunking": config["chunking"],
        "index": config.get("index", {}),
        "documents": [
            {"file": f"{r.doc_name}.pdf", "pages_with_text": r.pages_with_text, "chunks": r.chunks}
            for r in reports
        ],
        "total_chunks": sum(r.chunks for r in reports),
        "build_seconds": round(seconds),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the saved search index.")
    parser.add_argument("--limit", type=int, help="index only the first N documents")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set index.add_document_title=true (repeatable)",
    )
    args = parser.parse_args()

    use_utf8_output()
    quiet_model_loading()
    config = load_config(overrides=args.set)

    raw_dir = PROJECT_ROOT / config["data"]["raw_dir"]
    sources = read_sources()[: args.limit]
    pdfs = [raw_dir / source["file"] for source in sources]
    titles = {source["file"]: source["title"] for source in sources}
    missing = [pdf.name for pdf in pdfs if not pdf.exists()]
    if missing:
        sys.exit(
            f"{len(missing)} listed PDF(s) not downloaded yet (e.g. {missing[0]}). "
            "Run: python -m scripts.download_data"
        )

    index_dir = PROJECT_ROOT / config["index"]["path"]
    embedder = Embedder.from_config(config["embeddings"])
    store = VectorStore(
        embedder, collection_name=config["index"]["collection"], path=str(index_dir), reset=True
    )
    device = str(embedder.model.device)
    add_title = config["index"]["add_document_title"]
    print(f"Indexing {len(pdfs)} documents on {device} (document titles: {add_title})...")

    start = time.perf_counter()
    reports = []
    for number, pdf in enumerate(pdfs, start=1):
        report = index_document(
            pdf, store, **config["chunking"], batch_size=config["index"]["batch_size"],
            title=titles[pdf.name] if add_title else None,
        )
        reports.append(report)
        print(
            f"  [{number:>2}/{len(pdfs)}] {report.doc_name}: {report.pages_with_text} pages "
            f"-> {report.chunks} chunks ({report.seconds:.0f} s)",
            flush=True,
        )
    seconds = time.perf_counter() - start

    write_manifest(index_dir / "manifest.json", config, reports, seconds, device)
    print(f"\nDone: {store.count()} chunks from {len(reports)} documents "
          f"in {seconds / 60:.1f} min, saved to {index_dir}")


if __name__ == "__main__":
    main()
