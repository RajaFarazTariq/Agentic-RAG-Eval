"""Demo: answer questions about an HEC policy PDF with vanilla RAG, citing pages.

Run from the repo root, with the model server (Ollama) running:
    python -m scripts.download_data   # once, to get the PDF
    python -m scripts.demo_rag
"""

import sys
import time

from scripts.common import quiet_model_loading, use_utf8_output
from src.baselines import vanilla_rag
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder
from src.ingest import chunk_pages, index_chunks, load_pdf
from src.llm import LLMClient, LLMError
from src.vector_store import VectorStore

PDF_FILE = "hec_undergraduate_education_policy.pdf"
QUESTIONS = [
    "How many credit hours are required for an undergraduate degree?",
    "How many credit hours does an Associate Degree require?",
    "What is the minimum CGPA for the award of an Associate Degree?",
    "What is the hostel fee for students?",  # not in the document: should be refused
]


def main() -> None:
    use_utf8_output()
    quiet_model_loading()
    config = load_config()

    pdf_path = PROJECT_ROOT / config["data"]["raw_dir"] / PDF_FILE
    if not pdf_path.exists():
        sys.exit(f"{pdf_path} not found. Download it first: python -m scripts.download_data")

    print("Reading and indexing the PDF...")
    start = time.perf_counter()
    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages, **config["chunking"])
    store = VectorStore(Embedder.from_config(config["embeddings"]), collection_name="demo-rag")
    index_chunks(chunks, store)
    seconds = time.perf_counter() - start
    print(f"{len(pages)} pages -> {len(chunks)} chunks, ready in {seconds:.0f} s\n")

    llm = LLMClient.from_config(config["llm"])
    top_k = config["retrieval"]["top_k"]
    for question in QUESTIONS:
        try:
            answer = vanilla_rag(question, store, llm, top_k)
        except LLMError as err:
            sys.exit(str(err))

        cited = ", ".join(f"{doc}, p. {page}" for doc, page in answer.citations) or "none"
        retrieved = ", ".join(
            f"p. {hit.metadata['page']} ({hit.score:.2f})" for hit in answer.sources
        )
        print(f"Q: {question}")
        print(f"A: {answer.text}")
        print(f"   cited:     {cited}")
        print(f"   retrieved: {retrieved}")
        print(f"   time:      {answer.llm.seconds:.0f} s\n")


if __name__ == "__main__":
    main()
