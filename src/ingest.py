"""Turn PDFs into searchable chunks: read pages, clean the text, split, index.

Every chunk keeps its document name and page number, so answers can cite them.
Page numbers are PDF page numbers (what a PDF viewer shows), starting at 1.
"""

from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pymupdf

if TYPE_CHECKING:  # only for type hints: keeps the search libraries out of this import
    from src.vector_store import VectorStore


@dataclass(frozen=True)
class Page:
    """The cleaned text of one PDF page."""

    doc_name: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A piece of one page, small enough to search and to show the model."""

    id: str
    doc_name: str
    page: int
    text: str


def clean_text(text: str) -> str:
    """Normalize the text and put single spaces between words.

    NFKC normalization turns typographic ligatures such as 'ﬁ' back into
    plain letters ('fi'), so 'certiﬁcate' matches 'certificate' in search.
    """
    return " ".join(unicodedata.normalize("NFKC", text).split())


def page_text(pdf_page: pymupdf.Page) -> str:
    """The cleaned plain text of one PDF page: what gets chunked and indexed.

    Tables come out as their cells in reading order, usually row by row,
    e.g. "B+ 80 – 84 3.3" (scripts/check_tables.py measures how often).
    """
    return clean_text(pdf_page.get_text())


def load_pdf(path: str | Path) -> list[Page]:
    """Read a PDF and return its pages that contain text. The file name is the doc name."""
    path = Path(path)
    pages = []
    with pymupdf.open(path) as document:
        for number, pdf_page in enumerate(document, start=1):
            text = page_text(pdf_page)
            if text:
                pages.append(Page(doc_name=path.stem, page=number, text=text))
    return pages


def split_page(page: Page, chunk_words: int, overlap_words: int) -> list[Chunk]:
    """Split one page into chunks of `chunk_words` words.

    Each chunk repeats the last `overlap_words` words of the previous one, so a
    sentence cut at a chunk border still appears whole in one of the two chunks.
    Chunks never cross pages, so each one has exactly one page number.
    """
    if chunk_words < 1:
        raise ValueError(f"chunk_words must be at least 1, got {chunk_words}.")
    if not 0 <= overlap_words < chunk_words:
        raise ValueError(
            f"overlap_words must be between 0 and chunk_words - 1, got {overlap_words}."
        )

    words = page.text.split()
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(
            Chunk(
                id=f"{page.doc_name}:p{page.page}:c{len(chunks)}",
                doc_name=page.doc_name,
                page=page.page,
                text=" ".join(words[start:end]),
            )
        )
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def chunk_pages(pages: list[Page], chunk_words: int, overlap_words: int) -> list[Chunk]:
    """Split every page into chunks, in page order."""
    return [chunk for page in pages for chunk in split_page(page, chunk_words, overlap_words)]


def with_title(title: str, text: str) -> str:
    """What gets embedded when document titles are on: the title, a blank line, the text."""
    return f"{title}\n\n{text}"


def index_chunks(
    chunks: list[Chunk],
    store: VectorStore,
    batch_size: int = 64,
    title: str | None = None,
) -> None:
    """Embed the chunks and add them to the vector store in batches, with doc name and page.

    With a `title`, each chunk is embedded as "title + text" so searches that name the
    document or institution can match it; the stored text is still the plain chunk.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        store.add(
            ids=[chunk.id for chunk in batch],
            texts=[chunk.text for chunk in batch],
            metadatas=[{"doc_name": chunk.doc_name, "page": chunk.page} for chunk in batch],
            embed_texts=[with_title(title, chunk.text) for chunk in batch] if title else None,
        )


@dataclass(frozen=True)
class DocumentReport:
    """What indexing one PDF produced."""

    doc_name: str
    pages_with_text: int
    chunks: int
    seconds: float


def index_document(
    path: str | Path,
    store: VectorStore,
    chunk_words: int,
    overlap_words: int,
    batch_size: int = 64,
    title: str | None = None,
) -> DocumentReport:
    """Read, chunk and index one PDF, and report how much it added."""
    start = time.perf_counter()
    pages = load_pdf(path)
    chunks = chunk_pages(pages, chunk_words, overlap_words)
    index_chunks(chunks, store, batch_size, title)
    return DocumentReport(
        doc_name=Path(path).stem,
        pages_with_text=len(pages),
        chunks=len(chunks),
        seconds=time.perf_counter() - start,
    )
