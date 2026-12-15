"""Check how well the plain-text reader keeps table rows together.

PyMuPDF's table finder locates the tables on every page. For each table row that
links two or more cells, the check asks: does the page text that gets indexed
(src.ingest.page_text) hold those cells side by side, in order? If it does, a chunk
keeps the row's facts together, e.g. "B+ 80 – 84 3.3".

Run from the repo root, after python -m scripts.download_data:
    python -m scripts.check_tables
    python -m scripts.check_tables --limit 2 --workers 1   # a quick look at two documents
    python -m scripts.check_tables --json tables.json      # also save every table's result

Finding tables is slow: about 13 minutes for all 42 documents with 3 workers on an
older laptop CPU. The index build does not use it; only this check does.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool
from pathlib import Path

import pymupdf

from scripts.common import use_utf8_output
from scripts.download_data import read_sources
from src.config import PROJECT_ROOT, load_config
from src.ingest import clean_text, page_text

MIN_LINKED_ROWS = 2  # fewer linked rows than this is a box or a layout grid, not a table
EXAMPLES = 3  # rows not kept, saved per table so they can be checked by hand


@dataclass(frozen=True)
class TableReport:
    """One table the finder detected, and how many of its rows the page text keeps."""

    doc_name: str
    page: int
    rows: int
    cols: int
    linked_rows: int  # rows with two or more distinct cells
    kept_rows: int  # of those, rows found side by side, in order, in the page text
    not_kept: list[str] = field(default_factory=list)  # examples, cells joined by " | "


@dataclass(frozen=True)
class DocumentResult:
    """The tables found in one document, with its number of pages."""
    doc_name: str
    pages: int
    tables: list[TableReport]


def row_cells(row: list[str | None]) -> list[str]:
    """The non-empty cells of a table row, cleaned like the page text.

    A cell that spans several columns comes back once per column; those copies are
    dropped, so "B+ | B+ | 3.3" counts as the two cells "B+" and "3.3".
    """
    cells: list[str] = []
    for cell in row:
        text = clean_text(cell or "")
        if text and (not cells or cells[-1] != text):
            cells.append(text)
    return cells


def row_kept(cells: list[str], text: str) -> bool:
    """True if the cells appear one after another, in order, in the page text."""
    return " ".join(cells) in text


def check_page(pdf_page: pymupdf.Page, doc_name: str, page: int) -> list[TableReport]:
    """Find the tables on one page and check each linked row against the page text."""
    text = page_text(pdf_page)
    reports = []
    for table in pdf_page.find_tables().tables:
        linked = [cells for cells in map(row_cells, table.extract()) if len(cells) >= 2]
        if len(linked) < MIN_LINKED_ROWS:
            continue
        missed = [cells for cells in linked if not row_kept(cells, text)]
        reports.append(TableReport(
            doc_name=doc_name, page=page, rows=table.row_count, cols=table.col_count,
            linked_rows=len(linked), kept_rows=len(linked) - len(missed),
            not_kept=[" | ".join(cells)[:200] for cells in missed[:EXAMPLES]],
        ))
    return reports


def check_document(path: str | Path) -> DocumentResult:
    """Check every page of one PDF."""
    path = Path(path)
    tables: list[TableReport] = []
    with pymupdf.open(path) as document:
        for number, pdf_page in enumerate(document, start=1):
            tables += check_page(pdf_page, path.stem, number)
        pages = document.page_count
    return DocumentResult(doc_name=path.stem, pages=pages, tables=tables)


def check_documents(paths: list[Path], workers: int = 1, progress: bool = False):
    """Check the PDFs in order, using `workers` processes (finding tables is slow)."""
    def report(number: int, result: DocumentResult) -> DocumentResult:
        if progress:
            print(f"[{number:2}/{len(paths)}] {result.doc_name}: {len(result.tables)} tables, "
                  f"{result.pages} pages", flush=True)
        return result

    if workers <= 1:
        return [report(n, check_document(p)) for n, p in enumerate(paths, start=1)]
    with Pool(min(workers, len(paths))) as pool:
        return [report(n, r) for n, r in enumerate(pool.imap(check_document, paths), start=1)]


def summarize(results: list[DocumentResult]) -> dict:
    """Totals over all documents."""
    tables = [t for r in results for t in r.tables]
    linked = sum(t.linked_rows for t in tables)
    kept = sum(t.kept_rows for t in tables)
    return {
        "documents": len(results),
        "documents_with_tables": sum(1 for r in results if r.tables),
        "pages": sum(r.pages for r in results),
        "table_pages": len({(t.doc_name, t.page) for t in tables}),
        "tables": len(tables),
        "linked_rows": linked,
        "kept_rows": kept,
        "tables_fully_kept": sum(1 for t in tables if t.kept_rows == t.linked_rows),
        "tables_none_kept": sum(1 for t in tables if t.kept_rows == 0),
    }


def percent(part: int, whole: int) -> str:
    """A share as a whole percentage, e.g. "84%"; "-" when the whole is 0."""
    return f"{part / whole:.0%}" if whole else "-"


def print_summary(results: list[DocumentResult], seconds: float, worst: int = 5) -> None:
    """Print the rows kept per document, the worst-read tables and the totals."""
    s = summarize(results)
    print("\nPer document (tables, rows kept / linked rows):")
    for r in results:
        if r.tables:
            linked = sum(t.linked_rows for t in r.tables)
            kept = sum(t.kept_rows for t in r.tables)
            print(f"  {r.doc_name[:50]:50} {len(r.tables):4} {kept:5}/{linked:<5} {percent(kept, linked):>4}")

    tables = sorted((t for r in results for t in r.tables),
                    key=lambda t: t.kept_rows - t.linked_rows)
    print("\nTables with the most rows not kept (check these by hand):")
    for t in tables[:worst]:
        if t.kept_rows == t.linked_rows:
            break
        print(f"- {t.doc_name} p. {t.page}: {t.kept_rows}/{t.linked_rows} rows kept")
        for row in t.not_kept[:2]:
            print(f"    not kept: {row[:150]}")

    print(f"\nDocuments: {s['documents']}, pages: {s['pages']:,} ({seconds / 60:.1f} min)")
    print(f"Tables: {s['tables']} on {s['table_pages']} pages "
          f"({percent(s['table_pages'], s['pages'])} of pages), "
          f"in {s['documents_with_tables']} of {s['documents']} documents")
    print(f"Table rows linking two or more cells: {s['linked_rows']:,}")
    print(f"  kept side by side, in order, in the page text: {s['kept_rows']:,} "
          f"({percent(s['kept_rows'], s['linked_rows'])})")
    print(f"Tables with every row kept: {s['tables_fully_kept']}; "
          f"with no row kept: {s['tables_none_kept']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check how the text reader keeps table rows.")
    parser.add_argument("--limit", type=int, help="check only the first N documents")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="processes to use (default: CPU threads minus one)")
    parser.add_argument("--json", type=Path, help="save the summary and every table's result here")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="change a setting, e.g. --set data.raw_dir=data/raw (repeatable)",
    )
    args = parser.parse_args()

    use_utf8_output()
    config = load_config(overrides=args.set)
    raw_dir = PROJECT_ROOT / config["data"]["raw_dir"]
    pdfs = [raw_dir / source["file"] for source in read_sources()[: args.limit]]
    missing = [pdf.name for pdf in pdfs if not pdf.exists()]
    if missing:
        sys.exit(f"{len(missing)} listed PDF(s) not downloaded yet (e.g. {missing[0]}). "
                 "Run: python -m scripts.download_data")

    print(f"Finding tables in {len(pdfs)} documents with {args.workers} worker(s)...")
    start = time.perf_counter()
    results = check_documents(pdfs, workers=args.workers, progress=True)
    seconds = time.perf_counter() - start
    print_summary(results, seconds)

    if args.json:
        args.json.write_text(json.dumps(
            {"summary": summarize(results), "pymupdf": pymupdf.__version__,
             "seconds": round(seconds), "documents": [asdict(r) for r in results]},
            indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Saved: {args.json}")


if __name__ == "__main__":
    main()
