"""Tests for scripts/check_tables.py, on small PDFs with drawn tables."""

import subprocess
import sys

import pymupdf

from scripts.check_tables import (
    check_document,
    check_documents,
    row_cells,
    row_kept,
    summarize,
)
from src.config import PROJECT_ROOT

GRADES = [["Grade", "Point"], ["A", "4.0"], ["B+", "3.3"], ["C", "2.0"]]


def add_table_page(document: pymupdf.Document, rows: list[list[str]], by_column: bool = False):
    """Draw a ruled table; the text is written row by row, or column by column."""
    page = document.new_page()
    x0, y0, width, height = 72, 100, 120, 24
    for r in range(len(rows) + 1):
        page.draw_line((x0, y0 + r * height), (x0 + len(rows[0]) * width, y0 + r * height))
    for c in range(len(rows[0]) + 1):
        page.draw_line((x0 + c * width, y0), (x0 + c * width, y0 + len(rows) * height))
    cells = [(r, c) for r in range(len(rows)) for c in range(len(rows[0]))]
    if by_column:
        cells.sort(key=lambda cell: (cell[1], cell[0]))
    for r, c in cells:
        page.insert_text((x0 + c * width + 6, y0 + r * height + 16), rows[r][c])


def make_pdf(path, *pages: tuple[list[list[str]], bool]):
    with pymupdf.open() as document:
        for rows, by_column in pages:
            add_table_page(document, rows, by_column)
        document.new_page().insert_text((72, 72), "A page with no table.")
        document.save(path)
    return path


# rows and cells -----------------------------------------------------------------

def test_row_cells_drop_empty_cells_and_merged_cell_copies():
    assert row_cells(["B+", "B+", None, "", " 80 – 84 ", "3.3", "3.3"]) == ["B+", "80 – 84", "3.3"]


def test_row_cells_are_cleaned_like_the_page_text():
    assert row_cells(["Certiﬁcate\nfee", "Rs.  500"]) == ["Certificate fee", "Rs. 500"]


def test_a_row_is_kept_only_when_its_cells_are_side_by_side_in_order():
    text = "Grading scheme B+ 80 – 84 3.3 Very Good work"
    assert row_kept(["B+", "80 – 84", "3.3"], text)
    assert not row_kept(["3.3", "B+"], text)  # wrong order
    assert not row_kept(["B+", "3.3"], text)  # something in between


# whole documents ----------------------------------------------------------------

def test_rows_read_in_order_are_kept_and_rows_read_by_column_are_not(tmp_path):
    path = make_pdf(tmp_path / "grades.pdf", (GRADES, False), (GRADES, True))
    result = check_document(path)

    assert (result.doc_name, result.pages) == ("grades", 3)
    assert [(t.page, t.linked_rows, t.kept_rows) for t in result.tables] == [(1, 4, 4), (2, 4, 0)]
    assert result.tables[0].not_kept == []
    assert result.tables[1].not_kept[:2] == ["Grade | Point", "A | 4.0"]


def test_a_grid_with_one_linked_row_is_not_counted_as_a_table(tmp_path):
    path = make_pdf(tmp_path / "note.pdf", ([["Note", ""], ["A", "4.0"]], False))
    assert check_document(path).tables == []


def test_workers_give_the_same_results_in_the_same_order(tmp_path):
    paths = [make_pdf(tmp_path / "first.pdf", (GRADES, False)),
             make_pdf(tmp_path / "second.pdf", (GRADES, True))]
    assert check_documents(paths, workers=2) == check_documents(paths, workers=1)


def test_summary_counts_tables_rows_and_pages(tmp_path):
    results = check_documents([make_pdf(tmp_path / "grades.pdf", (GRADES, False), (GRADES, True))])
    assert summarize(results) == {
        "documents": 1, "documents_with_tables": 1, "pages": 3, "table_pages": 2, "tables": 2,
        "linked_rows": 8, "kept_rows": 4, "tables_fully_kept": 1, "tables_none_kept": 1,
    }


def test_missing_pdfs_are_reported_before_any_work(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.check_tables", "--limit", "1",
         "--set", f"data.raw_dir={tmp_path.as_posix()}"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1 and "not downloaded yet" in result.stderr
