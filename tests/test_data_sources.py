"""Checks on data/sources.csv and on the PDFs the download script fetched."""

import pytest

from scripts.download_data import read_sources
from src.config import PROJECT_ROOT, load_config
from src.ingest import load_pdf

RAW_DIR = PROJECT_ROOT / load_config()["data"]["raw_dir"]
MIN_WORDS = 200  # fewer than this means a scan or an image-only file


def downloaded_pdfs():
    files = sorted(RAW_DIR.glob("*.pdf"))
    if not files:
        pytest.skip("no PDFs downloaded yet (python -m scripts.download_data)")
    return files


def test_every_source_has_a_pdf_name_and_a_secure_link():
    sources = read_sources()
    assert sources, "data/sources.csv lists no documents"
    for source in sources:
        assert source["file"].endswith(".pdf")
        assert source["url"].startswith("https://")


def test_every_source_has_a_title():
    untitled = [source["file"] for source in read_sources() if not source.get("title", "").strip()]
    assert not untitled, f"missing titles: {untitled}"


def test_file_names_are_unique():
    names = [source["file"] for source in read_sources()]
    assert len(names) == len(set(names))


def test_downloaded_files_match_the_list():
    on_disk = {path.name for path in downloaded_pdfs()}
    listed = {source["file"] for source in read_sources()}
    assert not listed - on_disk, f"listed but not downloaded: {sorted(listed - on_disk)}"
    assert not on_disk - listed, f"downloaded but not listed: {sorted(on_disk - listed)}"


def test_every_downloaded_pdf_has_real_text():
    too_little = [
        path.name
        for path in downloaded_pdfs()
        if sum(len(page.text.split()) for page in load_pdf(path)) < MIN_WORDS
    ]
    assert not too_little, f"almost no extractable text (scans?): {too_little}"
