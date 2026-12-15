"""Checks on data/sources.csv and on the PDFs the download script fetched."""

import pytest
import requests

from scripts.download_data import download_source, read_sources
from src.config import PROJECT_ROOT, load_config
from src.ingest import load_pdf

RAW_DIR = PROJECT_ROOT / load_config()["data"]["raw_dir"]
MIN_WORDS = 200  # fewer than this means a scan or an image-only file

PDF = b"%PDF-1.7 the very file the questions were written from"
SOURCE = {"file": "catalog.pdf", "title": "A catalog", "url": "https://uni.edu/catalog.pdf",
          "archive_url": "https://web.archive.org/web/2026id_/https://uni.edu/catalog.pdf"}


class FakeResponse:
    def __init__(self, content, status=200):
        self.content, self.status = content, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} Not Found")


WEB_PAGE = FakeResponse(b"<html>the new online catalog</html>")  # what a moved PDF's link now gives


def fake_web(monkeypatch, pages):
    """Answer the download script's requests from `pages` (link -> response); return the links asked for."""
    asked = []

    def get(url, **kwargs):
        asked.append(url)
        return pages[url]

    monkeypatch.setattr("scripts.download_data.requests.get", get)
    return asked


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


def test_archived_copies_are_secure_links_to_the_listed_file():
    archived = [source for source in read_sources() if source["archive_url"]]
    assert "habib_university_course_catalog_academic_policies.pdf" in {source["file"] for source in archived}
    for source in archived:
        # "id_" asks the Internet Archive for the file exactly as saved, without its page around it
        assert source["archive_url"].startswith("https://web.archive.org/web/")
        assert "id_/" in source["archive_url"] and source["archive_url"].endswith(source["url"])


def test_the_official_link_comes_first(monkeypatch, tmp_path):
    asked = fake_web(monkeypatch, {SOURCE["url"]: FakeResponse(PDF)})
    assert download_source(SOURCE, tmp_path / "catalog.pdf") == (len(PDF), False)
    assert asked == [SOURCE["url"]]


def test_the_archived_copy_is_used_when_the_official_link_gives_no_pdf(monkeypatch, tmp_path):
    asked = fake_web(monkeypatch, {SOURCE["url"]: WEB_PAGE, SOURCE["archive_url"]: FakeResponse(PDF)})
    destination = tmp_path / "catalog.pdf"
    assert download_source(SOURCE, destination) == (len(PDF), True)
    assert destination.read_bytes() == PDF
    assert asked == [SOURCE["url"], SOURCE["archive_url"]]


def test_a_failed_download_saves_nothing_and_says_why(monkeypatch, tmp_path):
    fake_web(monkeypatch, {SOURCE["url"]: FakeResponse(b"", 404), SOURCE["archive_url"]: WEB_PAGE})
    with pytest.raises(ValueError, match="404 Not Found The archived copy failed too: .* did not return a PDF"):
        download_source(SOURCE, tmp_path / "catalog.pdf")
    fake_web(monkeypatch, {SOURCE["url"]: WEB_PAGE})
    with pytest.raises(ValueError, match="did not return a PDF"):
        download_source({**SOURCE, "archive_url": ""}, tmp_path / "catalog.pdf")
    assert list(tmp_path.iterdir()) == []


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
