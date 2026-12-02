"""Checks on data/sources.csv, the list of documents the download script fetches."""

from scripts.download_data import read_sources


def test_every_source_has_a_pdf_name_and_a_secure_link():
    sources = read_sources()
    assert sources, "data/sources.csv lists no documents"
    for source in sources:
        assert source["file"].endswith(".pdf")
        assert source["url"].startswith("https://")


def test_file_names_are_unique():
    names = [source["file"] for source in read_sources()]
    assert len(names) == len(set(names))
