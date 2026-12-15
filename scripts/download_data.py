"""Download the source documents listed in data/sources.csv into data/raw/.

Run from the repo root:
    python -m scripts.download_data

Files that are already downloaded are skipped. Each download is checked to be a
real PDF before it is saved.

A publisher may move or remove a file after the questions were written from it. For
such a file, data/sources.csv also gives `archive_url`: a saved copy of the very same
file in the Internet Archive, downloaded when the official link gives no PDF.
"""

import csv
import sys
from pathlib import Path

import requests

from src.config import PROJECT_ROOT, load_config

SOURCES_CSV = PROJECT_ROOT / "data" / "sources.csv"
HEADERS = {"User-Agent": "Mozilla/5.0"}  # some government sites refuse unknown clients
TIMEOUT_SECONDS = 120


def read_sources(path: Path = SOURCES_CSV) -> list[dict[str, str]]:
    """Read the list of documents: one row per file, with columns `file`, `title`, `url` and `archive_url`."""
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def document_titles(path: Path = SOURCES_CSV) -> dict[str, str]:
    """Each document's title, by doc name (the file name without ".pdf")."""
    return {Path(source["file"]).stem: source["title"] for source in read_sources(path)}


def download_pdf(url: str, destination: Path) -> int:
    """Download one PDF to `destination` and return its size in bytes.

    The file is written under a temporary name first, so a failed download
    never leaves a broken PDF behind.
    """
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF-"):
        raise ValueError(f"{url} did not return a PDF file.")

    partial = destination.with_suffix(".part")
    partial.write_bytes(response.content)
    partial.replace(destination)
    return len(response.content)


def download_source(source: dict[str, str], destination: Path) -> tuple[int, bool]:
    """Download one listed document. Returns its size in bytes and whether the archived copy was used.

    The official link comes first; the archived copy is tried only if that gives no PDF.
    """
    try:
        return download_pdf(source["url"], destination), False
    except (requests.RequestException, ValueError) as official_error:
        archive_url = (source.get("archive_url") or "").strip()
        if not archive_url:
            raise
        try:
            return download_pdf(archive_url, destination), True
        except (requests.RequestException, ValueError) as archive_error:
            raise ValueError(f"{official_error} The archived copy failed too: {archive_error}") from archive_error


def main() -> None:
    raw_dir = PROJECT_ROOT / load_config()["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for source in read_sources():
        destination = raw_dir / source["file"]
        if destination.exists():
            print(f"already here  {source['file']}")
            continue
        try:
            size, archived = download_source(source, destination)
        except (requests.RequestException, ValueError) as err:
            failures += 1
            print(f"FAILED        {source['file']}: {err}")
            continue
        where = ", the archived copy: the official link gives no PDF" if archived else ""
        print(f"downloaded    {source['file']} ({size / 1_048_576:.1f} MB{where})")

    if failures:
        sys.exit(f"{failures} download(s) failed.")


if __name__ == "__main__":
    main()
