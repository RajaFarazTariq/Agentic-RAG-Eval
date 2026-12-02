"""Tests for scripts/build_index.py: the manifest. Indexing is covered by the ingest tests."""

import json

from scripts.build_index import LIBRARIES, write_manifest
from src.ingest import DocumentReport

CONFIG = {
    "embeddings": {"model_name": "BAAI/bge-m3", "revision": "abc123"},
    "chunking": {"chunk_words": 200, "overlap_words": 40},
    "index": {"path": "data/index", "add_document_title": True},
}


def test_manifest_records_settings_and_counts(tmp_path):
    reports = [
        DocumentReport(doc_name="policy_a", pages_with_text=10, chunks=25, seconds=4.2),
        DocumentReport(doc_name="policy_b", pages_with_text=3, chunks=7, seconds=1.1),
    ]
    path = tmp_path / "manifest.json"
    write_manifest(path, CONFIG, reports, seconds=5.6, device="cpu")

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["embeddings"]["revision"] == "abc123"
    assert manifest["chunking"] == {"chunk_words": 200, "overlap_words": 40}
    assert manifest["index"]["add_document_title"] is True
    assert manifest["documents"][0] == {"file": "policy_a.pdf", "pages_with_text": 10, "chunks": 25}
    assert manifest["total_chunks"] == 32
    assert manifest["device"] == "cpu"
    assert manifest["build_seconds"] == 6
    assert manifest["built_at"]  # a timestamp is recorded
    assert set(manifest["libraries"]) == set(LIBRARIES)
    assert all(manifest["libraries"].values())  # every version is filled in
