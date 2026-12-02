"""Tests for src/embeddings.py and src/vector_store.py.

They load BGE-M3, so they are marked `integration` (slower).
"""

import threading
import uuid

import numpy as np
import pytest

from src.config import PROJECT_ROOT
from src.embeddings import Embedder
from src.ingest import chunk_pages, index_chunks, load_pdf
from src.vector_store import VectorStore

pytestmark = pytest.mark.integration

TEXTS = [
    "The tuition cost for the master's program is PKR 150,000 per semester.",
    "Students must attend at least 75% of classes to sit the final exam.",
    "The library is open from 8 am to 10 pm on weekdays.",
]
IDS = ["fee", "attendance", "library"]


@pytest.fixture(scope="module")
def embedder(config) -> Embedder:
    return Embedder.from_config(config["embeddings"])


def new_store(embedder: Embedder) -> VectorStore:
    """An empty in-memory store with a unique name, so tests don't share data."""
    return VectorStore(embedder, collection_name=f"test-{uuid.uuid4().hex}")


@pytest.fixture
def store(embedder) -> VectorStore:
    store = new_store(embedder)
    store.add(ids=IDS, texts=TEXTS, metadatas=[{"topic": topic} for topic in IDS])
    return store


def test_loading_starts_no_background_download(embedder):
    # transformers can start a thread that downloads a converted copy of the weights;
    # src/embeddings.py switches it off (we never use that copy).
    running = [thread.name for thread in threading.enumerate()]
    assert "Thread-auto_conversion" not in running


def test_vectors_have_the_right_shape_and_length_one(embedder):
    vectors = embedder.embed(TEXTS)
    assert vectors.shape == (len(TEXTS), embedder.dimension)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_same_text_gives_the_same_vector(embedder):
    assert np.allclose(embedder.embed(TEXTS), embedder.embed(TEXTS), atol=1e-5)


def test_embedding_nothing_returns_an_empty_array(embedder):
    assert embedder.embed([]).shape == (0, embedder.dimension)


def test_search_matches_meaning_not_words(store):
    best = store.search("MS fee", top_k=1)[0]
    assert best.id == "fee"
    assert best.metadata == {"topic": "fee"}


def test_results_are_best_first_with_valid_scores(store):
    results = store.search("When can I use the library?", top_k=3)
    scores = [hit.score for hit in results]
    assert results[0].id == "library"
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= score <= 1.0001 for score in scores)


def test_top_k_larger_than_the_store_returns_everything(store):
    assert len(store.search("anything", top_k=10)) == len(TEXTS)


def test_empty_store_returns_no_results(embedder):
    assert new_store(embedder).search("MS fee", top_k=3) == []


def test_real_policy_search_finds_the_page_with_the_answer(embedder, config):
    pdf = PROJECT_ROOT / config["data"]["raw_dir"] / "hec_undergraduate_education_policy.pdf"
    if not pdf.exists():
        pytest.skip("PDF not downloaded (python -m scripts.download_data)")
    store = new_store(embedder)
    index_chunks(chunk_pages(load_pdf(pdf), **config["chunking"]), store)

    # Page 10 states the 120-144 credit hour range. This checks the pipeline end to end
    # (pages, chunks, embeddings, search), so it uses a clearly worded question.
    # Retrieval quality on vaguer wording is measured by the evaluation, not here.
    best = store.search("What is the credit hour range for a BS degree?", top_k=1)[0]
    assert best.metadata["page"] == 10
    assert "120-144 credit hours" in best.text


def test_saved_index_survives_reopening_and_reset_empties_it(embedder, tmp_path):
    path = str(tmp_path / "index")
    VectorStore(embedder, collection_name="docs", path=path).add(ids=IDS, texts=TEXTS)

    reopened = VectorStore(embedder, collection_name="docs", path=path)
    assert reopened.count() == len(TEXTS)
    assert reopened.search("MS fee", top_k=1)[0].id == "fee"

    assert VectorStore(embedder, collection_name="docs", path=path, reset=True).count() == 0


def test_embed_texts_change_the_vector_but_not_the_stored_text(embedder):
    store = new_store(embedder)
    store.add(ids=["t"], texts=["plain text"], embed_texts=["Some Title\n\nplain text"])
    hit = store.search("plain text", top_k=1)[0]
    assert hit.text == "plain text"
    with pytest.raises(ValueError):
        store.add(ids=["u"], texts=["a"], embed_texts=["a", "b"])


def test_bad_inputs_are_rejected(embedder):
    store = new_store(embedder)
    with pytest.raises(ValueError):
        store.add(ids=["only-one-id"], texts=TEXTS)
    with pytest.raises(ValueError):
        store.search("MS fee", top_k=0)
