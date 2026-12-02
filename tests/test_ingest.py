"""Tests for src/ingest.py. No models are needed."""

import pymupdf
import pytest

from src.config import PROJECT_ROOT, load_config
from src.ingest import (
    Page,
    chunk_pages,
    clean_text,
    index_chunks,
    index_document,
    load_pdf,
    split_page,
)

RAW_DIR = PROJECT_ROOT / load_config()["data"]["raw_dir"]
POLICY_PDF = RAW_DIR / "hec_undergraduate_education_policy.pdf"


def make_page(word_count: int, page: int = 1) -> Page:
    """A page whose words are w0, w1, w2, ... so every word is unique."""
    return Page(doc_name="doc", page=page, text=" ".join(f"w{i}" for i in range(word_count)))


def test_clean_text_fixes_ligatures_and_spacing():
    # ﬁ is the single character 'ﬁ', ﬂ is 'ﬂ'
    assert clean_text("certiﬁcate  of\n\nthe ﬂow ") == "certificate of the flow"


def test_short_page_is_one_chunk():
    chunks = split_page(make_page(50), chunk_words=200, overlap_words=40)
    assert len(chunks) == 1
    assert chunks[0].text == make_page(50).text


def test_long_page_chunks_overlap_and_cover_every_word():
    page = make_page(500)
    chunks = split_page(page, chunk_words=200, overlap_words=40)
    words = [chunk.text.split() for chunk in chunks]

    assert len(chunks) == 3  # starts at words 0, 160 and 320
    assert all(len(w) <= 200 for w in words)
    for previous, following in zip(words, words[1:]):
        assert previous[-40:] == following[:40]  # the overlap
    assert words[0][0] == "w0" and words[-1][-1] == "w499"
    assert {word for w in words for word in w} == set(page.text.split())


def test_chunks_keep_their_page_and_have_unique_ids():
    chunks = chunk_pages([make_page(300, page=1), make_page(300, page=2)], 200, 40)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert all(f":p{chunk.page}:" in chunk.id for chunk in chunks)


def test_empty_page_gives_no_chunks():
    assert split_page(Page(doc_name="doc", page=1, text=""), 200, 40) == []


@pytest.mark.parametrize("chunk_words, overlap_words", [(0, 0), (100, 100), (100, -1)])
def test_bad_chunk_sizes_are_rejected(chunk_words, overlap_words):
    with pytest.raises(ValueError):
        split_page(make_page(10), chunk_words, overlap_words)


def test_load_pdf_numbers_pages_and_skips_blank_ones(tmp_path):
    path = tmp_path / "sample_policy.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "First page about tuition.")
        document.new_page()  # blank page
        document.new_page().insert_text((72, 72), "Third page about credit hours.")
        document.save(path)

    pages = load_pdf(path)
    assert [page.page for page in pages] == [1, 3]
    assert pages[0].doc_name == "sample_policy"
    assert pages[0].text == "First page about tuition."


class FakeStore:
    """Records every batch it is given instead of embedding anything."""

    def __init__(self) -> None:
        self.batches: list[tuple[list[str], list[str], list[dict]]] = []
        self.embedded: list[list[str] | None] = []

    def add(self, ids, texts, metadatas=None, embed_texts=None):
        self.batches.append((ids, texts, metadatas))
        self.embedded.append(embed_texts)


def test_index_chunks_adds_in_batches_with_doc_and_page():
    chunks = chunk_pages([make_page(200, page=1), make_page(200, page=2), make_page(10, page=3)],
                         chunk_words=100, overlap_words=0)  # 2 + 2 + 1 = 5 chunks
    store = FakeStore()
    index_chunks(chunks, store, batch_size=2)

    assert [len(ids) for ids, _, _ in store.batches] == [2, 2, 1]
    all_ids = [chunk_id for ids, _, _ in store.batches for chunk_id in ids]
    assert all_ids == [chunk.id for chunk in chunks]  # nothing lost or repeated
    assert store.batches[2][2] == [{"doc_name": "doc", "page": 3}]


def test_title_is_embedded_but_the_stored_text_stays_plain():
    chunks = chunk_pages([make_page(5)], chunk_words=200, overlap_words=0)
    store = FakeStore()
    index_chunks(chunks, store, title="UET Lahore Semester Regulations")

    stored_texts = store.batches[0][1]
    assert stored_texts == ["w0 w1 w2 w3 w4"]
    assert store.embedded[0] == ["UET Lahore Semester Regulations\n\nw0 w1 w2 w3 w4"]


def test_without_a_title_the_text_itself_is_embedded():
    store = FakeStore()
    index_chunks(chunk_pages([make_page(5)], 200, 0), store)
    assert store.embedded == [None]


def test_index_chunks_rejects_a_bad_batch_size():
    with pytest.raises(ValueError):
        index_chunks([], FakeStore(), batch_size=0)


def test_index_document_reports_what_it_added(tmp_path):
    path = tmp_path / "small_policy.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Students must attend at least 75% of classes.")
        document.save(path)

    store = FakeStore()
    report = index_document(path, store, chunk_words=200, overlap_words=40)

    assert (report.doc_name, report.pages_with_text, report.chunks) == ("small_policy", 1, 1)
    assert report.seconds >= 0
    assert store.batches[0][1] == ["Students must attend at least 75% of classes."]


def test_downloaded_policy_pdf_reads_cleanly():
    if not POLICY_PDF.exists():
        pytest.skip("PDF not downloaded (python -m scripts.download_data)")
    pages = load_pdf(POLICY_PDF)
    text = " ".join(page.text for page in pages)
    assert len(pages) >= 15
    assert "120-144 credit hours" in text
    assert "ﬁ" not in text  # no ligatures left
