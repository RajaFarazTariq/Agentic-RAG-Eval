"""Store texts with their embeddings in Chroma, and search them by meaning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from src.embeddings import Embedder


@dataclass(frozen=True)
class SearchResult:
    """One search hit."""

    id: str
    text: str
    score: float  # cosine similarity: closer to 1 means closer in meaning
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """A Chroma collection plus the embedder used to fill and search it.

    With `path=None` the data lives in memory only and disappears when the
    program ends. In-memory stores in the same program share one Chroma
    instance, so give each one its own `collection_name`.
    """

    def __init__(
        self,
        embedder: Embedder,
        collection_name: str,
        path: str | None = None,
        reset: bool = False,
    ) -> None:
        """Open (or create) a collection. With `path`, it is saved on disk at that folder.

        `reset=True` deletes the collection first, so a rebuild starts from empty.
        """
        settings = Settings(anonymized_telemetry=False)  # don't send usage data to Chroma
        if path is None:
            client = chromadb.EphemeralClient(settings=settings)
        else:
            client = chromadb.PersistentClient(path=path, settings=settings)

        if reset:
            try:
                client.delete_collection(collection_name)
            except NotFoundError:
                pass  # nothing to delete yet

        self.embedder = embedder
        self.collection = client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},  # compare vectors by angle
            embedding_function=None,  # we always pass our own embeddings
        )

    def count(self) -> int:
        """How many texts are stored."""
        return self.collection.count()

    def add(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        embed_texts: list[str] | None = None,
    ) -> None:
        """Embed the texts and store them. Each text needs a unique id.

        `embed_texts`, if given, is what gets embedded instead of `texts` (for example
        the document title + the text); the stored text stays `texts`.
        """
        if len(ids) != len(texts):
            raise ValueError(f"Got {len(ids)} ids for {len(texts)} texts.")
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError(f"Got {len(metadatas)} metadatas for {len(texts)} texts.")
        if embed_texts is not None and len(embed_texts) != len(texts):
            raise ValueError(f"Got {len(embed_texts)} embed_texts for {len(texts)} texts.")
        if not texts:
            return

        vectors = self.embedder.embed(embed_texts if embed_texts is not None else texts)
        self.collection.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """Return the `top_k` stored texts closest in meaning to the query, best first."""
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}.")
        n_results = min(top_k, self.count())
        if n_results == 0:
            return []

        query_vector = self.embedder.embed([query])
        found = self.collection.query(
            query_embeddings=query_vector,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        # Chroma returns one list per query; we sent a single query, so take [0].
        # With cosine space, distance = 1 - cosine similarity.
        return [
            SearchResult(id=id_, text=text, score=1.0 - distance, metadata=metadata or {})
            for id_, text, metadata, distance in zip(
                found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0]
            )
        ]
