"""Re-order search results with a cross-encoder (system 3: vanilla RAG + reranker).

The first search compares the question's vector with each chunk's vector: fast, but the
question and the chunk are each summarised on their own. A cross-encoder reads the question
and one chunk together and scores how well the chunk answers it. That is more careful but
much slower, so it only re-orders the first search's best candidates.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Protocol

from src.ingest import with_title
from src.search_result import SearchResult


class PairScorer(Protocol):
    """Anything that scores (question, text) pairs: the cross-encoder, or a fake in tests."""

    def predict(self, inputs: Sequence[tuple[str, str]], *, batch_size: int,
                show_progress_bar: bool) -> Sequence[float]:
        """A relevance score for each (question, passage) pair, as a CrossEncoder gives."""


class Reranker:
    """Scores each (question, chunk) pair and keeps the best chunks, best first."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 8,
        max_length: int = 512,
        fp16_on_gpu: bool = True,
        titles: dict[str, str] | None = None,
        scorer: PairScorer | None = None,
    ) -> None:
        """`titles` maps doc names to document titles: the cross-encoder then reads
        "title + chunk", as the search index embeds it, so a question that names a
        university can match its chunks. `scorer` replaces the model (for tests).
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.titles = titles or {}
        if scorer is None:
            import torch  # heavy libraries: only when a real model is loaded
            from sentence_transformers import CrossEncoder

            os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")  # see src/embeddings.py
            on_gpu = (device or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cuda")
            model_kwargs = {"dtype": torch.float16} if on_gpu and fp16_on_gpu else {}
            scorer = CrossEncoder(model_name, revision=revision, device=device,
                                  max_length=max_length, model_kwargs=model_kwargs)
        self.scorer = scorer

    @classmethod
    def from_config(cls, settings: dict[str, Any], titles: dict[str, str] | None = None) -> Reranker:
        """Build a reranker from the `reranker` section of the config."""
        return cls(**settings, titles=titles)

    def pair_text(self, result: SearchResult) -> str:
        """The text the cross-encoder reads for one chunk: with its document title, if known."""
        title = self.titles.get(result.metadata.get("doc_name", ""))
        return with_title(title, result.text) if title else result.text

    def rerank(self, query: str, results: list[SearchResult], top_n: int) -> list[SearchResult]:
        """The `top_n` results that best answer the query, best first.

        Each kept result gets the cross-encoder's score; its place in the first search is
        kept in its metadata as "search_rank" (1 = the search's best).
        """
        if top_n < 1:
            raise ValueError(f"top_n must be at least 1, got {top_n}.")
        if not results:
            return []
        scores = self.scorer.predict([(query, self.pair_text(r)) for r in results],
                                     batch_size=self.batch_size, show_progress_bar=False)
        # Best score first; a tie keeps the search's order.
        order = sorted(range(len(results)), key=lambda i: (-float(scores[i]), i))
        return [replace(results[i], score=float(scores[i]),
                        metadata={**results[i].metadata, "search_rank": i + 1})
                for i in order[:top_n]]
