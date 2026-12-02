"""Turn text into embeddings: lists of numbers that capture meaning (BGE-M3).

Texts with similar meanings get similar vectors, even when they share no words.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Wraps one embedding model and turns lists of texts into vectors."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        # When transformers loads a .bin weights file, it starts a background download of a
        # converted .safetensors copy "for next time". We never use that copy (the revision is
        # pinned), and an unfinished download can crash Python at exit. This switch turns it off.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        # device=None lets the library pick the GPU if there is one, otherwise the CPU.
        self.model = SentenceTransformer(model_name, revision=revision, device=device)

    @classmethod
    def from_config(cls, settings: dict[str, Any]) -> Embedder:
        """Build an embedder from the `embeddings` section of the config."""
        return cls(**settings)

    @property
    def dimension(self) -> int:
        """How many numbers are in each vector (1024 for BGE-M3)."""
        return self.model.get_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one vector per text, as an array of shape (len(texts), dimension).

        Vectors are scaled to length 1 ("normalized"), so the cosine similarity
        of two vectors is simply their dot product.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
