from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

if TYPE_CHECKING:
    from litgraph.config import Config
    from litgraph.models.paper import Paper

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """Encodes papers into dense semantic vectors using sentence-transformers."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._model: SentenceTransformer | None = None

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self._config.embedding_model)
            self._model = SentenceTransformer(self._config.embedding_model)
        return self._model

    def embed(self, papers: list[Paper]) -> np.ndarray:
        """Encode papers and return an (N, D) float32 matrix."""
        model = self._load_model()
        texts = [p.text_for_embedding for p in papers]
        batch_size = self._config.embedding_batch_size

        logger.info("Embedding %d papers (batch_size=%d)…", len(texts), batch_size)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        logger.info("Embeddings shape: %s", embeddings.shape)
        return embeddings
