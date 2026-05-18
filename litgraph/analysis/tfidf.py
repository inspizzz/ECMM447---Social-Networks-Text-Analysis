from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import spmatrix

if TYPE_CHECKING:
    from litgraph.config import Config
    from litgraph.models.paper import Paper

logger = logging.getLogger(__name__)


class TFIDFAnalyser:
    """Computes TF-IDF representations of paper abstracts."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._vectorizer = TfidfVectorizer(
            max_features=config.tfidf_max_features,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._matrix: spmatrix | None = None
        self._feature_names: list[str] = []

    def fit(self, papers: list[Paper]) -> None:
        """Fit the TF-IDF model on paper abstracts."""
        texts = [p.abstract for p in papers]
        self._matrix = self._vectorizer.fit_transform(texts)
        self._feature_names = self._vectorizer.get_feature_names_out().tolist()
        logger.info(
            "TF-IDF matrix: %d documents × %d features",
            self._matrix.shape[0],
            self._matrix.shape[1],
        )

    def top_terms(self, n: int | None = None) -> list[tuple[str, float]]:
        """Return the top-n terms by mean TF-IDF score across the corpus."""
        if self._matrix is None:
            raise RuntimeError("Call fit() first.")
        n = n or self._config.tfidf_top_n
        import numpy as np

        mean_scores = np.asarray(self._matrix.mean(axis=0)).flatten()
        top_idx = mean_scores.argsort()[::-1][:n]
        return [(self._feature_names[i], float(mean_scores[i])) for i in top_idx]

    def get_matrix(self) -> spmatrix:
        """Return the fitted TF-IDF sparse matrix."""
        if self._matrix is None:
            raise RuntimeError("Call fit() first.")
        return self._matrix
