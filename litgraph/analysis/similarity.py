from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse

if TYPE_CHECKING:
    from litgraph.config import Config

logger = logging.getLogger(__name__)

# Process cosine similarity in chunks to limit memory usage
_CHUNK_SIZE = 500


class SimilarityGraphBuilder:
    """Builds a sparse similarity matrix from embedding vectors."""

    def __init__(self, config: Config) -> None:
        self._threshold = config.similarity_threshold

    def build(self, embeddings: np.ndarray) -> sparse.csr_matrix:
        """Return a sparse (N, N) matrix containing only similarities ≥ threshold.

        Diagonal entries are zeroed out (no self-loops).
        """
        n = embeddings.shape[0]
        logger.info(
            "Computing cosine similarity for %d papers (threshold=%.2f)…",
            n, self._threshold,
        )

        all_rows, all_cols, all_data = [], [], []

        for start in range(0, n, _CHUNK_SIZE):
            end = min(start + _CHUNK_SIZE, n)
            sim_chunk = cosine_similarity(embeddings[start:end], embeddings)

            # Zero the diagonal (no self-loops)
            for k, global_i in enumerate(range(start, end)):
                if global_i < sim_chunk.shape[1]:
                    sim_chunk[k, global_i] = 0.0

            # Vectorised threshold: single numpy call replaces the Python loop
            local_rows, col_idx = np.where(sim_chunk >= self._threshold)
            global_rows = local_rows.astype(np.int64) + start

            all_rows.append(global_rows)
            all_cols.append(col_idx)
            all_data.append(sim_chunk[local_rows, col_idx])

        row_arr = np.concatenate(all_rows) if all_rows else np.array([], dtype=np.int64)
        col_arr = np.concatenate(all_cols) if all_cols else np.array([], dtype=np.int64)
        data_arr = np.concatenate(all_data) if all_data else np.array([], dtype=np.float64)

        sim_matrix = sparse.csr_matrix((data_arr, (row_arr, col_arr)), shape=(n, n))
        n_edges = sim_matrix.nnz // 2  # symmetric, so halve
        logger.info("Similarity graph: %d nodes, %d edges", n, n_edges)
        return sim_matrix
