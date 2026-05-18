from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import umap
import hdbscan

if TYPE_CHECKING:
    from litgraph.config import Config

logger = logging.getLogger(__name__)


@dataclass
class TopicResult:
    """Holds the output of topic discovery."""
    labels: np.ndarray           # cluster label per paper (-1 = noise)
    probabilities: np.ndarray    # HDBSCAN membership probability
    coords_2d: np.ndarray       # UMAP 2-D projection (N, 2)
    n_topics: int


class TopicDiscoverer:
    """Discovers research topics via UMAP dimensionality reduction + HDBSCAN clustering."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def fit(self, embeddings: np.ndarray) -> TopicResult:
        cfg = self._config

        # 1. Reduce to an intermediate space for clustering
        logger.info("UMAP reduction → %dD for clustering…", cfg.umap_n_components_cluster)
        reducer_cluster = umap.UMAP(
            n_components=cfg.umap_n_components_cluster,
            n_neighbors=cfg.umap_n_neighbors,
            min_dist=cfg.umap_min_dist,
            metric="cosine",
            random_state=42,
        )
        reduced = reducer_cluster.fit_transform(embeddings)

        # 2. HDBSCAN clustering on the reduced space
        logger.info(
            "HDBSCAN clustering (min_cluster_size=%d, min_samples=%d)…",
            cfg.hdbscan_min_cluster_size,
            cfg.hdbscan_min_samples,
        )
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=cfg.hdbscan_min_cluster_size,
            min_samples=cfg.hdbscan_min_samples,
            metric="euclidean",
        )
        clusterer.fit(reduced)
        labels = clusterer.labels_
        probabilities = clusterer.probabilities_

        n_topics = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        logger.info("Found %d topics (%d noise points).", n_topics, n_noise)

        # 3. 2-D projection for visualisation
        logger.info("UMAP reduction → 2D for visualisation…")
        reducer_vis = umap.UMAP(
            n_components=cfg.umap_n_components_vis,
            n_neighbors=cfg.umap_n_neighbors,
            min_dist=cfg.umap_min_dist,
            metric="cosine",
            random_state=42,
        )
        coords_2d = reducer_vis.fit_transform(embeddings)

        return TopicResult(
            labels=labels,
            probabilities=probabilities,
            coords_2d=coords_2d,
            n_topics=n_topics,
        )
