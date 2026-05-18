from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from litgraph.config import Config

logger = logging.getLogger(__name__)


@dataclass
class CentralityResult:
    """Holds centrality scores and top-k papers per metric."""
    degree: dict[int, float]
    betweenness: dict[int, float]
    pagerank: dict[int, float]
    top_degree: list[tuple[int, float]]
    top_betweenness: list[tuple[int, float]]
    top_pagerank: list[tuple[int, float]]


class CentralityAnalyser:
    """Computes degree, betweenness, and PageRank centrality on the paper graph."""

    def __init__(self, config: Config) -> None:
        self._top_k = config.centrality_top_k

    @staticmethod
    def _top(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]

    def analyse(self, graph: nx.Graph) -> CentralityResult:
        logger.info("Computing centrality measures…")

        degree = nx.degree_centrality(graph)
        betweenness = nx.betweenness_centrality(graph, weight="weight")
        pagerank = nx.pagerank(graph, weight="weight")

        result = CentralityResult(
            degree=degree,
            betweenness=betweenness,
            pagerank=pagerank,
            top_degree=self._top(degree, self._top_k),
            top_betweenness=self._top(betweenness, self._top_k),
            top_pagerank=self._top(pagerank, self._top_k),
        )
        logger.info("Centrality computed for %d nodes.", len(degree))
        return result
