from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import networkx as nx
from scipy import sparse

if TYPE_CHECKING:
    from litgraph.models.paper import Paper

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Converts a sparse similarity matrix into a NetworkX weighted graph."""

    def build(self, papers: list[Paper], sim_matrix: sparse.csr_matrix) -> nx.Graph:
        """Build an undirected weighted graph.

        Nodes carry paper metadata as attributes.
        Edges carry ``weight`` = cosine similarity.
        """
        G = nx.Graph()

        # Add nodes
        for idx, paper in enumerate(papers):
            G.add_node(
                idx,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                authors=paper.authors,
                published=paper.published.isoformat(),
                categories=paper.categories,
                url=paper.url,
            )

        # Add edges from the upper triangle (avoid duplicates)
        cx = sparse.triu(sim_matrix, k=1).tocoo()
        for i, j, w in zip(cx.row, cx.col, cx.data):
            G.add_edge(int(i), int(j), weight=float(w))

        logger.info("NetworkX graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
        return G
