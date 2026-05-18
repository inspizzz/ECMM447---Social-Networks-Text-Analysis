from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
from pyvis.network import Network

if TYPE_CHECKING:
    from litgraph.models.paper import Paper
    from litgraph.network.centrality import CentralityResult

logger = logging.getLogger(__name__)

# Colour palette for communities (wraps around)
_PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9A6324", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]


class NetworkVisualiser:
    """Renders an interactive Pyvis network graph and saves it as HTML."""

    def __init__(self, output_dir: Path) -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _knn_sparsify(graph: nx.Graph, k: int = 5) -> nx.Graph:
        """Keep only the top-*k* strongest edges per node.

        This turns the dense similarity graph into something closer to a
        k-nearest-neighbour graph, which produces a much cleaner layout
        with visible community structure instead of a hairball.
        """
        keep: set[tuple[int, int]] = set()
        for node in graph.nodes():
            neighbours = sorted(
                graph.edges(node, data=True),
                key=lambda e: e[2].get("weight", 0),
                reverse=True,
            )[:k]
            for u, v, _ in neighbours:
                keep.add((min(u, v), max(u, v)))

        sparse = nx.Graph()
        sparse.add_nodes_from(graph.nodes(data=True))
        for u, v, d in graph.edges(data=True):
            if (min(u, v), max(u, v)) in keep:
                sparse.add_edge(u, v, **d)
        return sparse

    @staticmethod
    def _community_layout(
        graph: nx.Graph,
        partition: dict[int, int],
        scale: float = 1500.0,
    ) -> dict[int, tuple[float, float]]:
        """Two-level layout: spread communities apart, then arrange nodes within.

        1. Build a super-graph where each community is a single node,
           weighted by inter-community edges.
        2. Lay out the super-graph with large spacing.
        3. For each community, do a local spring layout around the centroid.
        4. Combine into final positions (scaled for Pyvis pixel coords).
        """
        import math
        from collections import defaultdict

        # Group nodes by community
        comm_nodes: dict[int, list[int]] = defaultdict(list)
        for n in graph.nodes():
            comm_nodes[partition.get(n, 0)].append(n)

        # Super-graph of communities
        super_g = nx.Graph()
        for cid in comm_nodes:
            super_g.add_node(cid)
        for u, v in graph.edges():
            cu, cv = partition.get(u, 0), partition.get(v, 0)
            if cu != cv:
                if super_g.has_edge(cu, cv):
                    super_g[cu][cv]["weight"] += 1
                else:
                    super_g.add_edge(cu, cv, weight=1)

        # Layout for community centroids
        if len(super_g) == 1:
            cid = list(super_g.nodes())[0]
            centroid_pos = {cid: (0.0, 0.0)}
        else:
            centroid_pos = nx.spring_layout(
                super_g, k=3.0 / (len(super_g) ** 0.3), iterations=100, seed=42,
            )

        # Scale centroids to pixel coordinates
        for cid in centroid_pos:
            cx, cy = centroid_pos[cid]
            centroid_pos[cid] = (cx * scale, cy * scale)

        # Per-community local layout
        positions: dict[int, tuple[float, float]] = {}
        for cid, nodes in comm_nodes.items():
            cx, cy = centroid_pos.get(cid, (0.0, 0.0))
            if len(nodes) == 1:
                positions[nodes[0]] = (cx, cy)
                continue
            sub = graph.subgraph(nodes)
            local_pos = nx.spring_layout(sub, k=1.5 / (len(nodes) ** 0.5), iterations=50, seed=42)
            # Scale local layout proportional to sqrt(community size)
            local_scale = 40.0 * math.sqrt(len(nodes))
            for n in nodes:
                lx, ly = local_pos[n]
                positions[n] = (cx + lx * local_scale, cy + ly * local_scale)

        return positions

    def plot(
        self,
        graph: nx.Graph,
        papers: list[Paper],
        community_partition: dict[int, int],
        centrality: CentralityResult,
        community_labels: dict[int, str] | None = None,
        max_nodes: int = 300,
        max_edges: int = 3000,
        edges_per_node: int = 5,
    ) -> Path:
        """Build and save a Pyvis interactive network.

        Nodes are sized by PageRank and coloured by community.
        Edge thickness reflects similarity weight.

        The graph is sparsified to *edges_per_node* strongest neighbours
        per node so that community structure is visible instead of a
        dense hairball.
        """
        # Sub-sample to top nodes by PageRank
        if graph.number_of_nodes() > max_nodes:
            top_nodes = sorted(
                centrality.pagerank, key=centrality.pagerank.get, reverse=True
            )[:max_nodes]
            graph = graph.subgraph(top_nodes).copy()
            logger.info("Sub-sampled graph to %d nodes for visualisation.", max_nodes)

        # Sparsify: keep only top-k edges per node
        graph = self._knn_sparsify(graph, k=edges_per_node)
        logger.info(
            "Sparsified to k=%d nearest neighbours: %d edges.",
            edges_per_node,
            graph.number_of_edges(),
        )

        # Final hard cap as safety net
        if graph.number_of_edges() > max_edges:
            edges_sorted = sorted(
                graph.edges(data=True), key=lambda e: e[2].get("weight", 0), reverse=True
            )
            keep = {(u, v) for u, v, _ in edges_sorted[:max_edges]}
            to_remove = [
                (u, v) for u, v in graph.edges()
                if (u, v) not in keep and (v, u) not in keep
            ]
            graph = graph.copy()
            graph.remove_edges_from(to_remove)

        pr = centrality.pagerank
        max_pr = max(pr.values()) if pr else 1.0

        # Build community → label mapping for the legend
        comm_names: dict[int, str] = {}
        comm_counts: dict[int, int] = defaultdict(int)
        node_set = set(graph.nodes())
        for node in node_set:
            c = community_partition.get(node, 0)
            comm_counts[c] += 1
        for c in sorted(comm_counts):
            lbl = community_labels.get(c, "") if community_labels else ""
            comm_names[c] = lbl or f"Community {c}"

        net = Network(
            height="850px", width="100%", bgcolor="#ffffff", font_color="#333333",
        )
        net.barnes_hut(
            gravity=-2000,
            spring_length=200,
            spring_strength=0.002,
            damping=0.9,
            overlap=0.5,
        )
        net.toggle_physics(True)

        # Pre-compute community-aware positions so clusters are separated
        positions = self._community_layout(graph, community_partition)

        for node in graph.nodes():
            paper = papers[node]
            comm = community_partition.get(node, 0)
            color = _PALETTE[comm % len(_PALETTE)]
            size = 8 + 35 * (pr.get(node, 0) / max_pr)
            label = paper.title[:60]
            comm_name = comm_names.get(comm, f"Community {comm}")
            title = (
                f"<b>{paper.title}</b><br>"
                f"Authors: {', '.join(paper.authors[:3])}<br>"
                f"Community: {comm_name}<br>"
                f"PageRank: {pr.get(node, 0):.4f}<br>"
                f"Degree: {graph.degree(node)}"
            )
            x, y = positions[node]
            net.add_node(
                node, label=label, title=title, color=color, size=size,
                group=comm, x=x, y=y,
            )

        for u, v, data in graph.edges(data=True):
            weight = data.get("weight", 0.5)
            width = max(0.5, weight * 3)
            net.add_edge(
                u, v, value=width, title=f"similarity: {weight:.3f}",
                color="rgba(100,100,100,0.35)",
            )

        path = self._out / "network.html"
        net.save_graph(str(path))

        # Inject a community legend and controls into the generated HTML
        self._inject_legend(path, comm_names, comm_counts)

        logger.info("Saved interactive network → %s", path)
        return path

    @staticmethod
    def _inject_legend(
        path: Path,
        comm_names: dict[int, str],
        comm_counts: dict[int, int],
    ) -> None:
        """Inject a floating community legend into the saved HTML file."""
        legend_items = []
        for c in sorted(comm_names):
            if comm_counts.get(c, 0) < 1:
                continue
            color = _PALETTE[c % len(_PALETTE)]
            name = comm_names[c]
            count = comm_counts[c]
            legend_items.append(
                f'<div style="margin:2px 0;font-size:12px;">'
                f'<span style="display:inline-block;width:12px;height:12px;'
                f'background:{color};border-radius:50%;margin-right:6px;'
                f'vertical-align:middle;"></span>'
                f'{name} ({count})</div>'
            )

        legend_html = (
            '<div id="community-legend" style="'
            "position:fixed;top:10px;right:10px;background:rgba(255,255,255,0.95);"
            "border:1px solid #ccc;border-radius:8px;padding:12px 16px;"
            "max-height:80vh;overflow-y:auto;z-index:9999;"
            "box-shadow:0 2px 12px rgba(0,0,0,0.15);font-family:sans-serif;"
            '">'
            '<div style="font-weight:bold;margin-bottom:6px;font-size:13px;">'
            "Communities</div>"
            + "\n".join(legend_items)
            + "</div>"
        )

        html = path.read_text()
        html = html.replace("</body>", legend_html + "\n</body>")
        path.write_text(html)
