from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

if TYPE_CHECKING:
    from litgraph.analysis.topics import TopicResult
    from litgraph.models.paper import Paper
    from litgraph.network.centrality import CentralityResult
    from litgraph.network.communities import CommunityResult

logger = logging.getLogger(__name__)


class PlotlyVisualiser:
    """Generates interactive Plotly charts and saves them as HTML files."""

    def __init__(self, output_dir: Path) -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)

    # ---- UMAP scatter coloured by topic / community ----

    def plot_umap(
        self,
        papers: list[Paper],
        topic_result: TopicResult,
        community_labels: dict[int, int] | None = None,
        community_names: dict[int, str] | None = None,
    ) -> Path:
        coords = topic_result.coords_2d
        titles = [p.title[:80] for p in papers]
        topic_labels = topic_result.labels.astype(str)

        colour = topic_labels
        colour_label = "Topic"
        if community_labels is not None:
            # Count papers per community for the legend
            from collections import Counter
            comm_counts = Counter(community_labels.get(i, -1) for i in range(len(papers)))

            if community_names:
                colour = np.array([
                    f"{community_names.get(community_labels.get(i, -1), 'C' + str(community_labels.get(i, -1)))} ({comm_counts[community_labels.get(i, -1)]})"
                    for i in range(len(papers))
                ])
            else:
                colour = np.array([
                    f"Community {community_labels.get(i, -1)} ({comm_counts[community_labels.get(i, -1)]})"
                    for i in range(len(papers))
                ])
            colour_label = "Community"

        fig = px.scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            color=colour,
            hover_name=titles,
            labels={"x": "UMAP-1", "y": "UMAP-2", "color": colour_label},
            title="Paper Landscape (UMAP projection)",
        )
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_layout(
            template="plotly_white",
            font=dict(size=44, family="Arial Black, sans-serif"),
            title=dict(font=dict(size=56, family="Arial Black, sans-serif")),
            legend=dict(
                title_text="Community (papers)",
                font=dict(size=36, family="Arial Black, sans-serif"),
                itemsizing="constant",
            ),
            xaxis=dict(title_font=dict(size=48, family="Arial Black, sans-serif"), tickfont=dict(size=36)),
            yaxis=dict(title_font=dict(size=48, family="Arial Black, sans-serif"), tickfont=dict(size=36)),
        )

        path = self._out / "umap_scatter.html"
        fig.write_html(str(path))
        logger.info("Saved UMAP scatter → %s", path)
        return path

    # ---- TF-IDF top terms bar chart ----

    def plot_tfidf(self, top_terms: list[tuple[str, float]]) -> Path:
        terms, scores = zip(*top_terms)
        fig = px.bar(
            x=list(scores),
            y=list(terms),
            orientation="h",
            labels={"x": "Mean TF-IDF Score", "y": "Term"},
            title="Top TF-IDF Terms",
        )
        fig.update_layout(
            yaxis=dict(autorange="reversed", tickfont=dict(size=36), title_font=dict(size=48, family="Arial Black, sans-serif")),
            xaxis=dict(tickfont=dict(size=36), title_font=dict(size=48, family="Arial Black, sans-serif")),
            template="plotly_white",
            font=dict(size=44, family="Arial Black, sans-serif"),
            title=dict(font=dict(size=56, family="Arial Black, sans-serif")),
        )

        path = self._out / "tfidf_terms.html"
        fig.write_html(str(path))
        logger.info("Saved TF-IDF bar chart → %s", path)
        return path

    # ---- Centrality ranking bar charts ----

    def plot_centrality(
        self,
        papers: list[Paper],
        centrality: CentralityResult,
    ) -> Path:
        fig = go.Figure()
        for name, top_list in [
            ("PageRank", centrality.top_pagerank),
            ("Betweenness", centrality.top_betweenness),
            ("Degree", centrality.top_degree),
        ]:
            labels = [papers[idx].title[:60] for idx, _ in top_list]
            values = [score for _, score in top_list]
            fig.add_trace(go.Bar(name=name, x=values, y=labels, orientation="h"))

        fig.update_layout(
            barmode="group",
            title="Top Papers by Centrality",
            yaxis=dict(autorange="reversed", tickfont=dict(size=18), title_font=dict(size=24)),
            xaxis=dict(tickfont=dict(size=20), title_font=dict(size=24)),
            template="plotly_white",
            font=dict(size=22, family="Arial Black, sans-serif"),
            title_font=dict(size=28, family="Arial Black, sans-serif"),
            legend=dict(font=dict(size=18, family="Arial Black, sans-serif")),
        )

        path = self._out / "centrality.html"
        fig.write_html(str(path))
        logger.info("Saved centrality chart → %s", path)
        return path

    # ---- Cosine-similarity network with opacity-weighted edges ----

    _NET_PALETTE = [
        "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
        "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
        "#469990", "#dcbeff", "#9A6324", "#800000", "#aaffc3",
        "#808000", "#ffd8b1", "#000075", "#a9a9a9",
    ]

    def plot_similarity_network(
        self,
        graph: nx.Graph,
        papers: list[Paper],
        centrality: CentralityResult,
        communities: CommunityResult,
        *,
        max_nodes: int = 300,
        edges_per_node: int = 8,
    ) -> Path:
        """Plotly force-directed network coloured by community.

        Edge opacity is proportional to cosine-similarity weight so
        strong connections appear dark and weak ones are nearly transparent.
        """
        # --- sub-sample if too large ---
        if len(graph) > max_nodes:
            top_nodes = sorted(
                centrality.pagerank, key=centrality.pagerank.get, reverse=True,  # type: ignore[arg-type]
            )[:max_nodes]
            graph = graph.subgraph(top_nodes).copy()

        # --- k-NN sparsify for readability ---
        keep: set[tuple[int, int]] = set()
        for node in graph.nodes():
            neighbours = sorted(
                graph.edges(node, data=True),
                key=lambda e: e[2].get("weight", 0),
                reverse=True,
            )[:edges_per_node]
            for u, v, _ in neighbours:
                keep.add((min(u, v), max(u, v)))
        sparse = nx.Graph()
        sparse.add_nodes_from(graph.nodes(data=True))
        for u, v, d in graph.edges(data=True):
            if (min(u, v), max(u, v)) in keep:
                sparse.add_edge(u, v, **d)
        graph = sparse

        # --- layout ---
        pos = nx.spring_layout(graph, k=1.8 / (len(graph) ** 0.5), iterations=80, seed=42)

        # --- edge traces (one per edge for individual opacity) ---
        w_min = min((d.get("weight", 0.5) for _, _, d in graph.edges(data=True)), default=0.5)
        w_max = max((d.get("weight", 0.5) for _, _, d in graph.edges(data=True)), default=1.0)
        w_range = w_max - w_min if w_max > w_min else 1.0

        edge_traces = []
        for u, v, d in graph.edges(data=True):
            w = d.get("weight", 0.5)
            norm = (w - w_min) / w_range          # 0 → 1
            opacity = 0.08 + 0.72 * norm          # 0.08 → 0.80
            width = 0.5 + 2.5 * norm              # 0.5  → 3.0
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_traces.append(go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color=f"rgba(50,50,50,{opacity:.2f})"),
                hoverinfo="text",
                text=f"similarity: {w:.3f}",
                showlegend=False,
            ))

        # --- node trace (one per community for legend) ---
        pr = centrality.pagerank
        max_pr = max(pr.get(n, 0) for n in graph.nodes()) or 1.0
        partition = communities.partition
        labels = communities.labels

        comm_ids = sorted({partition.get(n, 0) for n in graph.nodes()})
        node_traces = []
        for cid in comm_ids:
            nodes_in = [n for n in graph.nodes() if partition.get(n, 0) == cid]
            if not nodes_in:
                continue
            xs = [pos[n][0] for n in nodes_in]
            ys = [pos[n][1] for n in nodes_in]
            sizes = [8 + 30 * (pr.get(n, 0) / max_pr) for n in nodes_in]
            hovers = [
                f"<b>{papers[n].title[:80]}</b><br>"
                f"Community: {labels.get(cid, f'C{cid}')}<br>"
                f"PageRank: {pr.get(n, 0):.4f}<br>"
                f"Degree: {graph.degree(n)}"
                for n in nodes_in
            ]
            colour = self._NET_PALETTE[cid % len(self._NET_PALETTE)]
            name = labels.get(cid, f"Community {cid}")
            count = len(nodes_in)
            node_traces.append(go.Scatter(
                x=xs, y=ys,
                mode="markers",
                marker=dict(size=sizes, color=colour, line=dict(width=0.5, color="#333")),
                text=hovers,
                hoverinfo="text",
                name=f"{name} ({count})",
            ))

        fig = go.Figure(data=edge_traces + node_traces)
        fig.update_layout(
            title="Semantic Similarity Network (cosine ≥ τ)",
            template="plotly_white",
            showlegend=True,
            font=dict(size=22, family="Arial Black, sans-serif"),
            title_font=dict(size=28, family="Arial Black, sans-serif"),
            legend=dict(title_text="Community (papers)", font=dict(size=18, family="Arial Black, sans-serif")),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
            hovermode="closest",
            width=1100,
            height=850,
        )

        path = self._out / "similarity_network.html"
        fig.write_html(str(path))
        logger.info("Saved similarity network → %s", path)
        return path
