from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

from litgraph.retrieval.arxiv_client import ArxivClient
from litgraph.retrieval.oai_harvester import OAIHarvester
from litgraph.cache.store import DiskCache
from litgraph.analysis.tfidf import TFIDFAnalyser
from litgraph.analysis.embeddings import EmbeddingEngine
from litgraph.analysis.similarity import SimilarityGraphBuilder
from litgraph.analysis.topics import TopicDiscoverer, TopicResult
from litgraph.network.graph_builder import GraphBuilder
from litgraph.network.centrality import CentralityAnalyser, CentralityResult
from litgraph.network.communities import CommunityDetector, CommunityResult
from litgraph.visualisation.plots import PlotlyVisualiser
from litgraph.visualisation.network_vis import NetworkVisualiser

if TYPE_CHECKING:
    from litgraph.config import Config
    from litgraph.models.paper import Paper

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Container for all pipeline outputs."""
    papers: list[Paper]
    embeddings: np.ndarray
    tfidf_top_terms: list[tuple[str, float]]
    topic_result: TopicResult
    graph: nx.Graph
    centrality: CentralityResult
    communities: CommunityResult


class Pipeline:
    """Orchestrates the full literature-review analysis pipeline.

    Each stage can be run independently, or :meth:`run` executes them all
    in order:  retrieve → embed → TF-IDF → similarity → topics →
    graph → centrality → communities → visualise.
    """

    def __init__(self, config: Config) -> None:
        self.cfg = config

        # Module instances (lazily used)
        self._arxiv = ArxivClient(config)
        self._oai = OAIHarvester(config)
        self._cache = DiskCache(config)
        self._tfidf = TFIDFAnalyser(config)
        self._embedder = EmbeddingEngine(config)
        self._sim_builder = SimilarityGraphBuilder(config)
        self._topic_disc = TopicDiscoverer(config)
        self._graph_builder = GraphBuilder()
        self._centrality = CentralityAnalyser(config)
        self._community = CommunityDetector()
        self._plotly = PlotlyVisualiser(config.output_dir)
        self._pyvis = NetworkVisualiser(config.output_dir)

    # ------------------------------------------------------------------
    # Individual stages
    # ------------------------------------------------------------------

    def _cache_kwargs(self) -> dict[str, str]:
        """Extra keyword arguments passed to cache load/save for key generation."""
        return {
            "source": self.cfg.retrieval_source,
            "oai_set": self.cfg.oai_set,
            "oai_from": self.cfg.oai_from,
            "oai_until": self.cfg.oai_until,
        }

    def retrieve(self) -> list[Paper]:
        if self.cfg.use_cache:
            cached = self._cache.load_papers(
                self.cfg.query, self.cfg.max_papers, **self._cache_kwargs())
            if cached is not None:
                return cached

        if self.cfg.retrieval_source == "oai":
            papers = self._oai.harvest()
        else:
            papers = self._arxiv.search()

        if self.cfg.use_cache:
            self._cache.save_papers(
                self.cfg.query, self.cfg.max_papers, papers, **self._cache_kwargs())
        return papers

    def embed(self, papers: list[Paper]) -> np.ndarray:
        if self.cfg.use_cache:
            cached = self._cache.load_embeddings(
                self.cfg.query, self.cfg.max_papers, **self._cache_kwargs())
            if cached is not None and cached.shape[0] == len(papers):
                return cached

        embeddings = self._embedder.embed(papers)
        if self.cfg.use_cache:
            self._cache.save_embeddings(
                self.cfg.query, self.cfg.max_papers, embeddings, **self._cache_kwargs())
        return embeddings

    def analyse_tfidf(self, papers: list[Paper]) -> list[tuple[str, float]]:
        self._tfidf.fit(papers)
        return self._tfidf.top_terms()

    def build_similarity(self, embeddings: np.ndarray):
        return self._sim_builder.build(embeddings)

    def discover_topics(self, embeddings: np.ndarray) -> TopicResult:
        return self._topic_disc.fit(embeddings)

    def build_graph(self, papers, sim_matrix) -> nx.Graph:
        return self._graph_builder.build(papers, sim_matrix)

    def analyse_centrality(self, graph: nx.Graph) -> CentralityResult:
        return self._centrality.analyse(graph)

    def detect_communities(self, graph: nx.Graph) -> CommunityResult:
        return self._community.detect(graph)

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def run(self) -> PipelineResult:
        logger.info("=" * 60)
        logger.info("LitGraph Pipeline — query: %r", self.cfg.query)
        logger.info("=" * 60)

        # 1. Retrieve papers
        papers = self.retrieve()
        logger.info("[1/8] Retrieved %d papers.", len(papers))

        # 2. Embed
        embeddings = self.embed(papers)
        logger.info("[2/8] Embeddings: %s", embeddings.shape)

        # 3. TF-IDF
        top_terms = self.analyse_tfidf(papers)
        logger.info("[3/8] Top TF-IDF terms computed.")

        # 4. Similarity matrix
        sim_matrix = self.build_similarity(embeddings)
        logger.info("[4/8] Similarity graph built.")

        # 5. Topic discovery
        topic_result = self.discover_topics(embeddings)
        logger.info("[5/8] Discovered %d topics.", topic_result.n_topics)

        # 6. NetworkX graph
        graph = self.build_graph(papers, sim_matrix)
        logger.info("[6/8] NetworkX graph ready.")

        # 7. Centrality
        centrality = self.analyse_centrality(graph)
        logger.info("[7/8] Centrality measures computed.")

        # 8. Communities
        communities = self.detect_communities(graph)
        self._community.label_communities(communities, papers)
        logger.info("[8/8] Communities detected (n=%d, Q=%.4f).",
                    communities.n_communities, communities.modularity)

        # ---- Visualise ----
        self._plotly.plot_umap(papers, topic_result, communities.partition, communities.labels)
        self._plotly.plot_tfidf(top_terms)
        self._plotly.plot_centrality(papers, centrality)
        self._plotly.plot_similarity_network(graph, papers, centrality, communities)
        self._pyvis.plot(graph, papers, communities.partition, centrality, communities.labels)
        logger.info("Visualisations saved to %s", self.cfg.output_dir)

        result = PipelineResult(
            papers=papers,
            embeddings=embeddings,
            tfidf_top_terms=top_terms,
            topic_result=topic_result,
            graph=graph,
            centrality=centrality,
            communities=communities,
        )

        # Cache analysis results for fast re-visualisation
        key = self._cache._hash(self.cfg.query, **self._cache_kwargs())
        self._serialize_results(key, result)

        return result

    def run_from_cache(self, key: str) -> PipelineResult:
        """Re-run the analysis pipeline on a previously cached collection."""
        logger.info("=" * 60)
        logger.info("LitGraph Pipeline — re-run from cache key: %s", key)
        logger.info("=" * 60)

        papers = self._cache.load_papers_by_key(key)
        if papers is None:
            raise FileNotFoundError(f"No cached papers for key {key}")

        embeddings = self._cache.load_embeddings_by_key(key)
        if embeddings is None or embeddings.shape[0] != len(papers):
            logger.info("[2/8] Embeddings not cached — computing now…")
            embeddings = self._embedder.embed(papers)
        else:
            logger.info("[2/8] Loaded cached embeddings: %s", embeddings.shape)

        logger.info("[1/8] Loaded %d papers from cache.", len(papers))

        # 3–8 identical to run()
        top_terms = self.analyse_tfidf(papers)
        logger.info("[3/8] Top TF-IDF terms computed.")

        sim_matrix = self.build_similarity(embeddings)
        logger.info("[4/8] Similarity graph built.")

        topic_result = self.discover_topics(embeddings)
        logger.info("[5/8] Discovered %d topics.", topic_result.n_topics)

        graph = self.build_graph(papers, sim_matrix)
        logger.info("[6/8] NetworkX graph ready.")

        centrality = self.analyse_centrality(graph)
        logger.info("[7/8] Centrality measures computed.")

        communities = self.detect_communities(graph)
        self._community.label_communities(communities, papers)
        logger.info("[8/8] Communities detected (n=%d, Q=%.4f).",
                    communities.n_communities, communities.modularity)

        self._plotly.plot_umap(papers, topic_result, communities.partition, communities.labels)
        self._plotly.plot_tfidf(top_terms)
        self._plotly.plot_centrality(papers, centrality)
        self._plotly.plot_similarity_network(graph, papers, centrality, communities)
        self._pyvis.plot(graph, papers, communities.partition, centrality, communities.labels)
        logger.info("Visualisations saved to %s", self.cfg.output_dir)

        result = PipelineResult(
            papers=papers,
            embeddings=embeddings,
            tfidf_top_terms=top_terms,
            topic_result=topic_result,
            graph=graph,
            centrality=centrality,
            communities=communities,
        )

        # Cache analysis results for fast re-visualisation
        self._serialize_results(key, result)

        return result

    def visualise_from_cache(self, key: str) -> PipelineResult:
        """Regenerate only visualisations from cached papers, embeddings, and analysis results.

        Skips the expensive centrality computation (~40 min).
        Recomputes only the cheap steps: TF-IDF, similarity, topics, graph.
        """
        logger.info("=" * 60)
        logger.info("LitGraph — re-visualise from cache key: %s", key)
        logger.info("=" * 60)

        papers = self._cache.load_papers_by_key(key)
        if papers is None:
            raise FileNotFoundError(f"No cached papers for key {key}")

        embeddings = self._cache.load_embeddings_by_key(key)
        if embeddings is None or embeddings.shape[0] != len(papers):
            logger.info("Embeddings not cached — computing now…")
            embeddings = self._embedder.embed(papers)
        else:
            logger.info("Loaded cached embeddings: %s", embeddings.shape)

        cached_data = self._cache.load_results(key)
        if cached_data is None:
            raise FileNotFoundError(
                f"No cached analysis results for key {key}. "
                "Run the full pipeline (--rerun) first to generate them."
            )

        tfidf_top_terms, centrality, communities = self._deserialize_results(cached_data)
        logger.info("Loaded cached centrality & community results.")

        # Recompute only cheap steps needed for visualisation
        topic_result = self.discover_topics(embeddings)
        sim_matrix = self.build_similarity(embeddings)
        graph = self.build_graph(papers, sim_matrix)

        # Generate all plots
        self._plotly.plot_umap(papers, topic_result, communities.partition, communities.labels)
        self._plotly.plot_tfidf(tfidf_top_terms)
        self._plotly.plot_centrality(papers, centrality)
        self._plotly.plot_similarity_network(graph, papers, centrality, communities)
        self._pyvis.plot(graph, papers, communities.partition, centrality, communities.labels)
        logger.info("Visualisations saved to %s", self.cfg.output_dir)

        return PipelineResult(
            papers=papers,
            embeddings=embeddings,
            tfidf_top_terms=tfidf_top_terms,
            topic_result=topic_result,
            graph=graph,
            centrality=centrality,
            communities=communities,
        )

    def _serialize_results(self, key: str, result: PipelineResult) -> None:
        """Save analysis results (centrality + communities) for quick re-visualisation."""
        data = {
            "tfidf_top_terms": result.tfidf_top_terms,
            "centrality": {
                "degree": {str(k): v for k, v in result.centrality.degree.items()},
                "betweenness": {str(k): v for k, v in result.centrality.betweenness.items()},
                "pagerank": {str(k): v for k, v in result.centrality.pagerank.items()},
                "top_degree": [(int(i), s) for i, s in result.centrality.top_degree],
                "top_betweenness": [(int(i), s) for i, s in result.centrality.top_betweenness],
                "top_pagerank": [(int(i), s) for i, s in result.centrality.top_pagerank],
            },
            "communities": {
                "partition": {str(k): v for k, v in result.communities.partition.items()},
                "modularity": result.communities.modularity,
                "n_communities": result.communities.n_communities,
                "sizes": {str(k): v for k, v in result.communities.sizes.items()},
                "labels": {str(k): v for k, v in result.communities.labels.items()},
            },
        }
        self._cache.save_results(key, data)

    @staticmethod
    def _deserialize_results(data: dict) -> tuple[list[tuple[str, float]], CentralityResult, CommunityResult]:
        """Restore analysis results from cached JSON."""
        tfidf = [(t, s) for t, s in data["tfidf_top_terms"]]
        c = data["centrality"]
        centrality = CentralityResult(
            degree={int(k): v for k, v in c["degree"].items()},
            betweenness={int(k): v for k, v in c["betweenness"].items()},
            pagerank={int(k): v for k, v in c["pagerank"].items()},
            top_degree=[(int(i), s) for i, s in c["top_degree"]],
            top_betweenness=[(int(i), s) for i, s in c["top_betweenness"]],
            top_pagerank=[(int(i), s) for i, s in c["top_pagerank"]],
        )
        cm = data["communities"]
        communities = CommunityResult(
            partition={int(k): v for k, v in cm["partition"].items()},
            modularity=cm["modularity"],
            n_communities=cm["n_communities"],
            sizes={int(k): v for k, v in cm["sizes"].items()},
            labels={int(k): v for k, v in cm["labels"].items()},
        )
        return tfidf, centrality, communities

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------

    @staticmethod
    def print_summary(result: PipelineResult, papers: list[Paper]) -> None:
        print("\n" + "=" * 60)
        print("  LitGraph — Analysis Summary")
        print("=" * 60)

        print(f"\nPapers analysed: {len(papers)}")
        print(f"Topics found:    {result.topic_result.n_topics}")
        print(f"Communities:     {result.communities.n_communities} "
              f"(modularity = {result.communities.modularity:.4f})")

        print("\n--- Top TF-IDF Terms ---")
        for term, score in result.tfidf_top_terms:
            print(f"  {term:<30s}  {score:.4f}")

        print("\n--- Top Papers by PageRank ---")
        for idx, score in result.centrality.top_pagerank:
            print(f"  [{score:.4f}] {papers[idx].title[:70]}")

        print("\n--- Top Papers by Betweenness ---")
        for idx, score in result.centrality.top_betweenness:
            print(f"  [{score:.4f}] {papers[idx].title[:70]}")

        print("\n--- Community Sizes ---")
        for cid, size in sorted(result.communities.sizes.items()):
            label = result.communities.labels.get(cid, "")
            print(f"  Community {cid}: {size} papers  [{label}]")

        print("=" * 60 + "\n")
