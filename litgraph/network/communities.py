from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
import community as community_louvain
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


@dataclass
class CommunityResult:
    """Holds community detection output."""
    partition: dict[int, int]      # node → community id
    modularity: float
    n_communities: int
    sizes: dict[int, int]          # community id → member count
    labels: dict[int, str] = field(default_factory=dict)  # community id → theme label


class CommunityDetector:
    """Detects sub-field communities using the Louvain algorithm."""

    def detect(self, graph: nx.Graph) -> CommunityResult:
        logger.info("Running Louvain community detection…")

        partition = community_louvain.best_partition(graph, weight="weight", random_state=42)
        modularity = community_louvain.modularity(partition, graph, weight="weight")

        sizes: dict[int, int] = {}
        for comm in partition.values():
            sizes[comm] = sizes.get(comm, 0) + 1

        n_communities = len(sizes)
        logger.info("Found %d communities (modularity=%.4f).", n_communities, modularity)
        return CommunityResult(
            partition=partition,
            modularity=modularity,
            n_communities=n_communities,
            sizes=sizes,
        )

    @staticmethod
    def label_communities(
        result: CommunityResult,
        papers: list,
        n_keywords: int = 3,
    ) -> None:
        """Assign a short theme label to each community via TF-IDF."""
        groups: dict[int, list[int]] = defaultdict(list)
        for node, cid in result.partition.items():
            groups[cid].append(node)

        corpus: dict[int, str] = {}
        for cid, nodes in groups.items():
            corpus[cid] = " ".join(papers[n].text_for_embedding for n in nodes)

        cids = sorted(corpus)
        docs = [corpus[c] for c in cids]

        vec = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf = vec.fit_transform(docs)
        terms = vec.get_feature_names_out()

        for row_idx, cid in enumerate(cids):
            scores = tfidf[row_idx].toarray().ravel()
            top_idx = scores.argsort()[::-1][:n_keywords]
            label = " / ".join(terms[i] for i in top_idx)
            result.labels[cid] = label

        logger.info("Labelled %d communities with theme keywords.", len(result.labels))
