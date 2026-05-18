from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Central configuration for the LitGraph pipeline."""

    # --- Retrieval ---
    query: str = "machine learning"
    max_papers: int = 200
    sort_by: str = "relevance"  # "relevance" | "lastUpdatedDate" | "submittedDate"
    retrieval_source: str = "api"  # "api" | "oai"

    # --- OAI-PMH bulk harvesting ---
    oai_set: str = ""            # e.g. "cs:cs:NE", "q-bio:q-bio:NC"
    oai_from: str = ""           # YYYY-MM-DD
    oai_until: str = ""          # YYYY-MM-DD

    # --- Embedding ---
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 64

    # --- Similarity ---
    similarity_threshold: float = 0.5

    # --- Topic discovery ---
    umap_n_components_vis: int = 2
    umap_n_components_cluster: int = 15
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    hdbscan_min_cluster_size: int = 5
    hdbscan_min_samples: int = 3

    # --- TF-IDF ---
    tfidf_max_features: int = 5000
    tfidf_top_n: int = 20

    # --- Network ---
    centrality_top_k: int = 10

    # --- Visualisation ---
    output_dir: Path = field(default_factory=lambda: Path("output"))

    # --- Caching ---
    cache_dir: Path = field(default_factory=lambda: Path("data/cache"))
    use_cache: bool = True
