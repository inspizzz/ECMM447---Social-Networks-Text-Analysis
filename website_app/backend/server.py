"""FastAPI backend that wraps the litgraph analysis pipeline."""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── Make litgraph importable ──────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from litgraph.cache.store import DiskCache
from litgraph.config import Config
from litgraph.models.paper import Paper
from litgraph.pipeline import Pipeline, PipelineResult

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ── App setup ─────────────────────────────────────────────
app = FastAPI(title="LitGraph API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated HTML visualisations
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
app.mount("/vis", StaticFiles(directory=str(OUTPUT_DIR), html=True), name="vis")

# ── In-memory state ──────────────────────────────────────
_current_result: PipelineResult | None = None
_current_papers: list[Paper] = []
_current_embeddings: np.ndarray | None = None
_current_config: Config | None = None

# Pipeline run tracking
_runs: dict[str, dict[str, Any]] = {}


# ── Pydantic models ──────────────────────────────────────
class CollectionInfo(BaseModel):
    key: str
    query: str
    actual_count: int
    max_papers: int | None = None
    cached_at: str
    date_range: list[str] = []
    top_categories: list[list] = []
    has_embeddings: bool = False


class PaperOut(BaseModel):
    index: int
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published: str
    categories: list[str]
    url: str
    similarity: float | None = None
    community: int | None = None
    community_label: str | None = None
    pagerank: float | None = None
    betweenness: float | None = None
    degree: float | None = None


class DashboardOut(BaseModel):
    paper_count: int
    date_range: list[str]
    category_counts: dict[str, int]
    edge_count: int
    community_count: int
    modularity: float
    topic_count: int
    noise_points: int


class CommunityOut(BaseModel):
    id: int
    label: str
    size: int
    top_papers: list[PaperOut]


class CentralityEntry(BaseModel):
    rank: int
    paper: PaperOut
    score: float


class LoadRequest(BaseModel):
    cache_key: str
    threshold: float = Field(0.5, ge=0.1, le=0.95)
    hdbscan_min_cluster_size: int = Field(5, ge=2, le=100)
    hdbscan_min_samples: int = Field(3, ge=1, le=50)
    umap_n_neighbors: int = Field(15, ge=5, le=100)
    umap_min_dist: float = Field(0.1, ge=0.0, le=1.0)
    tfidf_max_features: int = Field(5000, ge=100, le=50000)


class RunRequest(BaseModel):
    mode: str = Field("cache", pattern="^(cache|fresh)$")
    cache_key: str | None = None
    query: str | None = None
    max_papers: int = Field(200, ge=10, le=10000)
    threshold: float = Field(0.5, ge=0.1, le=0.95)
    embedding_model: str = "all-MiniLM-L6-v2"
    source: str = Field("api", pattern="^(api|oai)$")
    oai_set: str = ""
    oai_from: str = ""
    oai_until: str = ""
    hdbscan_min_cluster_size: int = Field(5, ge=2, le=100)
    hdbscan_min_samples: int = Field(3, ge=1, le=50)
    umap_n_neighbors: int = Field(15, ge=5, le=100)
    umap_min_dist: float = Field(0.1, ge=0.0, le=1.0)
    tfidf_max_features: int = Field(5000, ge=100, le=50000)


class RunStatus(BaseModel):
    run_id: str
    status: str  # "queued" | "running" | "completed" | "failed"
    message: str = ""
    progress: int = 0  # 0-100
    stage: str = ""


class TfidfTerm(BaseModel):
    term: str
    score: float


# ── Helpers ──────────────────────────────────────────────
def _make_config(**overrides: Any) -> Config:
    return Config(output_dir=OUTPUT_DIR, **overrides)


def _paper_to_out(idx: int, paper: Paper, sim: float | None = None) -> PaperOut:
    res = _current_result
    comm = res.communities.partition.get(idx) if res else None
    comm_label = res.communities.labels.get(comm, "") if res and comm is not None else None
    return PaperOut(
        index=idx,
        arxiv_id=paper.arxiv_id,
        title=paper.title,
        abstract=paper.abstract,
        authors=paper.authors,
        published=paper.published.isoformat() if paper.published else "",
        categories=paper.categories,
        url=paper.url,
        similarity=sim,
        community=comm,
        community_label=comm_label,
        pagerank=round(res.centrality.pagerank.get(idx, 0), 6) if res else None,
        betweenness=round(res.centrality.betweenness.get(idx, 0), 6) if res else None,
        degree=round(res.centrality.degree.get(idx, 0), 6) if res else None,
    )


def _require_loaded():
    if _current_result is None:
        raise HTTPException(status_code=400, detail="No collection loaded. Run the pipeline or load a cached collection first.")


# ── Routes: Collections ──────────────────────────────────
@app.get("/api/collections", response_model=list[CollectionInfo])
def list_collections():
    cfg = _make_config()
    cache = DiskCache(cfg)
    collections = cache.list_collections()
    return [
        CollectionInfo(
            key=c["key"],
            query=c.get("query", "(unknown)"),
            actual_count=c.get("actual_count", 0),
            max_papers=c.get("max_papers") if isinstance(c.get("max_papers"), int) else None,
            cached_at=c.get("cached_at", ""),
            date_range=c.get("date_range", []),
            top_categories=c.get("top_categories", []),
            has_embeddings=c.get("has_embeddings", False),
        )
        for c in collections
    ]


# ── Routes: Load cached collection ───────────────────────
@app.post("/api/load", response_model=RunStatus)
async def load_collection(req: LoadRequest):
    """Load a cached collection (papers + embeddings + results) into memory.

    This makes all dashboard / search / community / centrality pages work
    without re-running the expensive pipeline.  Only the cheap steps
    (TF-IDF, similarity, topics, graph, visualisation) are re-computed so
    the current parameter overrides take effect.
    """
    run_id = uuid.uuid4().hex[:12]
    _runs[run_id] = {"status": "queued", "message": "Queued — loading collection"}

    def _update(stage: str, progress: int, message: str = ""):
        _runs[run_id]["stage"] = stage
        _runs[run_id]["progress"] = progress
        _runs[run_id]["message"] = message or f"Stage: {stage}"

    async def _execute():
        global _current_result, _current_papers, _current_embeddings, _current_config
        _runs[run_id]["status"] = "running"
        try:
            cfg = _make_config(
                similarity_threshold=req.threshold,
                hdbscan_min_cluster_size=req.hdbscan_min_cluster_size,
                hdbscan_min_samples=req.hdbscan_min_samples,
                umap_n_neighbors=req.umap_n_neighbors,
                umap_min_dist=req.umap_min_dist,
                tfidf_max_features=req.tfidf_max_features,
            )
            pipeline = Pipeline(cfg)

            # --- Load papers & embeddings from cache ---
            _update("Loading papers from cache", 5)
            papers = await asyncio.to_thread(pipeline._cache.load_papers_by_key, req.cache_key)
            if papers is None:
                raise FileNotFoundError(f"No cached papers for key {req.cache_key}")
            _update("Loading embeddings", 10, f"Loaded {len(papers)} papers")
            embeddings = await asyncio.to_thread(pipeline._cache.load_embeddings_by_key, req.cache_key)
            if embeddings is None or embeddings.shape[0] != len(papers):
                _update("Computing embeddings", 15, "Embeddings not cached — computing…")
                embeddings = await asyncio.to_thread(pipeline._embedder.embed, papers)

            # --- Try loading cached analysis results ---
            _update("Loading cached results", 20)
            cached_data = await asyncio.to_thread(pipeline._cache.load_results, req.cache_key)
            if cached_data is not None:
                tfidf_top_terms, centrality, communities = pipeline._deserialize_results(cached_data)
                _update("Loaded cached centrality & communities", 30)

                # Re-compute only cheap steps with current params
                _update("TF-IDF analysis", 35, f"Re-computing TF-IDF for {len(papers)} papers…")
                top_terms = await asyncio.to_thread(pipeline.analyse_tfidf, papers)
                _update("Discovering topics", 45, "UMAP + HDBSCAN clustering…")
                topic_result = await asyncio.to_thread(pipeline.discover_topics, embeddings)
                _update("Building similarity graph", 60, "Computing cosine similarity…")
                sim_matrix = await asyncio.to_thread(pipeline.build_similarity, embeddings)
                _update("Building network graph", 70, "Constructing NetworkX graph…")
                graph = await asyncio.to_thread(pipeline.build_graph, papers, sim_matrix)
            else:
                # No cached results — run full analysis
                _update("TF-IDF analysis", 20, f"Computing TF-IDF for {len(papers)} papers…")
                top_terms = await asyncio.to_thread(pipeline.analyse_tfidf, papers)
                _update("Building similarity graph", 30, "Computing cosine similarity…")
                sim_matrix = await asyncio.to_thread(pipeline.build_similarity, embeddings)
                _update("Discovering topics", 40, "UMAP + HDBSCAN clustering…")
                topic_result = await asyncio.to_thread(pipeline.discover_topics, embeddings)
                _update("Building network graph", 50, "Constructing NetworkX graph…")
                graph = await asyncio.to_thread(pipeline.build_graph, papers, sim_matrix)
                _update("Computing centrality", 55, "PageRank, betweenness, degree…")
                centrality = await asyncio.to_thread(pipeline.analyse_centrality, graph)
                _update("Detecting communities", 80, "Louvain community detection…")
                communities = await asyncio.to_thread(pipeline.detect_communities, graph)
                await asyncio.to_thread(pipeline._community.label_communities, communities, papers)
                tfidf_top_terms = top_terms

            # --- Generate visualisations ---
            _update("Generating visualisations", 85, "Rendering plots…")
            await asyncio.to_thread(
                pipeline._plotly.plot_umap, papers, topic_result,
                communities.partition, communities.labels
            )
            await asyncio.to_thread(pipeline._plotly.plot_tfidf, top_terms if cached_data is None else tfidf_top_terms)
            await asyncio.to_thread(pipeline._plotly.plot_centrality, papers, centrality)
            await asyncio.to_thread(
                pipeline._plotly.plot_similarity_network, graph, papers, centrality, communities
            )
            await asyncio.to_thread(
                pipeline._pyvis.plot, graph, papers,
                communities.partition, centrality, communities.labels
            )

            result = PipelineResult(
                papers=papers,
                embeddings=embeddings,
                tfidf_top_terms=tfidf_top_terms if cached_data is not None else top_terms,
                topic_result=topic_result,
                graph=graph,
                centrality=centrality,
                communities=communities,
            )
            _current_result = result
            _current_papers = result.papers
            _current_embeddings = result.embeddings
            _current_config = cfg

            _runs[run_id]["status"] = "completed"
            _runs[run_id]["progress"] = 100
            _runs[run_id]["stage"] = "Done"
            _runs[run_id]["message"] = f"Loaded — {len(result.papers)} papers ready."
        except Exception as e:
            logger.exception("Load collection failed")
            _runs[run_id]["status"] = "failed"
            _runs[run_id]["message"] = str(e)

    asyncio.create_task(_execute())
    return RunStatus(run_id=run_id, status="queued", message="Loading collection…", progress=0, stage="")


# ── Routes: Run pipeline ─────────────────────────────────
@app.post("/api/run", response_model=RunStatus)
async def run_pipeline(req: RunRequest):
    run_id = uuid.uuid4().hex[:12]
    _runs[run_id] = {"status": "queued", "message": "Queued"}

    def _update(stage: str, progress: int, message: str = ""):
        _runs[run_id]["stage"] = stage
        _runs[run_id]["progress"] = progress
        _runs[run_id]["message"] = message or f"Stage: {stage}"

    async def _execute():
        global _current_result, _current_papers, _current_embeddings, _current_config
        _runs[run_id]["status"] = "running"
        try:
            cfg = _make_config(
                query=req.query or "",
                max_papers=req.max_papers,
                similarity_threshold=req.threshold,
                embedding_model=req.embedding_model,
                retrieval_source=req.source,
                oai_set=req.oai_set,
                oai_from=req.oai_from,
                oai_until=req.oai_until,
                hdbscan_min_cluster_size=req.hdbscan_min_cluster_size,
                hdbscan_min_samples=req.hdbscan_min_samples,
                umap_n_neighbors=req.umap_n_neighbors,
                umap_min_dist=req.umap_min_dist,
                tfidf_max_features=req.tfidf_max_features,
            )
            pipeline = Pipeline(cfg)

            # --- Stage 1: Load papers (2%) ---
            _update("Loading papers", 2)
            if req.mode == "cache" and req.cache_key:
                papers = await asyncio.to_thread(pipeline._cache.load_papers_by_key, req.cache_key)
                if papers is None:
                    raise FileNotFoundError(f"No cached papers for key {req.cache_key}")
            else:
                papers = await asyncio.to_thread(pipeline.retrieve)

            # --- Stage 2: Embeddings (5%) ---
            _update("Computing embeddings", 5, f"Embedding {len(papers)} papers…")
            if req.mode == "cache" and req.cache_key:
                embeddings = await asyncio.to_thread(pipeline._cache.load_embeddings_by_key, req.cache_key)
                if embeddings is None or embeddings.shape[0] != len(papers):
                    embeddings = await asyncio.to_thread(pipeline._embedder.embed, papers)
            else:
                embeddings = await asyncio.to_thread(pipeline.embed, papers)

            # --- Stage 3: TF-IDF (10%) ---
            _update("TF-IDF analysis", 10, f"Computing TF-IDF for {len(papers)} papers…")
            top_terms = await asyncio.to_thread(pipeline.analyse_tfidf, papers)

            # --- Stage 4: Similarity matrix (15%) ---
            _update("Building similarity graph", 15, "Computing pairwise cosine similarity…")
            sim_matrix = await asyncio.to_thread(pipeline.build_similarity, embeddings)

            # --- Stage 5: Topic discovery (25%) ---
            _update("Discovering topics", 25, "UMAP + HDBSCAN clustering…")
            topic_result = await asyncio.to_thread(pipeline.discover_topics, embeddings)

            # --- Stage 6: Build graph (35%) ---
            _update("Building network graph", 35, "Constructing NetworkX graph…")
            graph = await asyncio.to_thread(pipeline.build_graph, papers, sim_matrix)

            # --- Stage 7: Centrality (40% → 80%) ---
            _update("Computing centrality", 40, "PageRank, betweenness, degree — this may take a while…")
            centrality = await asyncio.to_thread(pipeline.analyse_centrality, graph)

            # --- Stage 8: Communities (85%) ---
            _update("Detecting communities", 85, "Louvain community detection…")
            communities = await asyncio.to_thread(pipeline.detect_communities, graph)
            await asyncio.to_thread(pipeline._community.label_communities, communities, papers)

            # --- Stage 9: Visualisations (92%) ---
            _update("Generating visualisations", 92, "Rendering interactive plots…")
            await asyncio.to_thread(
                pipeline._plotly.plot_umap, papers, topic_result,
                communities.partition, communities.labels
            )
            await asyncio.to_thread(pipeline._plotly.plot_tfidf, top_terms)
            await asyncio.to_thread(pipeline._plotly.plot_centrality, papers, centrality)
            await asyncio.to_thread(
                pipeline._plotly.plot_similarity_network, graph, papers, centrality, communities
            )
            await asyncio.to_thread(
                pipeline._pyvis.plot, graph, papers,
                communities.partition, centrality, communities.labels
            )

            result = PipelineResult(
                papers=papers,
                embeddings=embeddings,
                tfidf_top_terms=top_terms,
                topic_result=topic_result,
                graph=graph,
                centrality=centrality,
                communities=communities,
            )
            _current_result = result
            _current_papers = result.papers
            _current_embeddings = result.embeddings
            _current_config = cfg
            _runs[run_id]["status"] = "completed"
            _runs[run_id]["progress"] = 100
            _runs[run_id]["stage"] = "Done"
            _runs[run_id]["message"] = f"Done — {len(result.papers)} papers analysed."
        except Exception as e:
            logger.exception("Pipeline run failed")
            _runs[run_id]["status"] = "failed"
            _runs[run_id]["message"] = str(e)

    asyncio.create_task(_execute())
    return RunStatus(run_id=run_id, status="queued", message="Pipeline queued", progress=0, stage="")


@app.get("/api/run/latest", response_model=RunStatus)
def get_latest_run():
    if not _runs:
        raise HTTPException(status_code=404, detail="No runs yet")
    run_id = list(_runs)[-1]
    r = _runs[run_id]
    return RunStatus(run_id=run_id, status=r["status"], message=r["message"], progress=r.get("progress", 0), stage=r.get("stage", ""))


@app.get("/api/run/{run_id}", response_model=RunStatus)
def get_run_status(run_id: str):
    if run_id not in _runs:
        raise HTTPException(status_code=404, detail="Run not found")
    r = _runs[run_id]
    return RunStatus(run_id=run_id, status=r["status"], message=r["message"], progress=r.get("progress", 0), stage=r.get("stage", ""))


# ── Routes: Dashboard ────────────────────────────────────
@app.get("/api/dashboard", response_model=DashboardOut)
def get_dashboard():
    _require_loaded()
    res = _current_result
    papers = _current_papers

    dates = sorted([p.published.isoformat()[:10] for p in papers if p.published])
    cat_counts: dict[str, int] = {}
    for p in papers:
        for c in p.categories:
            cat_counts[c] = cat_counts.get(c, 0) + 1

    noise = int(np.sum(res.topic_result.labels == -1))
    return DashboardOut(
        paper_count=len(papers),
        date_range=[dates[0], dates[-1]] if dates else [],
        category_counts=dict(sorted(cat_counts.items(), key=lambda x: -x[1])[:20]),
        edge_count=res.graph.number_of_edges(),
        community_count=res.communities.n_communities,
        modularity=round(res.communities.modularity, 4),
        topic_count=res.topic_result.n_topics,
        noise_points=noise,
    )


# ── Routes: Semantic search ──────────────────────────────
@app.get("/api/search", response_model=list[PaperOut])
def search_papers(
    q: str = Query(..., min_length=1, description="Natural language search query"),
    top_k: int = Query(10, ge=1, le=50),
):
    _require_loaded()
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    cfg = _current_config or _make_config()
    model = SentenceTransformer(cfg.embedding_model)
    query_emb = model.encode([q], show_progress_bar=False)
    sims = cosine_similarity(query_emb, _current_embeddings)[0]

    top_indices = np.argsort(sims)[::-1][:top_k]
    results = []
    for idx in top_indices:
        idx = int(idx)
        results.append(_paper_to_out(idx, _current_papers[idx], sim=round(float(sims[idx]), 4)))
    return results


# ── Routes: Communities ──────────────────────────────────
@app.get("/api/communities", response_model=list[CommunityOut])
def get_communities(min_size: int = Query(1, ge=1)):
    _require_loaded()
    res = _current_result
    communities = []
    for cid in sorted(res.communities.sizes):
        size = res.communities.sizes[cid]
        if size < min_size:
            continue
        label = res.communities.labels.get(cid, f"Community {cid}")
        # Top papers by PageRank within community
        members = [n for n, c in res.communities.partition.items() if c == cid]
        members.sort(key=lambda n: res.centrality.pagerank.get(n, 0), reverse=True)
        top_papers = [_paper_to_out(n, _current_papers[n]) for n in members[:10]]
        communities.append(CommunityOut(id=cid, label=label, size=size, top_papers=top_papers))
    return communities


# ── Routes: Centrality ───────────────────────────────────
@app.get("/api/centrality", response_model=list[CentralityEntry])
def get_centrality(
    metric: str = Query("pagerank", pattern="^(pagerank|betweenness|degree)$"),
    top_k: int = Query(20, ge=1, le=100),
):
    _require_loaded()
    res = _current_result
    data = getattr(res.centrality, metric)
    ranked = sorted(data.items(), key=lambda x: -x[1])[:top_k]
    return [
        CentralityEntry(
            rank=i + 1,
            paper=_paper_to_out(node, _current_papers[node]),
            score=round(score, 6),
        )
        for i, (node, score) in enumerate(ranked)
    ]


# ── Routes: TF-IDF ──────────────────────────────────────
@app.get("/api/tfidf", response_model=list[TfidfTerm])
def get_tfidf(top_n: int = Query(30, ge=5, le=200)):
    _require_loaded()
    terms = _current_result.tfidf_top_terms[:top_n]
    return [TfidfTerm(term=t, score=round(s, 4)) for t, s in terms]


# ── Routes: Paper detail ────────────────────────────────
@app.get("/api/papers/{index}", response_model=PaperOut)
def get_paper(index: int):
    _require_loaded()
    if index < 0 or index >= len(_current_papers):
        raise HTTPException(status_code=404, detail="Paper index out of range")
    return _paper_to_out(index, _current_papers[index])


# ── Routes: Visualisations list ──────────────────────────
@app.get("/api/visualisations")
def list_visualisations():
    files = sorted(OUTPUT_DIR.glob("*.html"))
    return [{"name": f.stem, "url": f"/vis/{f.name}"} for f in files]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
