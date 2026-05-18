# LitGraph

A literature review tool that retrieves academic papers from arXiv, builds a semantic similarity network, and analyses it using text analysis and network analysis methods.

## Requirements

- Python 3.10+
- Node.js 18+ (for the web frontend, optional)

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the CLI Pipeline

### Fresh run (retrieve papers and analyse)

2800 papers takes approximately 1 hour to run depending on similarity graph size
10,000 papers takes approximately 18 hours to run depending on similarity graph size

Run on HP Zbook 32GB Ram, 24-core AMD Ryzen AI 9 HX PRO 375 w/ Radeon 890M

```bash
python main.py --query "graph neural networks" --max-papers 2000 --threshold 0.5
```

### Re-run analysis on a cached collection

```bash
python main.py --rerun
```

This opens an interactive picker to select a previously cached paper collection and re-runs the full analysis pipeline (embeddings, centrality, communities, visualisations).

### Regenerate visualisations only (skip expensive centrality computation)

```bash
python main.py --viz-only
```

### Custom output directory

```bash
python main.py --rerun --output-dir "My Output"
```

### All CLI options

| Flag | Description | Default |
|---|---|---|
| `--query`, `-q` | arXiv search query | (empty) |
| `--max-papers`, `-n` | Max papers to retrieve | 200 |
| `--threshold`, `-t` | Cosine similarity threshold for edges | 0.5 |
| `--model` | Sentence-transformer model | `all-MiniLM-L6-v2` |
| `--output-dir`, `-o` | Output directory for HTML files | `output` |
| `--no-cache` | Disable disk caching | off |
| `--source` | `api` (search) or `oai` (OAI-PMH bulk harvest) | `api` |
| `--oai-set` | OAI-PMH set spec (e.g. `cs:cs:NE`) | (empty) |
| `--oai-from` | OAI-PMH start date (`YYYY-MM-DD`) | (empty) |
| `--oai-until` | OAI-PMH end date (`YYYY-MM-DD`) | (empty) |
| `--rerun` | Re-run analysis on a cached collection | off |
| `--viz-only` | Regenerate visualisations only | off |
| `--verbose`, `-v` | Enable debug logging | off |

## Running the Web Frontend (Optional)

The web frontend provides an interactive dashboard for exploring and querying the corpus.

### 1. Start the backend API server

```bash
pip install -r website_app/backend/requirements.txt
python website_app/backend/server.py
```

### 2. Start the frontend dev server (separate terminal)

```bash
cd website_app/frontend
npm install
npm run dev
```

Then open the URL shown by Vite (typically `http://localhost:5173`).

## Output

The pipeline produces interactive HTML visualisations in the `output` directory:

- **umap_scatter.html** — 2D UMAP projection of paper embeddings coloured by topic cluster
- **tfidf_terms.html** — Top TF-IDF terms across the corpus
- **centrality.html** — Top papers by PageRank, betweenness, and degree centrality
- **similarity_network.html** — Plotly-based similarity network
- **network.html** — Interactive vis.js network (nodes sized by PageRank, coloured by community)

## Project Structure

```
main.py                  # CLI entry point
requirements.txt         # Python dependencies
litgraph/                # Core analysis package
  config.py              # Configuration dataclass
  pipeline.py            # Orchestrates the full pipeline
  retrieval/             # arXiv API & OAI-PMH paper retrieval
  analysis/              # Embeddings, TF-IDF, similarity, topic clustering
  network/               # Graph construction, centrality, community detection
  cache/                 # Disk caching of papers, embeddings, and results
  models/                # Paper data model
  visualisation/         # Plotly charts and vis.js network output
website_app/             # Optional web dashboard
  backend/server.py      # FastAPI server wrapping the pipeline
  frontend/              # React + Vite frontend
data/cache/              # Cached paper collections and embeddings
```
