#!/usr/bin/env python3
"""LitGraph CLI — Literature review graph construction and analysis tool."""

import argparse
import logging
import sys
from pathlib import Path

from litgraph.config import Config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LitGraph: Retrieve, embed, and analyse academic papers from arXiv.",
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default="",
        help="arXiv search query (e.g. 'transformer attention mechanism').",
    )
    parser.add_argument(
        "--max-papers", "-n",
        type=int,
        default=200,
        help="Maximum number of papers to retrieve (default: 200).",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Cosine similarity threshold for graph edges (default: 0.5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model name (default: all-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="output",
        help="Directory for output HTML files (default: output).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable disk caching of papers and embeddings.",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["api", "oai"],
        default="api",
        help="Retrieval source: 'api' (arXiv search) or 'oai' (OAI-PMH bulk harvest). Default: api.",
    )
    parser.add_argument(
        "--oai-set",
        type=str,
        default="",
        help="OAI-PMH set for bulk harvesting (e.g. 'cs:cs:NE', 'q-bio:q-bio:NC'). Requires --source oai.",
    )
    parser.add_argument(
        "--oai-from",
        type=str,
        default="",
        help="OAI-PMH harvest start date (YYYY-MM-DD). Requires --source oai.",
    )
    parser.add_argument(
        "--oai-until",
        type=str,
        default="",
        help="OAI-PMH harvest end date (YYYY-MM-DD). Requires --source oai.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Re-run the analysis pipeline on a previously cached collection (interactive picker).",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="Regenerate visualisations only (skips expensive centrality). Requires a previous full run.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging.",
    )
    return parser.parse_args()


def pick_collection(config: Config) -> str | None:
    """Interactive picker: list cached collections, let user choose by number."""
    from litgraph.cache.store import DiskCache

    cache = DiskCache(config)
    collections = cache.list_collections()

    if not collections:
        print("No cached collections found.")
        return None

    print("\n" + "=" * 70)
    print("  Cached Paper Collections")
    print("=" * 70)
    for i, c in enumerate(collections, 1):
        query = c.get("query", "(unknown)")
        count = c.get("actual_count", "?")
        max_p = c.get("max_papers", "?")
        cached_at = c.get("cached_at", "?")
        has_emb = "yes" if c.get("has_embeddings") else "no"

        date_range = c.get("date_range", [])
        if len(date_range) == 2:
            dr = f"{date_range[0][:10]} → {date_range[1][:10]}"
        else:
            dr = "unknown"

        top_cats = c.get("top_categories", [])
        cats_str = ", ".join(f"{cat} ({n})" for cat, n in top_cats[:3]) if top_cats else "n/a"

        print(f"\n  [{i}] Query: \"{query}\"")
        print(f"      Papers: {count}  (max requested: {max_p})")
        print(f"      Date range: {dr}")
        print(f"      Top categories: {cats_str}")
        print(f"      Embeddings cached: {has_emb}")
        print(f"      Cached at: {cached_at[:19] if isinstance(cached_at, str) else cached_at}")
        print(f"      Cache key: {c['key']}")

    print("\n" + "-" * 70)

    while True:
        try:
            choice = input(f"Select collection [1-{len(collections)}] (or 'q' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice.lower() in ("q", "quit", "exit"):
            return None
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(collections):
                return collections[idx]["key"]
        except ValueError:
            pass
        print(f"  Invalid choice. Enter a number between 1 and {len(collections)}.")


def main() -> None:
    args = parse_args()

    # Logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = Config(
        query=args.query,
        max_papers=args.max_papers,
        similarity_threshold=args.threshold,
        embedding_model=args.model,
        output_dir=Path(args.output_dir),
        use_cache=not args.no_cache,
        retrieval_source=args.source,
        oai_set=args.oai_set,
        oai_from=args.oai_from,
        oai_until=args.oai_until,
    )

    if args.rerun or args.viz_only:
        key = pick_collection(config)
        if key is None:
            sys.exit(0)
        from litgraph.pipeline import Pipeline
        pipeline = Pipeline(config)
        if args.viz_only:
            result = pipeline.visualise_from_cache(key)
        else:
            result = pipeline.run_from_cache(key)
        pipeline.print_summary(result, result.papers)
    else:
        if not args.query:
            print("Error: --query is required (or use --rerun to pick a cached collection).")
            sys.exit(1)
        from litgraph.pipeline import Pipeline
        pipeline = Pipeline(config)
        result = pipeline.run()
        pipeline.print_summary(result, result.papers)

    print(f"HTML visualisations saved to: {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
