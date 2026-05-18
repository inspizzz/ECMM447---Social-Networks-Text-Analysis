from __future__ import annotations

import time
import logging
from typing import TYPE_CHECKING

import arxiv

from litgraph.models.paper import Paper

if TYPE_CHECKING:
    from litgraph.config import Config

logger = logging.getLogger(__name__)

# arXiv API allows up to 2000 results per page.
_ARXIV_PAGE_SIZE = 500
# Delay between pages — arXiv policy is ≤1 req/3s; we use 5s as buffer.
_REQUEST_DELAY = 5.0
# Low inner retries — we handle backoff ourselves in the outer loop.
_NUM_RETRIES = 2
# Outer exponential-backoff settings for persistent 429 blocks.
_BACKOFF_MAX_ATTEMPTS = 8
_BACKOFF_INITIAL_WAIT = 30          # seconds
_BACKOFF_MULTIPLIER = 2
_BACKOFF_MAX_WAIT = 600             # 10 minutes ceiling


class ArxivClient:
    """Retrieves papers from the arXiv API."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def search(self, query: str | None = None, max_results: int | None = None) -> list[Paper]:
        """Search arXiv and return a list of Paper objects.

        Uses exponential backoff when arXiv returns HTTP 429.
        """
        query = query or self._config.query
        max_results = max_results or self._config.max_papers

        sort_map = {
            "relevance": arxiv.SortCriterion.Relevance,
            "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
            "submittedDate": arxiv.SortCriterion.SubmittedDate,
        }
        sort_criterion = sort_map.get(self._config.sort_by, arxiv.SortCriterion.Relevance)

        logger.info("Searching arXiv: query=%r  max_results=%d", query, max_results)

        client = arxiv.Client(
            page_size=min(_ARXIV_PAGE_SIZE, max_results),
            delay_seconds=_REQUEST_DELAY,
            num_retries=_NUM_RETRIES,
        )
        search_obj = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=sort_criterion,
        )

        papers: list[Paper] = []
        wait = _BACKOFF_INITIAL_WAIT

        for attempt in range(1, _BACKOFF_MAX_ATTEMPTS + 1):
            try:
                for result in client.results(search_obj):
                    paper = Paper(
                        arxiv_id=result.entry_id.split("/")[-1],
                        title=result.title,
                        abstract=result.summary,
                        authors=[a.name for a in result.authors],
                        published=result.published,
                        categories=result.categories,
                        url=result.entry_id,
                    )
                    papers.append(paper)
                break  # success — exit retry loop
            except arxiv.HTTPError as exc:
                if attempt == _BACKOFF_MAX_ATTEMPTS:
                    logger.error("arXiv still returning 429 after %d attempts — giving up.", attempt)
                    raise
                logger.warning(
                    "arXiv HTTP 429 (attempt %d/%d). Backing off %ds…",
                    attempt, _BACKOFF_MAX_ATTEMPTS, wait,
                )
                time.sleep(wait)
                wait = min(wait * _BACKOFF_MULTIPLIER, _BACKOFF_MAX_WAIT)
                # Reset the client so the iterator starts fresh
                client = arxiv.Client(
                    page_size=min(_ARXIV_PAGE_SIZE, max_results),
                    delay_seconds=_REQUEST_DELAY,
                    num_retries=_NUM_RETRIES,
                )
                papers.clear()

        logger.info("Retrieved %d papers from arXiv.", len(papers))
        return papers
