"""OAI-PMH bulk harvester for arXiv metadata.

Uses the arXiv OAI-PMH v2.0 endpoint to harvest papers by category set,
then optionally filters by keyword.  This is the recommended approach for
retrieving large numbers of papers (>1 000) without hitting search API
rate limits.

Reference: https://info.arxiv.org/help/oa/index.html
Base URL:  https://oaipmh.arxiv.org/oai
"""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import TYPE_CHECKING
from urllib.request import Request, urlopen
from urllib.error import HTTPError as UrllibHTTPError

from litgraph.models.paper import Paper

if TYPE_CHECKING:
    from litgraph.config import Config

logger = logging.getLogger(__name__)

_OAI_BASE = "https://oaipmh.arxiv.org/oai"
_OAI_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "arx": "http://arxiv.org/OAI/arXiv/",
    "dc":  "http://purl.org/dc/elements/1.1/",
}
# arXiv ToU: max 1 request per 3 seconds for legacy APIs.
_REQUEST_DELAY = 4.0
_BACKOFF_INITIAL = 30
_BACKOFF_MULTIPLIER = 2
_BACKOFF_MAX = 600
_MAX_RETRIES = 6


class OAIHarvester:
    """Harvests arXiv papers via OAI-PMH, filtered by category and keyword."""

    def __init__(self, config: Config) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def harvest(
        self,
        oai_set: str | None = None,
        keyword_filter: str | None = None,
        max_papers: int | None = None,
        from_date: str | None = None,
        until_date: str | None = None,
    ) -> list[Paper]:
        """Harvest papers from OAI-PMH.

        Parameters
        ----------
        oai_set:
            OAI set identifier, e.g. ``"cs:cs:NE"`` (Neural & Evolutionary
            Computing) or ``"q-bio:q-bio:NC"`` (Neurons & Cognition).
            If *None*, harvests all of arXiv (very large!).
        keyword_filter:
            Case-insensitive regex applied to title+abstract.  Papers that
            don't match are discarded.  If *None*, all papers in the set
            are kept.
        max_papers:
            Stop after collecting this many matching papers.
            Defaults to ``self._config.max_papers``.
        from_date / until_date:
            Optional YYYY-MM-DD bounds for the OAI datestamp range.
        """
        oai_set = oai_set or self._config.oai_set
        keyword_filter = keyword_filter or self._config.query
        max_papers = max_papers or self._config.max_papers

        pattern = re.compile(keyword_filter, re.IGNORECASE) if keyword_filter else None

        logger.info(
            "OAI-PMH harvest: set=%r  keyword=%r  max=%d",
            oai_set, keyword_filter, max_papers,
        )

        papers: list[Paper] = []
        resumption_token: str | None = None
        page = 0

        while True:
            page += 1
            xml_bytes = self._fetch_page(
                oai_set=oai_set,
                from_date=from_date,
                until_date=until_date,
                resumption_token=resumption_token,
            )
            root = ET.fromstring(xml_bytes)

            records = root.findall(".//oai:record", _OAI_NS)
            logger.info("OAI page %d: received %d records", page, len(records))

            for rec in records:
                paper = self._parse_record(rec)
                if paper is None:
                    continue
                if pattern and not pattern.search(paper.text_for_embedding):
                    continue
                papers.append(paper)
                if len(papers) >= max_papers:
                    break

            if len(papers) >= max_papers:
                logger.info("Reached max_papers=%d, stopping.", max_papers)
                break

            # Check for resumption token
            token_el = root.find(".//oai:resumptionToken", _OAI_NS)
            if token_el is not None and token_el.text and token_el.text.strip():
                resumption_token = token_el.text.strip()
            else:
                logger.info("No more pages (no resumption token).")
                break

            time.sleep(_REQUEST_DELAY)

        logger.info("OAI harvest complete: %d papers collected.", len(papers))
        return papers

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fetch_page(
        self,
        oai_set: str | None,
        from_date: str | None,
        until_date: str | None,
        resumption_token: str | None,
    ) -> bytes:
        """Fetch a single OAI-PMH ListRecords page with retry + backoff."""
        if resumption_token:
            url = f"{_OAI_BASE}?verb=ListRecords&resumptionToken={resumption_token}"
        else:
            url = f"{_OAI_BASE}?verb=ListRecords&metadataPrefix=arXiv"
            if oai_set:
                url += f"&set={oai_set}"
            if from_date:
                url += f"&from={from_date}"
            if until_date:
                url += f"&until={until_date}"

        wait = _BACKOFF_INITIAL
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                logger.debug("OAI request: %s", url)
                req = Request(url, headers={"User-Agent": "LitGraph/1.0"})
                with urlopen(req, timeout=120) as resp:
                    return resp.read()
            except UrllibHTTPError as exc:
                if exc.code == 503:
                    # OAI-PMH servers return 503 with Retry-After
                    retry_after = exc.headers.get("Retry-After", str(wait))
                    try:
                        sleep_secs = int(retry_after)
                    except ValueError:
                        sleep_secs = wait
                    logger.warning(
                        "OAI 503 (attempt %d/%d). Retry-After: %ds",
                        attempt, _MAX_RETRIES, sleep_secs,
                    )
                    time.sleep(sleep_secs)
                elif exc.code == 429:
                    logger.warning(
                        "OAI 429 (attempt %d/%d). Backing off %ds",
                        attempt, _MAX_RETRIES, wait,
                    )
                    time.sleep(wait)
                    wait = min(wait * _BACKOFF_MULTIPLIER, _BACKOFF_MAX)
                else:
                    raise
            except Exception:
                if attempt == _MAX_RETRIES:
                    raise
                logger.warning("OAI request error (attempt %d). Retrying in %ds…", attempt, wait)
                time.sleep(wait)
                wait = min(wait * _BACKOFF_MULTIPLIER, _BACKOFF_MAX)

        raise RuntimeError(f"OAI-PMH request failed after {_MAX_RETRIES} attempts: {url}")

    @staticmethod
    def _parse_record(record: ET.Element) -> Paper | None:
        """Parse a single OAI <record> into a Paper, or None on error."""
        meta = record.find(".//arx:arXiv", _OAI_NS)
        if meta is None:
            return None

        arxiv_id = _text(meta, "arx:id", _OAI_NS)
        if not arxiv_id:
            return None

        title = _text(meta, "arx:title", _OAI_NS) or ""
        abstract = _text(meta, "arx:abstract", _OAI_NS) or ""
        # Clean up whitespace from multi-line XML
        title = " ".join(title.split())
        abstract = " ".join(abstract.split())

        # Authors
        authors: list[str] = []
        for author_el in meta.findall(".//arx:author", _OAI_NS):
            forenames = _text(author_el, "arx:forenames", _OAI_NS) or ""
            keyname = _text(author_el, "arx:keyname", _OAI_NS) or ""
            name = f"{forenames} {keyname}".strip()
            if name:
                authors.append(name)

        # Date
        created = _text(meta, "arx:created", _OAI_NS) or ""
        try:
            published = datetime.strptime(created, "%Y-%m-%d")
        except (ValueError, TypeError):
            published = datetime(1970, 1, 1)

        # Categories
        cats_str = _text(meta, "arx:categories", _OAI_NS) or ""
        categories = cats_str.split() if cats_str else []

        url = f"http://arxiv.org/abs/{arxiv_id}"

        return Paper(
            arxiv_id=arxiv_id,
            title=title,
            abstract=abstract,
            authors=authors,
            published=published,
            categories=categories,
            url=url,
        )


def _text(parent: ET.Element, tag: str, ns: dict) -> str | None:
    """Get stripped text of a child element, or None."""
    el = parent.find(tag, ns)
    if el is not None and el.text:
        return el.text.strip()
    return None
