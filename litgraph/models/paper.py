from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Paper:
    """Represents a single academic paper retrieved from arXiv."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published: datetime
    categories: list[str]
    url: str

    @property
    def text_for_embedding(self) -> str:
        """Concatenated text used as input for sentence embeddings."""
        return f"{self.title} {self.abstract}"

    # -- Serialisation helpers for DiskCache --

    def to_dict(self) -> dict[str, Any]:
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "abstract": self.abstract,
            "authors": self.authors,
            "published": self.published.isoformat(),
            "categories": self.categories,
            "url": self.url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Paper:
        return cls(
            arxiv_id=data["arxiv_id"],
            title=data["title"],
            abstract=data["abstract"],
            authors=data["authors"],
            published=datetime.fromisoformat(data["published"]),
            categories=data["categories"],
            url=data["url"],
        )
