"""Chunk models representing text segments split from cleaned documents.

Each content type has its own chunk variant with type-specific metadata
(e.g., articles have links, repositories have names).
"""

import uuid
from abc import ABC
from typing import Optional

from pydantic import UUID4, BaseModel, Field

from .types import DataCategory


class Chunk(BaseModel, ABC):
    """Base class for text chunks derived from cleaned documents.

    Attributes:
        id: Deterministic UUID derived from chunk content hash.
        content: The chunk text.
        platform: Source platform identifier.
        document_id: UUID of the parent cleaned document.
        author_id: UUID of the document author.
        author_full_name: Full name of the document author.
        metadata: Chunking metadata (e.g., chunk_size, chunk_overlap).
    """

    id: UUID4 = Field(default_factory=uuid.uuid4)
    content: str
    platform: str
    document_id: UUID4
    author_id: UUID4
    author_full_name: str
    metadata: dict = Field(default_factory=dict)

    def get_category(self) -> DataCategory:
        if not hasattr(self, "Config") or not hasattr(self.Config, "category"):
            raise ValueError("Chunk must define Config.category.")
        return self.Config.category


class PostChunk(Chunk):
    """A chunk from a social media post."""

    image: Optional[str] = None

    class Config:
        category = DataCategory.POSTS


class ArticleChunk(Chunk):
    """A chunk from a blog article."""

    link: str

    class Config:
        category = DataCategory.ARTICLES


class RepositoryChunk(Chunk):
    """A chunk from a GitHub repository."""

    name: str
    link: str

    class Config:
        category = DataCategory.REPOSITORIES
