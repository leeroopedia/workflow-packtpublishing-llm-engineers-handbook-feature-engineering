"""Cleaned document models representing normalized text ready for chunking or dataset generation.

After raw documents pass through the cleaning step, their content is converted
from a dict of key-value pairs into a single cleaned string.
"""

import uuid
from abc import ABC
from typing import Optional

from pydantic import UUID4, BaseModel, Field

from .types import DataCategory


class CleanedDocument(BaseModel, ABC):
    """Base class for cleaned documents stored in Qdrant (without vector index).

    Attributes:
        id: Unique document identifier (preserved from raw document).
        content: Cleaned text content as a single string.
        platform: Source platform identifier.
        author_id: UUID of the document author.
        author_full_name: Full name of the document author.
    """

    id: UUID4 = Field(default_factory=uuid.uuid4)
    content: str
    platform: str
    author_id: UUID4
    author_full_name: str

    def get_category(self) -> DataCategory:
        if not hasattr(self, "Config") or not hasattr(self.Config, "category"):
            raise ValueError("CleanedDocument must define Config.category.")
        return self.Config.category

    def get_collection_name(self) -> str:
        if not hasattr(self, "Config") or not hasattr(self.Config, "name"):
            raise ValueError("CleanedDocument must define Config.name.")
        return self.Config.name


class CleanedPostDocument(CleanedDocument):
    """Cleaned social media post."""

    image: Optional[str] = None

    class Config:
        name = "cleaned_posts"
        category = DataCategory.POSTS
        use_vector_index = False


class CleanedArticleDocument(CleanedDocument):
    """Cleaned blog article."""

    link: str

    class Config:
        name = "cleaned_articles"
        category = DataCategory.ARTICLES
        use_vector_index = False


class CleanedRepositoryDocument(CleanedDocument):
    """Cleaned GitHub repository."""

    name: str
    link: str

    class Config:
        name = "cleaned_repositories"
        category = DataCategory.REPOSITORIES
        use_vector_index = False
