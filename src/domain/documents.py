"""Raw document models representing content stored in MongoDB.

These models correspond to the documents collected by the upstream ETL pipeline:
articles, social media posts, and GitHub repositories.
"""

import uuid
from abc import ABC
from typing import Optional

from pydantic import UUID4, BaseModel, Field

from .types import DataCategory


class UserDocument(BaseModel):
    """Represents an author whose content is being processed."""

    id: UUID4 = Field(default_factory=uuid.uuid4)
    first_name: str
    last_name: str

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


class Document(BaseModel, ABC):
    """Base class for raw documents from the data warehouse.

    Attributes:
        id: Unique document identifier.
        content: Dictionary of content fields (key-value pairs from crawling).
        platform: Source platform (e.g., "medium", "linkedin", "github").
        author_id: UUID of the document author.
        author_full_name: Full name of the document author.
    """

    id: UUID4 = Field(default_factory=uuid.uuid4)
    content: dict
    platform: str
    author_id: UUID4
    author_full_name: str

    def get_collection_name(self) -> str:
        if not hasattr(self, "Settings") or not hasattr(self.Settings, "name"):
            raise ValueError("Document must define Settings.name for collection routing.")
        return self.Settings.name


class RepositoryDocument(Document):
    """A GitHub repository document."""

    name: str
    link: str

    class Settings:
        name = DataCategory.REPOSITORIES


class PostDocument(Document):
    """A social media post document."""

    image: Optional[str] = None
    link: Optional[str] = None

    class Settings:
        name = DataCategory.POSTS


class ArticleDocument(Document):
    """A blog/article document."""

    link: str

    class Settings:
        name = DataCategory.ARTICLES
