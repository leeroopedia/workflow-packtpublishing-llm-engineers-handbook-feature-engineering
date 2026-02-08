"""Embedded chunk models representing text chunks with vector embeddings.

These are the final output of the feature engineering pipeline, stored in
Qdrant with vector indices for semantic similarity search during RAG retrieval.
"""

import uuid
from abc import ABC

from pydantic import UUID4, BaseModel, Field

from .types import DataCategory


class EmbeddedChunk(BaseModel, ABC):
    """Base class for embedded chunks stored in Qdrant with vector index.

    Attributes:
        id: Deterministic UUID derived from chunk content hash.
        content: The chunk text.
        embedding: Dense vector representation of the content.
        platform: Source platform identifier.
        document_id: UUID of the parent cleaned document.
        author_id: UUID of the document author.
        author_full_name: Full name of the document author.
        metadata: Embedding metadata (model_id, embedding_size, etc.).
    """

    id: UUID4 = Field(default_factory=uuid.uuid4)
    content: str
    embedding: list[float] | None = None
    platform: str
    document_id: UUID4
    author_id: UUID4
    author_full_name: str
    metadata: dict = Field(default_factory=dict)

    def get_category(self) -> DataCategory:
        if not hasattr(self, "Config") or not hasattr(self.Config, "category"):
            raise ValueError("EmbeddedChunk must define Config.category.")
        return self.Config.category

    def get_collection_name(self) -> str:
        if not hasattr(self, "Config") or not hasattr(self.Config, "name"):
            raise ValueError("EmbeddedChunk must define Config.name.")
        return self.Config.name

    @classmethod
    def to_context(cls, chunks: list["EmbeddedChunk"]) -> str:
        """Format a list of embedded chunks into a readable context string for LLM consumption."""

        context = ""
        for i, chunk in enumerate(chunks):
            context += (
                f"Chunk {i + 1}:\n"
                f"  Type: {chunk.__class__.__name__}\n"
                f"  Platform: {chunk.platform}\n"
                f"  Author: {chunk.author_full_name}\n"
                f"  Content: {chunk.content}\n\n"
            )
        return context


class EmbeddedPostChunk(EmbeddedChunk):
    """Embedded social media post chunk."""

    class Config:
        name = "embedded_posts"
        category = DataCategory.POSTS
        use_vector_index = True


class EmbeddedArticleChunk(EmbeddedChunk):
    """Embedded blog article chunk."""

    link: str

    class Config:
        name = "embedded_articles"
        category = DataCategory.ARTICLES
        use_vector_index = True


class EmbeddedRepositoryChunk(EmbeddedChunk):
    """Embedded GitHub repository chunk."""

    name: str
    link: str

    class Config:
        name = "embedded_repositories"
        category = DataCategory.REPOSITORIES
        use_vector_index = True
