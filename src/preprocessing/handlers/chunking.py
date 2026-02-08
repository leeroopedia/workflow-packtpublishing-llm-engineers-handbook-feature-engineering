"""Chunking handlers that split cleaned documents into smaller text segments.

Each content type uses a different chunking strategy:
- Posts: token-based (250 tokens, 25 overlap) — short-form content
- Articles: sentence-based (1000-2000 chars) — preserves sentence boundaries
- Repositories: token-based (1500 tokens, 100 overlap) — larger code context windows
"""

import hashlib
from abc import ABC, abstractmethod
from typing import Generic, TypeVar
from uuid import UUID

from src.domain.cleaned_documents import (
    CleanedArticleDocument,
    CleanedDocument,
    CleanedPostDocument,
    CleanedRepositoryDocument,
)
from src.domain.chunks import ArticleChunk, Chunk, PostChunk, RepositoryChunk
from src.preprocessing.operations import chunk_article, chunk_text

CleanedDocumentT = TypeVar("CleanedDocumentT", bound=CleanedDocument)
ChunkT = TypeVar("ChunkT", bound=Chunk)


class ChunkingDataHandler(ABC, Generic[CleanedDocumentT, ChunkT]):
    """Abstract base for content-type-specific chunking handlers."""

    @property
    def metadata(self) -> dict:
        return {"chunk_size": 500, "chunk_overlap": 50}

    @abstractmethod
    def chunk(self, data_model: CleanedDocumentT) -> list[ChunkT]:
        pass


class PostChunkingHandler(ChunkingDataHandler[CleanedPostDocument, PostChunk]):
    """Chunks social media posts using token-based splitting (250 tokens, 25 overlap)."""

    @property
    def metadata(self) -> dict:
        return {"chunk_size": 250, "chunk_overlap": 25}

    def chunk(self, data_model: CleanedPostDocument) -> list[PostChunk]:
        chunks = chunk_text(
            data_model.content,
            chunk_size=self.metadata["chunk_size"],
            chunk_overlap=self.metadata["chunk_overlap"],
        )

        result = []
        for text in chunks:
            chunk_id = hashlib.md5(text.encode()).hexdigest()
            result.append(
                PostChunk(
                    id=UUID(chunk_id, version=4),
                    content=text,
                    platform=data_model.platform,
                    document_id=data_model.id,
                    author_id=data_model.author_id,
                    author_full_name=data_model.author_full_name,
                    image=data_model.image if data_model.image else None,
                    metadata=self.metadata,
                )
            )
        return result


class ArticleChunkingHandler(ChunkingDataHandler[CleanedArticleDocument, ArticleChunk]):
    """Chunks articles using sentence-boundary splitting (1000-2000 chars)."""

    @property
    def metadata(self) -> dict:
        return {"min_length": 1000, "max_length": 2000}

    def chunk(self, data_model: CleanedArticleDocument) -> list[ArticleChunk]:
        chunks = chunk_article(
            data_model.content,
            min_length=self.metadata["min_length"],
            max_length=self.metadata["max_length"],
        )

        result = []
        for text in chunks:
            chunk_id = hashlib.md5(text.encode()).hexdigest()
            result.append(
                ArticleChunk(
                    id=UUID(chunk_id, version=4),
                    content=text,
                    platform=data_model.platform,
                    link=data_model.link,
                    document_id=data_model.id,
                    author_id=data_model.author_id,
                    author_full_name=data_model.author_full_name,
                    metadata=self.metadata,
                )
            )
        return result


class RepositoryChunkingHandler(ChunkingDataHandler[CleanedRepositoryDocument, RepositoryChunk]):
    """Chunks repository content using token-based splitting (1500 tokens, 100 overlap)."""

    @property
    def metadata(self) -> dict:
        return {"chunk_size": 1500, "chunk_overlap": 100}

    def chunk(self, data_model: CleanedRepositoryDocument) -> list[RepositoryChunk]:
        chunks = chunk_text(
            data_model.content,
            chunk_size=self.metadata["chunk_size"],
            chunk_overlap=self.metadata["chunk_overlap"],
        )

        result = []
        for text in chunks:
            chunk_id = hashlib.md5(text.encode()).hexdigest()
            result.append(
                RepositoryChunk(
                    id=UUID(chunk_id, version=4),
                    content=text,
                    platform=data_model.platform,
                    name=data_model.name,
                    link=data_model.link,
                    document_id=data_model.id,
                    author_id=data_model.author_id,
                    author_full_name=data_model.author_full_name,
                    metadata=self.metadata,
                )
            )
        return result
