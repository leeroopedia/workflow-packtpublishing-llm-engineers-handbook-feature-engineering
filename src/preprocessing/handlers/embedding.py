"""Embedding handlers that generate vector representations for text chunks.

Each handler maps a chunk model to its corresponding embedded chunk model,
attaching the dense vector embedding and model metadata.
"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar, cast

from src.domain.chunks import ArticleChunk, Chunk, PostChunk, RepositoryChunk
from src.domain.embedded_chunks import (
    EmbeddedArticleChunk,
    EmbeddedChunk,
    EmbeddedPostChunk,
    EmbeddedRepositoryChunk,
)
from src.embedding.model import EmbeddingModelSingleton

ChunkT = TypeVar("ChunkT", bound=Chunk)
EmbeddedChunkT = TypeVar("EmbeddedChunkT", bound=EmbeddedChunk)

embedding_model = EmbeddingModelSingleton()


class EmbeddingDataHandler(ABC, Generic[ChunkT, EmbeddedChunkT]):
    """Abstract base for content-type-specific embedding handlers."""

    def embed(self, data_model: ChunkT) -> EmbeddedChunkT:
        """Embed a single chunk."""
        return self.embed_batch([data_model])[0]

    def embed_batch(self, data_models: list[ChunkT]) -> list[EmbeddedChunkT]:
        """Embed a batch of chunks.

        Args:
            data_models: List of chunks to embed.

        Returns:
            List of embedded chunks with vector representations.
        """

        texts = [dm.content for dm in data_models]
        embeddings = embedding_model(texts, to_list=True)

        return [
            self.map_model(dm, cast(list[float], emb))
            for dm, emb in zip(data_models, embeddings, strict=False)
        ]

    @abstractmethod
    def map_model(self, data_model: ChunkT, embedding: list[float]) -> EmbeddedChunkT:
        """Map a chunk and its embedding to an embedded chunk model."""
        pass

    def _embedding_metadata(self) -> dict:
        return {
            "embedding_model_id": embedding_model.model_id,
            "embedding_size": embedding_model.embedding_size,
            "max_input_length": embedding_model.max_input_length,
        }


class PostEmbeddingHandler(EmbeddingDataHandler[PostChunk, EmbeddedPostChunk]):
    """Embeds social media post chunks."""

    def map_model(self, data_model: PostChunk, embedding: list[float]) -> EmbeddedPostChunk:
        return EmbeddedPostChunk(
            id=data_model.id,
            content=data_model.content,
            embedding=embedding,
            platform=data_model.platform,
            document_id=data_model.document_id,
            author_id=data_model.author_id,
            author_full_name=data_model.author_full_name,
            metadata=self._embedding_metadata(),
        )


class ArticleEmbeddingHandler(EmbeddingDataHandler[ArticleChunk, EmbeddedArticleChunk]):
    """Embeds blog article chunks."""

    def map_model(self, data_model: ArticleChunk, embedding: list[float]) -> EmbeddedArticleChunk:
        return EmbeddedArticleChunk(
            id=data_model.id,
            content=data_model.content,
            embedding=embedding,
            platform=data_model.platform,
            link=data_model.link,
            document_id=data_model.document_id,
            author_id=data_model.author_id,
            author_full_name=data_model.author_full_name,
            metadata=self._embedding_metadata(),
        )


class RepositoryEmbeddingHandler(EmbeddingDataHandler[RepositoryChunk, EmbeddedRepositoryChunk]):
    """Embeds GitHub repository chunks."""

    def map_model(self, data_model: RepositoryChunk, embedding: list[float]) -> EmbeddedRepositoryChunk:
        return EmbeddedRepositoryChunk(
            id=data_model.id,
            content=data_model.content,
            embedding=embedding,
            platform=data_model.platform,
            name=data_model.name,
            link=data_model.link,
            document_id=data_model.document_id,
            author_id=data_model.author_id,
            author_full_name=data_model.author_full_name,
            metadata=self._embedding_metadata(),
        )
