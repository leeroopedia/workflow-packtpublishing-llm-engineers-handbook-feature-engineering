"""Dispatcher classes that route documents to content-type-specific handlers.

Uses the Factory pattern: each dispatcher maintains a factory that maps
DataCategory values to the appropriate handler class. This allows the
pipeline steps to process heterogeneous document types through a uniform
interface.
"""

from loguru import logger

from src.domain.types import DataCategory
from src.domain.documents import Document
from src.domain.cleaned_documents import CleanedDocument
from src.domain.chunks import Chunk
from src.domain.embedded_chunks import EmbeddedChunk

from .handlers.cleaning import (
    CleaningDataHandler,
    ArticleCleaningHandler,
    PostCleaningHandler,
    RepositoryCleaningHandler,
)
from .handlers.chunking import (
    ChunkingDataHandler,
    ArticleChunkingHandler,
    PostChunkingHandler,
    RepositoryChunkingHandler,
)
from .handlers.embedding import (
    EmbeddingDataHandler,
    ArticleEmbeddingHandler,
    PostEmbeddingHandler,
    RepositoryEmbeddingHandler,
)


class CleaningHandlerFactory:
    """Creates the appropriate cleaning handler for a given data category."""

    @staticmethod
    def create_handler(data_category: DataCategory) -> CleaningDataHandler:
        if data_category == DataCategory.POSTS:
            return PostCleaningHandler()
        elif data_category == DataCategory.ARTICLES:
            return ArticleCleaningHandler()
        elif data_category == DataCategory.REPOSITORIES:
            return RepositoryCleaningHandler()
        else:
            raise ValueError(f"Unsupported data category for cleaning: {data_category}")


class CleaningDispatcher:
    """Routes raw documents to the correct cleaning handler based on content type.

    Usage:
        cleaned_doc = CleaningDispatcher.dispatch(raw_document)
    """

    factory = CleaningHandlerFactory()

    @classmethod
    def dispatch(cls, data_model: Document) -> CleanedDocument:
        data_category = DataCategory(data_model.get_collection_name())
        handler = cls.factory.create_handler(data_category)
        clean_model = handler.clean(data_model)

        logger.info(
            f"Document cleaned successfully. category={data_category} "
            f"content_len={len(clean_model.content)}"
        )

        return clean_model


class ChunkingHandlerFactory:
    """Creates the appropriate chunking handler for a given data category."""

    @staticmethod
    def create_handler(data_category: DataCategory) -> ChunkingDataHandler:
        if data_category == DataCategory.POSTS:
            return PostChunkingHandler()
        elif data_category == DataCategory.ARTICLES:
            return ArticleChunkingHandler()
        elif data_category == DataCategory.REPOSITORIES:
            return RepositoryChunkingHandler()
        else:
            raise ValueError(f"Unsupported data category for chunking: {data_category}")


class ChunkingDispatcher:
    """Routes cleaned documents to the correct chunking handler.

    Usage:
        chunks = ChunkingDispatcher.dispatch(cleaned_document)
    """

    factory = ChunkingHandlerFactory

    @classmethod
    def dispatch(cls, data_model: CleanedDocument) -> list[Chunk]:
        data_category = data_model.get_category()
        handler = cls.factory.create_handler(data_category)
        chunk_models = handler.chunk(data_model)

        logger.info(
            f"Document chunked successfully. num_chunks={len(chunk_models)} "
            f"category={data_category}"
        )

        return chunk_models


class EmbeddingHandlerFactory:
    """Creates the appropriate embedding handler for a given data category."""

    @staticmethod
    def create_handler(data_category: DataCategory) -> EmbeddingDataHandler:
        if data_category == DataCategory.POSTS:
            return PostEmbeddingHandler()
        elif data_category == DataCategory.ARTICLES:
            return ArticleEmbeddingHandler()
        elif data_category == DataCategory.REPOSITORIES:
            return RepositoryEmbeddingHandler()
        else:
            raise ValueError(f"Unsupported data category for embedding: {data_category}")


class EmbeddingDispatcher:
    """Routes chunks to the correct embedding handler.

    Supports both single chunks and batches. All chunks in a batch must
    be of the same data category.

    Usage:
        embedded = EmbeddingDispatcher.dispatch(chunks)  # batch
        embedded = EmbeddingDispatcher.dispatch(single_chunk)  # single
    """

    factory = EmbeddingHandlerFactory

    @classmethod
    def dispatch(
        cls, data_model: Chunk | list[Chunk]
    ) -> EmbeddedChunk | list[EmbeddedChunk]:
        is_list = isinstance(data_model, list)
        if not is_list:
            data_model = [data_model]

        if len(data_model) == 0:
            return []

        data_category = data_model[0].get_category()
        assert all(
            dm.get_category() == data_category for dm in data_model
        ), "All chunks in a batch must be of the same category."

        handler = cls.factory.create_handler(data_category)
        embedded_chunks = handler.embed_batch(data_model)

        if not is_list:
            embedded_chunks = embedded_chunks[0]

        logger.info(f"Data embedded successfully. category={data_category}")

        return embedded_chunks
