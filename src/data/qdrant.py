"""Qdrant connector for storing cleaned documents and embedded chunks.

Provides methods to bulk-insert documents into Qdrant collections,
with automatic collection creation when a collection does not exist.
"""

import os
import uuid
from typing import Any

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http import exceptions as qdrant_exceptions
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from src.domain.cleaned_documents import CleanedDocument
from src.domain.embedded_chunks import EmbeddedChunk
from src.embedding.model import EmbeddingModelSingleton


class QdrantConnector:
    """Manages connections to Qdrant and provides document storage methods.

    Args:
        url: Qdrant server URL.
    """

    def __init__(self, url: str = os.getenv("QDRANT_URL", "http://localhost:6333")) -> None:
        self._client = QdrantClient(url=url)

    def bulk_insert_cleaned(self, documents: list[CleanedDocument], batch_size: int = 4) -> bool:
        """Insert cleaned documents into Qdrant (without vector index).

        Groups documents by their collection name and inserts in batches.

        Args:
            documents: Cleaned documents to insert.
            batch_size: Number of documents per batch.

        Returns:
            True if all insertions succeeded, False otherwise.
        """

        grouped = self._group_by_collection(documents)

        for collection_name, docs in grouped.items():
            self._ensure_collection(collection_name, use_vector_index=False)

            for i in range(0, len(docs), batch_size):
                batch = docs[i : i + batch_size]
                points = [self._cleaned_to_point(doc) for doc in batch]
                try:
                    self._client.upsert(collection_name=collection_name, points=points)
                except Exception:
                    logger.error(f"Failed to insert batch into {collection_name}")
                    return False

            logger.info(f"Inserted {len(docs)} cleaned documents into '{collection_name}'")

        return True

    def bulk_insert_embedded(self, chunks: list[EmbeddedChunk], batch_size: int = 4) -> bool:
        """Insert embedded chunks into Qdrant (with vector index).

        Groups chunks by their collection name and inserts in batches.

        Args:
            chunks: Embedded chunks to insert.
            batch_size: Number of chunks per batch.

        Returns:
            True if all insertions succeeded, False otherwise.
        """

        grouped = self._group_by_collection(chunks)

        for collection_name, docs in grouped.items():
            self._ensure_collection(collection_name, use_vector_index=True)

            for i in range(0, len(docs), batch_size):
                batch = docs[i : i + batch_size]
                points = [self._embedded_to_point(chunk) for chunk in batch]
                try:
                    self._client.upsert(collection_name=collection_name, points=points)
                except Exception:
                    logger.error(f"Failed to insert batch into {collection_name}")
                    return False

            logger.info(f"Inserted {len(docs)} embedded chunks into '{collection_name}'")

        return True

    def _ensure_collection(self, collection_name: str, use_vector_index: bool) -> None:
        """Create a collection if it doesn't already exist."""

        try:
            self._client.get_collection(collection_name)
        except (qdrant_exceptions.UnexpectedResponse, Exception):
            if use_vector_index:
                embedding_size = EmbeddingModelSingleton().embedding_size
                vectors_config = VectorParams(size=embedding_size, distance=Distance.COSINE)
            else:
                vectors_config = VectorParams(size=1, distance=Distance.COSINE)

            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
            )
            logger.info(f"Created collection '{collection_name}' (vector_index={use_vector_index})")

    def _cleaned_to_point(self, doc: CleanedDocument) -> PointStruct:
        """Convert a cleaned document to a Qdrant point (no meaningful vector)."""

        payload = doc.model_dump()
        _id = str(payload.pop("id"))
        # Cleaned docs don't have embeddings; use a dummy vector
        return PointStruct(id=_id, vector=[0.0], payload=self._stringify_uuids(payload))

    def _embedded_to_point(self, chunk: EmbeddedChunk) -> PointStruct:
        """Convert an embedded chunk to a Qdrant point."""

        payload = chunk.model_dump()
        _id = str(payload.pop("id"))
        vector = payload.pop("embedding", [])
        if isinstance(vector, np.ndarray):
            vector = vector.tolist()
        return PointStruct(id=_id, vector=vector or [], payload=self._stringify_uuids(payload))

    def _group_by_collection(self, documents: list[Any]) -> dict[str, list]:
        """Group documents by their collection name."""

        grouped: dict[str, list] = {}
        for doc in documents:
            name = doc.get_collection_name()
            if name not in grouped:
                grouped[name] = []
            grouped[name].append(doc)
        return grouped

    def _stringify_uuids(self, data: dict) -> dict:
        """Convert UUID values to strings for Qdrant payload compatibility."""

        for key, value in data.items():
            if isinstance(value, uuid.UUID):
                data[key] = str(value)
        return data

    def close(self) -> None:
        """Close the Qdrant connection."""
        self._client.close()
