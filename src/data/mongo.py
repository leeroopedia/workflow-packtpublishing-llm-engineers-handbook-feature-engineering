"""MongoDB connector for querying the raw document data warehouse.

Provides methods to fetch raw documents (articles, posts, repositories)
by author from the MongoDB collections populated by the upstream ETL pipeline.
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from loguru import logger
from pymongo import MongoClient

from src.domain.documents import (
    ArticleDocument,
    Document,
    PostDocument,
    RepositoryDocument,
    UserDocument,
)


class MongoDBConnector:
    """Manages connections to MongoDB and provides document query methods.

    Args:
        uri: MongoDB connection URI.
        database: Database name containing the document collections.
    """

    def __init__(
        self,
        uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        database: str = os.getenv("MONGODB_DATABASE", "llm_twin"),
    ) -> None:
        self._client = MongoClient(uri)
        self._db = self._client[database]

    def get_or_create_user(self, first_name: str, last_name: str) -> UserDocument:
        """Look up an existing user or create one.

        Args:
            first_name: Author's first name.
            last_name: Author's last name.

        Returns:
            UserDocument instance (existing or newly created).
        """

        collection = self._db["users"]
        instance = collection.find_one({"first_name": first_name, "last_name": last_name})
        if instance:
            _id = instance.pop("_id")
            return UserDocument(**instance, id=_id)

        user = UserDocument(first_name=first_name, last_name=last_name)
        doc = user.model_dump()
        doc["_id"] = str(doc.pop("id"))
        for key, value in doc.items():
            if hasattr(value, "hex"):
                doc[key] = str(value)
        collection.insert_one(doc)
        return user

    def query_documents(self, author_full_names: list[str]) -> list[Document]:
        """Query all document types for the given authors.

        Fetches articles, posts, and repositories in parallel using ThreadPoolExecutor.

        Args:
            author_full_names: List of author full names to query for.

        Returns:
            List of all matching Document instances.
        """

        all_documents: list[Document] = []

        for author_full_name in author_full_names:
            logger.info(f"Querying data warehouse for author: {author_full_name}")

            parts = author_full_name.strip().split(" ", 1)
            first_name = parts[0]
            last_name = parts[1] if len(parts) > 1 else ""

            user = self.get_or_create_user(first_name, last_name)
            user_id = str(user.id)

            results = self._fetch_all(user_id)
            for docs in results.values():
                all_documents.extend(docs)

        logger.info(f"Total documents fetched: {len(all_documents)}")
        return all_documents

    def _fetch_all(self, user_id: str) -> dict[str, list[Document]]:
        """Fetch all document types for a user in parallel."""

        with ThreadPoolExecutor() as executor:
            future_to_type = {
                executor.submit(self._fetch_collection, "articles", ArticleDocument, user_id): "articles",
                executor.submit(self._fetch_collection, "posts", PostDocument, user_id): "posts",
                executor.submit(self._fetch_collection, "repositories", RepositoryDocument, user_id): "repositories",
            }

            results: dict[str, list[Document]] = {}
            for future in as_completed(future_to_type):
                doc_type = future_to_type[future]
                try:
                    results[doc_type] = future.result()
                except Exception:
                    logger.exception(f"Failed to fetch {doc_type}")
                    results[doc_type] = []

        return results

    def _fetch_collection(
        self,
        collection_name: str,
        model_class: type[Document],
        user_id: str,
    ) -> list[Document]:
        """Fetch documents from a specific collection for a given user."""

        collection = self._db[collection_name]
        documents = []
        for instance in collection.find({"author_id": user_id}):
            _id = instance.pop("_id")
            try:
                documents.append(model_class(**instance, id=_id))
            except Exception:
                logger.warning(f"Skipping malformed document {_id} in {collection_name}")
        return documents

    def close(self) -> None:
        """Close the MongoDB connection."""
        self._client.close()
