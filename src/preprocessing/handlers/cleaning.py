"""Cleaning handlers that transform raw documents into cleaned documents.

Each content type has a dedicated handler that joins the raw content
dictionary into a single string, then applies text normalization.
"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from src.domain.documents import ArticleDocument, Document, PostDocument, RepositoryDocument
from src.domain.cleaned_documents import (
    CleanedArticleDocument,
    CleanedDocument,
    CleanedPostDocument,
    CleanedRepositoryDocument,
)
from src.preprocessing.operations import clean_text

DocumentT = TypeVar("DocumentT", bound=Document)
CleanedDocumentT = TypeVar("CleanedDocumentT", bound=CleanedDocument)


class CleaningDataHandler(ABC, Generic[DocumentT, CleanedDocumentT]):
    """Abstract base for content-type-specific cleaning handlers."""

    @abstractmethod
    def clean(self, data_model: DocumentT) -> CleanedDocumentT:
        pass


class PostCleaningHandler(CleaningDataHandler[PostDocument, CleanedPostDocument]):
    """Cleans social media post documents.

    Joins content dict values with ' #### ' separator and applies text normalization.
    """

    def clean(self, data_model: PostDocument) -> CleanedPostDocument:
        return CleanedPostDocument(
            id=data_model.id,
            content=clean_text(" #### ".join(data_model.content.values())),
            platform=data_model.platform,
            author_id=data_model.author_id,
            author_full_name=data_model.author_full_name,
            image=data_model.image if data_model.image else None,
        )


class ArticleCleaningHandler(CleaningDataHandler[ArticleDocument, CleanedArticleDocument]):
    """Cleans blog article documents.

    Filters out empty content values before joining and cleaning.
    """

    def clean(self, data_model: ArticleDocument) -> CleanedArticleDocument:
        valid_content = [content for content in data_model.content.values() if content]

        return CleanedArticleDocument(
            id=data_model.id,
            content=clean_text(" #### ".join(valid_content)),
            platform=data_model.platform,
            link=data_model.link,
            author_id=data_model.author_id,
            author_full_name=data_model.author_full_name,
        )


class RepositoryCleaningHandler(CleaningDataHandler[RepositoryDocument, CleanedRepositoryDocument]):
    """Cleans GitHub repository documents.

    Joins content dict values with ' #### ' separator and applies text normalization.
    """

    def clean(self, data_model: RepositoryDocument) -> CleanedRepositoryDocument:
        return CleanedRepositoryDocument(
            id=data_model.id,
            content=clean_text(" #### ".join(data_model.content.values())),
            platform=data_model.platform,
            name=data_model.name,
            link=data_model.link,
            author_id=data_model.author_id,
            author_full_name=data_model.author_full_name,
        )
