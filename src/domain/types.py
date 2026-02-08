"""Data category enumeration for document routing."""

from enum import StrEnum


class DataCategory(StrEnum):
    """Categories of content flowing through the pipeline.

    Used by dispatchers to route documents to the correct handler
    for cleaning, chunking, and embedding operations.
    """

    POSTS = "posts"
    ARTICLES = "articles"
    REPOSITORIES = "repositories"
