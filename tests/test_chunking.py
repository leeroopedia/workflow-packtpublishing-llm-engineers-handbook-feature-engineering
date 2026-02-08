"""Tests for text chunking operations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.operations.chunking import chunk_article


def test_chunk_article_respects_max_length():
    text = "First sentence. " * 100 + "Second sentence. " * 100
    chunks = chunk_article(text, min_length=50, max_length=500)
    for chunk in chunks:
        assert len(chunk) <= 520  # Allow slight overflow from last sentence


def test_chunk_article_discards_short_chunks():
    text = "Short."
    chunks = chunk_article(text, min_length=100, max_length=500)
    assert len(chunks) == 0


def test_chunk_article_preserves_content():
    text = "The quick brown fox jumps over the lazy dog. " * 20
    chunks = chunk_article(text, min_length=50, max_length=300)
    # All chunks combined should contain most of the original content
    combined = " ".join(chunks)
    assert "quick brown fox" in combined


def test_chunk_article_with_questions():
    text = "What is AI? It is artificial intelligence. How does it work? Through algorithms."
    chunks = chunk_article(text, min_length=10, max_length=200)
    assert len(chunks) >= 1


if __name__ == "__main__":
    test_chunk_article_respects_max_length()
    test_chunk_article_discards_short_chunks()
    test_chunk_article_preserves_content()
    test_chunk_article_with_questions()
    print("All chunking tests passed!")
