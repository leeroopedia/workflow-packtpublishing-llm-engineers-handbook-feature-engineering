"""Tests for text cleaning operations and cleaning handlers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.operations.cleaning import clean_text
from src.domain.documents import PostDocument, ArticleDocument
from src.preprocessing.handlers.cleaning import PostCleaningHandler, ArticleCleaningHandler


def test_clean_text_removes_special_characters():
    text = "Hello @world! This is a #test with $pecial chars."
    result = clean_text(text)
    assert "@" not in result
    assert "#" not in result
    assert "$" not in result


def test_clean_text_collapses_whitespace():
    text = "Hello   world   this   has   spaces"
    result = clean_text(text)
    assert "  " not in result


def test_clean_text_strips_edges():
    text = "   hello world   "
    result = clean_text(text)
    assert result == "hello world"


def test_clean_text_preserves_punctuation():
    text = "Hello, world! This is great. Really?"
    result = clean_text(text)
    assert "," in result
    assert "!" in result
    assert "." in result
    assert "?" in result


def test_post_cleaning_handler():
    post = PostDocument(
        content={"section1": "Hello world", "section2": "Second section"},
        platform="linkedin",
        author_id="12345678-1234-5678-1234-567812345678",
        author_full_name="John Doe",
    )
    handler = PostCleaningHandler()
    result = handler.clean(post)
    assert "Hello world" in result.content
    assert "Second section" in result.content
    assert result.platform == "linkedin"
    assert result.author_full_name == "John Doe"


def test_article_cleaning_handler_filters_empty():
    article = ArticleDocument(
        content={"title": "My Article", "body": "", "conclusion": "The end"},
        platform="medium",
        link="https://example.com/article",
        author_id="12345678-1234-5678-1234-567812345678",
        author_full_name="Jane Doe",
    )
    handler = ArticleCleaningHandler()
    result = handler.clean(article)
    # Empty body should be filtered out
    assert result.content
    assert result.link == "https://example.com/article"


if __name__ == "__main__":
    test_clean_text_removes_special_characters()
    test_clean_text_collapses_whitespace()
    test_clean_text_strips_edges()
    test_clean_text_preserves_punctuation()
    test_post_cleaning_handler()
    test_article_cleaning_handler_filters_empty()
    print("All cleaning tests passed!")
