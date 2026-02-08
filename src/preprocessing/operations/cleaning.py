"""Text cleaning utilities.

Applies regex-based normalization to standardize text content:
removes non-word characters (except punctuation), collapses whitespace,
and strips leading/trailing spaces.
"""

import re


def clean_text(text: str) -> str:
    """Clean and normalize raw text content.

    Args:
        text: Raw text to clean.

    Returns:
        Normalized text with special characters removed and whitespace collapsed.
    """

    text = re.sub(r"[^\w\s.,!?]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()
