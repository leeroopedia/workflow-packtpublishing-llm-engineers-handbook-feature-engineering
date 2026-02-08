"""Text chunking utilities.

Provides two chunking strategies:

1. Token-based chunking (chunk_text): Uses RecursiveCharacterTextSplitter for initial
   paragraph-level splits, then SentenceTransformersTokenTextSplitter for precise
   token-level chunking that respects the embedding model's max input length.

2. Semantic sentence-based chunking (chunk_article): Splits on sentence boundaries
   and groups sentences into chunks within configurable min/max character length bounds.
"""

import re

from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_input_length: int = 256,
) -> list[str]:
    """Split text into token-aware chunks.

    First splits by paragraph boundaries, then applies token-level splitting
    to ensure each chunk fits within the embedding model's token limit.

    Args:
        text: Input text to chunk.
        chunk_size: Maximum character size for initial paragraph splitting.
        chunk_overlap: Token overlap between consecutive chunks.
        model_id: SentenceTransformer model ID for tokenization.
        max_input_length: Maximum number of tokens per chunk.

    Returns:
        List of text chunks.
    """

    character_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n"], chunk_size=chunk_size, chunk_overlap=0
    )
    text_split_by_characters = character_splitter.split_text(text)

    token_splitter = SentenceTransformersTokenTextSplitter(
        chunk_overlap=chunk_overlap,
        tokens_per_chunk=max_input_length,
        model_name=model_id,
    )
    chunks_by_tokens = []
    for section in text_split_by_characters:
        chunks_by_tokens.extend(token_splitter.split_text(section))

    return chunks_by_tokens


def chunk_article(text: str, min_length: int = 1000, max_length: int = 2000) -> list[str]:
    """Split text into chunks at sentence boundaries.

    Groups consecutive sentences into chunks that respect the min/max
    character length constraints. Chunks shorter than min_length are discarded.

    Args:
        text: Input text to chunk.
        min_length: Minimum character length for a chunk to be retained.
        max_length: Maximum character length before starting a new chunk.

    Returns:
        List of text chunks, each containing one or more complete sentences.
    """

    sentences = re.split(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s", text)

    extracts = []
    current_chunk = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(current_chunk) + len(sentence) <= max_length:
            current_chunk += sentence + " "
        else:
            if len(current_chunk) >= min_length:
                extracts.append(current_chunk.strip())
            current_chunk = sentence + " "

    if len(current_chunk) >= min_length:
        extracts.append(current_chunk.strip())

    return extracts
