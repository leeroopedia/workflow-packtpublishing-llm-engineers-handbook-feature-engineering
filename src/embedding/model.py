"""Singleton wrapper for SentenceTransformer embedding model.

Ensures the embedding model is loaded exactly once and shared across
all handlers that need to generate vector representations.
"""

import os
import threading
from functools import cached_property
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


class _SingletonMeta(type):
    """Thread-safe singleton metaclass."""

    _instances: dict = {}
    _lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        with cls._lock:
            if cls not in cls._instances:
                cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class EmbeddingModelSingleton(metaclass=_SingletonMeta):
    """Thread-safe singleton for a SentenceTransformer embedding model.

    Loads the model once on first instantiation and reuses it for all
    subsequent embedding requests.

    Args:
        model_id: HuggingFace model identifier for the embedding model.
        device: Device to run the model on ('cpu', 'cuda', 'mps').
        cache_dir: Optional directory to cache downloaded model files.
    """

    def __init__(
        self,
        model_id: str = os.getenv("EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"),
        device: str = os.getenv("EMBEDDING_DEVICE", "cpu"),
        cache_dir: Optional[Path] = None,
    ) -> None:
        self._model_id = model_id
        self._device = device

        self._model = SentenceTransformer(
            self._model_id,
            device=self._device,
            cache_folder=str(cache_dir) if cache_dir else None,
        )
        self._model.eval()

    @property
    def model_id(self) -> str:
        """The HuggingFace model identifier."""
        return self._model_id

    @cached_property
    def embedding_size(self) -> int:
        """Dimensionality of the embedding vectors."""
        dummy_embedding = self._model.encode("")
        return dummy_embedding.shape[0]

    @property
    def max_input_length(self) -> int:
        """Maximum token length the model accepts."""
        return self._model.max_seq_length

    @property
    def tokenizer(self):
        """The model's tokenizer."""
        return self._model.tokenizer

    def __call__(
        self, input_text: str | list[str], to_list: bool = True
    ) -> NDArray[np.float32] | list[float] | list[list[float]]:
        """Generate embeddings for the given text.

        Args:
            input_text: A single string or list of strings to embed.
            to_list: If True, return Python lists instead of numpy arrays.

        Returns:
            Embedding vector(s) as list(s) or numpy array(s).
        """

        try:
            embeddings = self._model.encode(input_text)
        except Exception:
            logger.error(f"Error generating embeddings for model={self._model_id}")
            return [] if to_list else np.array([])

        if to_list:
            embeddings = embeddings.tolist()

        return embeddings
