#!/usr/bin/env python3
"""
Run the Feature Engineering Pipeline.

Transforms raw documents from MongoDB into cleaned text and vector
embeddings stored in Qdrant for RAG retrieval and dataset generation.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --authors "Paul Iusztin" "Maxime Labonne"
    python scripts/run_pipeline.py --help

Environment Variables:
    MONGODB_URI             MongoDB connection string (default: mongodb://localhost:27017)
    MONGODB_DATABASE        MongoDB database name (default: llm_twin)
    QDRANT_URL              Qdrant server URL (default: http://localhost:6333)
    EMBEDDING_MODEL_ID      SentenceTransformer model (default: sentence-transformers/all-MiniLM-L6-v2)
    EMBEDDING_DEVICE        Device for embedding model (default: cpu)
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_pipeline


def setup_logging(level: str = "INFO") -> None:
    """Configure loguru logger."""

    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> | <level>{message}</level>",
        level=level,
    )


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.
    """

    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Feature Engineering Pipeline: transform raw documents into vector embeddings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--authors",
        nargs="+",
        type=str,
        default=None,
        help='Author full names to process (e.g., --authors "Paul Iusztin" "Maxime Labonne")',
    )
    parser.add_argument(
        "--mongodb-uri",
        type=str,
        default=None,
        help="MongoDB connection URI (overrides config/env)",
    )
    parser.add_argument(
        "--mongodb-database",
        type=str,
        default=None,
        help="MongoDB database name (overrides config/env)",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Qdrant server URL (overrides config/env)",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=10,
        help="Number of chunks to embed per batch (default: 10)",
    )
    parser.add_argument(
        "--vector-db-batch-size",
        type=int,
        default=4,
        help="Number of documents per Qdrant insert batch (default: 4)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    # Resolve configuration: CLI args > config file > env vars > defaults
    config = {}
    if args.config:
        config = load_config(args.config)
    elif Path("config/default.yaml").exists() and not args.authors:
        config = load_config("config/default.yaml")

    # Determine authors
    if args.authors:
        author_full_names = args.authors
    elif config.get("parameters", {}).get("author_full_names"):
        author_full_names = config["parameters"]["author_full_names"]
    else:
        logger.error("No authors specified. Use --authors or provide a config file.")
        sys.exit(1)

    # Resolve connection parameters
    mongodb_uri = (
        args.mongodb_uri
        or config.get("mongodb", {}).get("uri")
        or os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    )
    mongodb_database = (
        args.mongodb_database
        or config.get("mongodb", {}).get("database")
        or os.getenv("MONGODB_DATABASE", "llm_twin")
    )
    qdrant_url = (
        args.qdrant_url
        or config.get("qdrant", {}).get("url")
        or os.getenv("QDRANT_URL", "http://localhost:6333")
    )

    logger.info(f"Authors: {author_full_names}")
    logger.info(f"MongoDB: {mongodb_uri}/{mongodb_database}")
    logger.info(f"Qdrant: {qdrant_url}")

    stats = run_pipeline(
        author_full_names=author_full_names,
        mongodb_uri=mongodb_uri,
        mongodb_database=mongodb_database,
        qdrant_url=qdrant_url,
        embedding_batch_size=args.embedding_batch_size,
        vector_db_batch_size=args.vector_db_batch_size,
    )

    logger.info("Pipeline Statistics:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")


if __name__ == "__main__":
    main()
