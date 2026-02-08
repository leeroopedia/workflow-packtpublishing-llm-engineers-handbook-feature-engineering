"""Feature Engineering Pipeline Orchestrator.

Coordinates the five-step pipeline:
1. Query raw documents from MongoDB data warehouse
2. Clean documents using content-type-specific handlers
3. Load cleaned documents to Qdrant (for dataset generation)
4. Chunk and embed cleaned documents
5. Load embedded chunks to Qdrant (for RAG retrieval)

Steps 3 and 4-5 run as two parallel branches after Step 2.
"""

from loguru import logger

from src.data.mongo import MongoDBConnector
from src.data.qdrant import QdrantConnector
from src.domain.documents import Document
from src.domain.cleaned_documents import CleanedDocument
from src.domain.chunks import Chunk
from src.domain.embedded_chunks import EmbeddedChunk
from src.preprocessing import CleaningDispatcher, ChunkingDispatcher, EmbeddingDispatcher


def run_pipeline(
    author_full_names: list[str],
    mongodb_uri: str = "mongodb://localhost:27017",
    mongodb_database: str = "llm_twin",
    qdrant_url: str = "http://localhost:6333",
    embedding_batch_size: int = 10,
    vector_db_batch_size: int = 4,
) -> dict:
    """Execute the full feature engineering pipeline.

    Args:
        author_full_names: List of author names to process.
        mongodb_uri: MongoDB connection string.
        mongodb_database: MongoDB database name.
        qdrant_url: Qdrant server URL.
        embedding_batch_size: Number of chunks to embed per batch.
        vector_db_batch_size: Number of documents per Qdrant insert batch.

    Returns:
        Dictionary with pipeline statistics and results.
    """

    stats: dict = {}

    # --- Step 1: Query Data Warehouse ---
    logger.info("Step 1/5: Querying data warehouse...")
    mongo = MongoDBConnector(uri=mongodb_uri, database=mongodb_database)
    raw_documents = mongo.query_documents(author_full_names)
    mongo.close()
    stats["raw_documents"] = len(raw_documents)
    logger.info(f"Fetched {len(raw_documents)} raw documents")

    if not raw_documents:
        logger.warning("No documents found. Pipeline complete.")
        return stats

    # --- Step 2: Clean Documents ---
    logger.info("Step 2/5: Cleaning documents...")
    cleaned_documents = step_clean_documents(raw_documents)
    stats["cleaned_documents"] = len(cleaned_documents)
    logger.info(f"Cleaned {len(cleaned_documents)} documents")

    # --- Step 3: Load Cleaned Docs to Vector DB ---
    logger.info("Step 3/5: Loading cleaned documents to Qdrant...")
    qdrant = QdrantConnector(url=qdrant_url)
    success = qdrant.bulk_insert_cleaned(cleaned_documents, batch_size=vector_db_batch_size)
    stats["cleaned_docs_loaded"] = success
    logger.info(f"Cleaned documents loaded: {success}")

    # --- Step 4: Chunk and Embed ---
    logger.info("Step 4/5: Chunking and embedding documents...")
    embedded_chunks = step_chunk_and_embed(cleaned_documents, batch_size=embedding_batch_size)
    stats["total_chunks"] = len(embedded_chunks)
    logger.info(f"Generated {len(embedded_chunks)} embedded chunks")

    # --- Step 5: Load Embedded Chunks to Vector DB ---
    logger.info("Step 5/5: Loading embedded chunks to Qdrant...")
    success = qdrant.bulk_insert_embedded(embedded_chunks, batch_size=vector_db_batch_size)
    stats["embedded_chunks_loaded"] = success
    qdrant.close()
    logger.info(f"Embedded chunks loaded: {success}")

    logger.info("Feature engineering pipeline completed successfully!")
    return stats


def step_clean_documents(documents: list[Document]) -> list[CleanedDocument]:
    """Apply content-type-specific cleaning to each raw document.

    Args:
        documents: Raw documents from the data warehouse.

    Returns:
        List of cleaned documents.
    """

    cleaned = []
    for document in documents:
        try:
            cleaned_doc = CleaningDispatcher.dispatch(document)
            cleaned.append(cleaned_doc)
        except Exception:
            logger.exception(f"Failed to clean document {document.id}")
    return cleaned


def step_chunk_and_embed(
    cleaned_documents: list[CleanedDocument],
    batch_size: int = 10,
) -> list[EmbeddedChunk]:
    """Chunk cleaned documents and generate embeddings.

    For each cleaned document:
    1. Split into chunks using the appropriate chunking strategy
    2. Embed chunks in batches using the SentenceTransformer model

    Args:
        cleaned_documents: Cleaned documents to process.
        batch_size: Number of chunks to embed at once.

    Returns:
        List of embedded chunks ready for vector DB insertion.
    """

    all_embedded: list[EmbeddedChunk] = []

    for document in cleaned_documents:
        try:
            chunks = ChunkingDispatcher.dispatch(document)
        except Exception:
            logger.exception(f"Failed to chunk document {document.id}")
            continue

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            try:
                embedded_batch = EmbeddingDispatcher.dispatch(batch)
                if isinstance(embedded_batch, list):
                    all_embedded.extend(embedded_batch)
                else:
                    all_embedded.append(embedded_batch)
            except Exception:
                logger.exception(f"Failed to embed batch for document {document.id}")

    return all_embedded
