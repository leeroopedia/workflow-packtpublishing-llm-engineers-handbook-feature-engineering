# Feature Engineering Pipeline — LLM Engineers Handbook

> Transform raw crawled documents into cleaned text and vector embeddings for RAG retrieval and fine-tuning dataset generation.

## Overview

### What is this?

This pipeline takes raw documents (articles, social media posts, GitHub repositories) stored in MongoDB and converts them into searchable vector representations in a Qdrant vector database. It handles the full transformation chain: cleaning, chunking, embedding, and loading.

### Why use this?

Building a RAG (Retrieval-Augmented Generation) system requires turning unstructured content into dense vector embeddings that support semantic search. Without this pipeline, you would need to manually:
- Normalize heterogeneous content from different platforms
- Split text into appropriately-sized chunks for each content type
- Generate embeddings and manage vector database collections

This pipeline automates the entire process with content-type-aware strategies for each step.

### When to use this?

Run this pipeline **after** raw documents have been collected into MongoDB (via an upstream ETL/crawling pipeline) and **before** using the data for RAG inference or fine-tuning dataset generation.

**Example use cases:**
- Preparing an author's blog posts, articles, and code repos for a personal RAG assistant
- Building a searchable knowledge base from multi-platform content
- Generating embeddings for downstream fine-tuning data preparation

---

## Quick Start

### Prerequisites

- Python 3.10+
- MongoDB instance with raw documents (populated by upstream ETL)
- Qdrant vector database instance
- ~2GB disk space for the embedding model download

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-packtpublishing-llm-engineers-handbook-feature-engineering.git
cd workflow-packtpublishing-llm-engineers-handbook-feature-engineering
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with default config
python scripts/run_pipeline.py --config config/default.yaml

# Run for specific authors
python scripts/run_pipeline.py --authors "Paul Iusztin" "Maxime Labonne"

# Custom database connections
python scripts/run_pipeline.py \
  --authors "Paul Iusztin" \
  --mongodb-uri mongodb://myhost:27017 \
  --qdrant-url http://myqdrant:6333
```

---

## Project Structure

```
workflow-packtpublishing-llm-engineers-handbook-feature-engineering/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml                    # Pipeline configuration (authors, connections)
├── scripts/
│   └── run_pipeline.py                 # CLI entry point
├── src/
│   ├── pipeline.py                     # Pipeline orchestrator (5-step flow)
│   ├── data/                           # Database connectors
│   │   ├── mongo.py                    # MongoDB: query raw documents
│   │   └── qdrant.py                   # Qdrant: insert cleaned/embedded docs
│   ├── domain/                         # Data models (Pydantic)
│   │   ├── types.py                    # DataCategory enum
│   │   ├── documents.py                # Raw document models (from MongoDB)
│   │   ├── cleaned_documents.py        # Cleaned document models
│   │   ├── chunks.py                   # Text chunk models
│   │   └── embedded_chunks.py          # Embedded chunk models (with vectors)
│   ├── preprocessing/                  # Document transformation logic
│   │   ├── dispatchers.py              # Factory-based routing (Clean/Chunk/Embed)
│   │   ├── handlers/                   # Content-type-specific handlers
│   │   │   ├── cleaning.py             # Post/Article/Repository cleaning
│   │   │   ├── chunking.py             # Post/Article/Repository chunking
│   │   │   └── embedding.py            # Post/Article/Repository embedding
│   │   └── operations/                 # Low-level text operations
│   │       ├── cleaning.py             # Regex-based text normalization
│   │       └── chunking.py             # Token-based and sentence-based splitting
│   └── embedding/                      # Embedding model management
│       └── model.py                    # SentenceTransformer singleton wrapper
└── tests/
    ├── test_cleaning.py                # Cleaning operation tests
    └── test_chunking.py                # Chunking operation tests
```

**Why this structure?**

The repository follows a data processing pipeline pattern with clear separation of concerns:
- **`domain/`** — Pure data models with no logic, defining the shape of data at each stage
- **`preprocessing/`** — Transformation logic organized by operation type (clean → chunk → embed), using the Dispatcher/Factory pattern to handle heterogeneous content types
- **`data/`** — Database access isolated from business logic, making it easy to swap storage backends
- **`scripts/`** — Entry points that wire configuration to the pipeline

---

## Configuration

### YAML Configuration

Edit `config/default.yaml` to configure the pipeline:

```yaml
parameters:
  author_full_names:
    - "Maxime Labonne"
    - "Paul Iusztin"

mongodb:
  uri: mongodb://localhost:27017
  database: llm_twin

qdrant:
  url: http://localhost:6333

embedding:
  model_id: sentence-transformers/all-MiniLM-L6-v2
  device: cpu
```

### Environment Variables

All settings can be overridden via environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `MONGODB_URI` | MongoDB connection string | `mongodb://localhost:27017` |
| `MONGODB_DATABASE` | MongoDB database name | `llm_twin` |
| `QDRANT_URL` | Qdrant server URL | `http://localhost:6333` |
| `EMBEDDING_MODEL_ID` | SentenceTransformer model | `sentence-transformers/all-MiniLM-L6-v2` |
| `EMBEDDING_DEVICE` | Compute device (`cpu`, `cuda`, `mps`) | `cpu` |

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--authors` | Author names to process | From config file |
| `--embedding-batch-size` | Chunks embedded per batch | `10` |
| `--vector-db-batch-size` | Docs per Qdrant insert batch | `4` |
| `--log-level` | Logging verbosity | `INFO` |

---

## Detailed Usage

### Pipeline Steps

The pipeline executes five steps in sequence, with two parallel branches after cleaning:

```
[1] Query MongoDB  →  [2] Clean Documents  →  [3] Load Cleaned → Qdrant
                                            ↘  [4] Chunk & Embed → [5] Load Embedded → Qdrant
```

**Step 1 — Query Data Warehouse:** Fetches raw `ArticleDocument`, `PostDocument`, and `RepositoryDocument` instances from MongoDB, querying all three collections in parallel per author.

**Step 2 — Clean Documents:** Routes each document through the `CleaningDispatcher`, which selects the appropriate handler based on content type. Handlers join content dictionary values and apply regex normalization (remove special characters, collapse whitespace).

**Step 3 — Load Cleaned Docs:** Inserts cleaned documents into Qdrant collections (`cleaned_posts`, `cleaned_articles`, `cleaned_repositories`) without vector indexing. These serve as source material for downstream dataset generation.

**Step 4 — Chunk and Embed:** Each cleaned document is chunked using a content-type-specific strategy, then embedded in batches:
- **Posts**: 250-token chunks, 25-token overlap (token-based)
- **Articles**: 1000–2000 character chunks (sentence-boundary-based)
- **Repositories**: 1500-token chunks, 100-token overlap (token-based)

**Step 5 — Load Embedded Chunks:** Inserts embedded chunks into Qdrant collections (`embedded_posts`, `embedded_articles`, `embedded_repositories`) with cosine similarity vector indexing for RAG retrieval.

### Running with Docker Compose (MongoDB + Qdrant)

If you need local instances of MongoDB and Qdrant:

```bash
# Start services
docker run -d -p 27017:27017 --name mongodb mongo:7
docker run -d -p 6333:6333 --name qdrant qdrant/qdrant:latest

# Run pipeline
python scripts/run_pipeline.py --config config/default.yaml

# Cleanup
docker stop mongodb qdrant && docker rm mongodb qdrant
```

### Verifying Results

After running the pipeline, verify the Qdrant collections:

```bash
# Check collections exist
curl http://localhost:6333/collections

# Check document counts
curl http://localhost:6333/collections/embedded_articles
curl http://localhost:6333/collections/embedded_posts
curl http://localhost:6333/collections/embedded_repositories
```

---

## Development

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test files
python -m pytest tests/test_cleaning.py -v
python -m pytest tests/test_chunking.py -v
```

### Code Style

This project uses standard Python conventions:
- Type hints on all function signatures
- Docstrings with Args/Returns sections
- `loguru` for structured logging

---

## References

- [LLM Engineers Handbook](https://github.com/PacktPublishing/LLM-Engineers-Handbook) — Original source repository
- [Qdrant Documentation](https://qdrant.tech/documentation/) — Vector database docs
- [Sentence Transformers](https://www.sbert.net) — Embedding model library
- [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/) — Text chunking utilities

---

## License

This project is provided for educational purposes as part of the LLM Engineers Handbook workflow series.
