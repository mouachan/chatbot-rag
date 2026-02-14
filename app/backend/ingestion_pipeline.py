"""
Batch ingestion pipeline for AI Act and related regulatory documents.

Usage:
    python ingestion_pipeline.py [--config CONFIG_FILE]

This script downloads and ingests EU AI Act documents from EUR-Lex
into the pgvector database for RAG retrieval.
"""

import argparse
import asyncio
import json
import logging
import os
import sys

from dotenv import load_dotenv

from document_processor import DocumentProcessor
from rag_engine import RAGEngine

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:\t%(name)s - %(message)s",
)
_logger = logging.getLogger(__name__)

# Default documents to ingest (single document to avoid OOM)
DEFAULT_SOURCES = [
    {
        "name": "EU AI Act (Regulation 2024/1689)",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R1689",
        "description": "Regulation (EU) 2024/1689 - Artificial Intelligence Act",
    },
]


async def ingest_url(
    rag_engine: RAGEngine,
    processor: DocumentProcessor,
    source: dict,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> bool:
    """Ingest a single URL source."""
    name = source["name"]
    url = source["url"]
    _logger.info(f"Processing: {name}")
    _logger.info(f"  URL: {url}")

    try:
        # Parse URL content
        text = await processor.parse_url(url)
        if not text or len(text.strip()) < 100:
            _logger.warning(f"  Skipping {name}: extracted text too short ({len(text)} chars)")
            return False

        _logger.info(f"  Extracted {len(text)} characters")

        # Chunk the text
        chunks = processor.chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        _logger.info(f"  Created {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")

        # Create document record
        doc_id = await rag_engine.create_document(
            filename=name,
            source_type="url",
            source_url=url,
            mime_type="text/html",
            file_size=len(text),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Ingest chunks with embeddings
        count = await rag_engine.ingest_chunks(doc_id, chunks)
        _logger.info(f"  Successfully ingested {count} chunks for document ID {doc_id}")
        return True

    except Exception as e:
        _logger.error(f"  Failed to ingest {name}: {e}")
        return False


async def main():
    parser = argparse.ArgumentParser(description="RAG Ingestion Pipeline")
    parser.add_argument("--config", type=str, help="Path to config JSON file")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in characters")
    parser.add_argument("--sources-file", type=str, help="Path to JSON file with sources to ingest")
    args = parser.parse_args()

    # Load config
    config = {**os.environ}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            config.update(json.load(f))

    # Load sources
    sources = DEFAULT_SOURCES
    if args.sources_file and os.path.exists(args.sources_file):
        with open(args.sources_file, "r") as f:
            sources = json.load(f)

    # Initialize
    rag_engine = RAGEngine(config)
    processor = DocumentProcessor()

    try:
        await rag_engine.initialize()
        _logger.info("RAG Engine initialized")

        success_count = 0
        fail_count = 0

        for source in sources:
            ok = await ingest_url(
                rag_engine,
                processor,
                source,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
            )
            if ok:
                success_count += 1
            else:
                fail_count += 1

        _logger.info(f"Ingestion complete: {success_count} succeeded, {fail_count} failed")

    finally:
        await rag_engine.close()


if __name__ == "__main__":
    asyncio.run(main())
