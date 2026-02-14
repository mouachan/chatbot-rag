#!/usr/bin/env python3
"""Standalone script to read markdown, chunk, embed, and store in pgvector.

Used by the Tekton pipeline's chunk-embed-store task to ingest parsed
documents into the RAG database.

Aligned with the normalized schema: documents + chunks (FK document_id).
Tables are created by the PostgreSQL init script, not by this script.
"""

import argparse
import logging
import os
import sys

import psycopg2
from psycopg2.extras import execute_values
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    """Split text into overlapping chunks of approximately chunk_size characters."""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - chunk_overlap
    return chunks


def get_embeddings(client, texts, model, dimensions):
    """Generate embeddings for a list of texts using an OpenAI-compatible API."""
    kwargs = {"input": texts, "model": model}
    if dimensions:
        kwargs["dimensions"] = dimensions
    response = client.embeddings.create(**kwargs)
    return [item.embedding for item in response.data]


def init_db(conn):
    """Verify that the required tables exist (created by the init-db pipeline task)."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT tablename FROM pg_tables
            WHERE schemaname = 'public' AND tablename IN ('documents', 'chunks');
        """)
        tables = [row[0] for row in cur.fetchall()]
        if 'documents' not in tables or 'chunks' not in tables:
            logger.error(
                "Database schema not initialized. "
                "Missing tables: %s",
                [t for t in ['documents', 'chunks'] if t not in tables],
            )
            raise RuntimeError(
                "Database schema not initialized. "
                "The init-db pipeline task should have created 'documents' and 'chunks' tables."
            )
    logger.info("Database schema verified: documents and chunks tables exist")


def store_chunks(conn, doc_name, source_url, source_type, chunks, embeddings, chunk_size, chunk_overlap):
    """Store chunks and their embeddings using the normalized schema.

    1. DELETE existing document by filename + source_type
    2. INSERT into documents
    3. INSERT into chunks with document_id FK
    4. UPDATE documents SET status='completed', chunk_count=N
    """
    with conn.cursor() as cur:
        # Delete existing document (and its chunks via CASCADE) for the same filename + source_type
        cur.execute(
            "DELETE FROM documents WHERE filename = %s AND source_type = %s",
            (doc_name, source_type),
        )
        deleted = cur.rowcount
        if deleted:
            logger.info("Deleted %d existing document(s) for '%s' (%s)", deleted, doc_name, source_type)

        # Insert new document record
        cur.execute(
            """INSERT INTO documents (filename, source_type, source_url, chunk_size, chunk_overlap, status)
               VALUES (%s, %s, %s, %s, %s, 'processing')
               RETURNING id;""",
            (doc_name, source_type, source_url, chunk_size, chunk_overlap),
        )
        document_id = cur.fetchone()[0]
        logger.info("Created document id=%d for '%s'", document_id, doc_name)

        # Insert chunks with embeddings
        values = [
            (document_id, i, chunk, str(emb))
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ]
        execute_values(
            cur,
            """INSERT INTO chunks (document_id, chunk_index, content, embedding)
               VALUES %s""",
            values,
        )

        # Update document status and chunk count
        cur.execute(
            "UPDATE documents SET status = 'completed', chunk_count = %s WHERE id = %s",
            (len(chunks), document_id),
        )
        conn.commit()

    logger.info("Stored %d chunks for document id=%d", len(chunks), document_id)


def main():
    parser = argparse.ArgumentParser(
        description="Chunk, embed, and store a markdown document in pgvector"
    )
    parser.add_argument("--input-file", required=True, help="Path to the markdown file")
    parser.add_argument("--doc-name", required=True, help="Document name for metadata")
    parser.add_argument("--source-url", default="", help="Source URL for metadata")
    parser.add_argument(
        "--chunk-size", type=int, default=1000, help="Chunk size in characters"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=200, help="Overlap between chunks"
    )
    args = parser.parse_args()

    # Read input file
    logger.info("Reading input file: %s", args.input_file)
    with open(args.input_file, "r", encoding="utf-8") as f:
        text = f.read()

    if not text.strip():
        logger.error("Input file is empty")
        sys.exit(1)

    logger.info("Input file size: %d characters", len(text))

    # Chunk text
    chunks = chunk_text(text, args.chunk_size, args.chunk_overlap)
    logger.info(
        "Created %d chunks (size=%d, overlap=%d)",
        len(chunks),
        args.chunk_size,
        args.chunk_overlap,
    )

    # Initialize embedding client
    embedding_endpoint = os.environ.get("EMBEDDING_ENDPOINT")
    embedding_api_key = os.environ.get("EMBEDDING_API_KEY", "dummy")
    embedding_model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    dim_str = os.environ.get("EMBEDDING_DIMENSIONS", "")
    embedding_dimensions = int(dim_str) if dim_str else None

    if not embedding_endpoint:
        logger.error("EMBEDDING_ENDPOINT environment variable is required")
        sys.exit(1)

    client = OpenAI(base_url=embedding_endpoint, api_key=embedding_api_key)

    # Generate embeddings in batches
    batch_size = 32
    all_embeddings = []
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        logger.info("Embedding batch %d/%d", i // batch_size + 1, total_batches)
        embeddings = get_embeddings(client, batch, embedding_model, embedding_dimensions)
        all_embeddings.extend(embeddings)

    logger.info("Generated %d embeddings", len(all_embeddings))

    # Connect to database
    db_host = os.environ.get("DB_HOST", "postgresql")
    db_port = int(os.environ.get("DB_PORT", "5432"))
    db_name = os.environ.get("DB_NAME", "chatbot_rag")
    db_user = os.environ.get("DB_USER", "chatbot_user")
    db_password = os.environ.get("DB_PASSWORD", "")

    logger.info("Connecting to database %s at %s:%d", db_name, db_host, db_port)
    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password,
    )

    try:
        init_db(conn)
        store_chunks(
            conn, args.doc_name, args.source_url, "tekton-pipeline",
            chunks, all_embeddings, args.chunk_size, args.chunk_overlap
        )
        logger.info("Stored %d chunks in database", len(chunks))
    finally:
        conn.close()

    logger.info("Done!")


if __name__ == "__main__":
    main()
