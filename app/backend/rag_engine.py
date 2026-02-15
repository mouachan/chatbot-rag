import json
import logging
import os
from typing import List, Dict, Optional, Tuple

import asyncpg
from openai import AsyncOpenAI

_logger = logging.getLogger(__name__)


class RAGEngine:
    """
    RAG Engine for vector similarity search using pgvector and embedding generation.
    """

    def __init__(self, config: dict):
        self.config = config
        self.pool: Optional[asyncpg.Pool] = None

        # Database config
        self.db_host = config.get("PGVECTOR_HOST", os.getenv("PGVECTOR_HOST", "postgresql"))
        self.db_port = int(config.get("PGVECTOR_PORT", os.getenv("PGVECTOR_PORT", "5432")))
        self.db_name = config.get("PGVECTOR_DB", os.getenv("PGVECTOR_DB", "chatbot_rag"))
        self.db_user = config.get("PGVECTOR_USER", os.getenv("PGVECTOR_USER", "chatbot_user"))
        self.db_password = config.get("PGVECTOR_PASSWORD", os.getenv("PGVECTOR_PASSWORD", ""))

        # Embedding config
        self.embedding_endpoint = config.get(
            "EMBEDDING_ENDPOINT",
            os.getenv("EMBEDDING_ENDPOINT", "http://<your-embedding-endpoint>/v1"),
        )
        self.embedding_model = config.get(
            "EMBEDDING_MODEL",
            os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large"),
        )
        self.embedding_dim = int(config.get("EMBEDDING_DIM", os.getenv("EMBEDDING_DIM", "768")))

        # Embedding client
        self.embedding_client = AsyncOpenAI(
            api_key="EMPTY",
            base_url=self.embedding_endpoint,
        )

    async def initialize(self):
        """Initialize the database connection pool and ensure schema exists."""
        self.pool = await asyncpg.create_pool(
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
            user=self.db_user,
            password=self.db_password,
            min_size=2,
            max_size=10,
        )
        # Verify DB schema is ready (created by PostgreSQL init script)
        async with self.pool.acquire() as conn:
            tables = await conn.fetch(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename IN ('documents', 'chunks');"
            )
            if len(tables) < 2:
                raise RuntimeError("Database schema not initialized. Ensure PostgreSQL init script has run.")
        _logger.info("RAG Engine initialized successfully")

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate an embedding vector for the given text via the embedding API."""
        response = await self.embedding_client.embeddings.create(
            input=text,
            model=self.embedding_model,
        )
        return response.data[0].embedding

    async def search_similar(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """Search for the most similar chunks using cosine similarity."""
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.id, c.content, c.chunk_index, c.metadata,
                       d.filename, d.source_url, d.source_type,
                       1 - (c.embedding <=> $1::vector) AS similarity
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE d.status = 'completed'
                ORDER BY c.embedding <=> $1::vector
                LIMIT $2;
                """,
                embedding_str,
                top_k,
            )
        results = []
        for row in rows:
            results.append({
                "chunk_id": row["id"],
                "content": row["content"],
                "chunk_index": row["chunk_index"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                "filename": row["filename"],
                "source_url": row["source_url"],
                "source_type": row["source_type"],
                "similarity": float(row["similarity"]),
            })
        return results

    async def create_document(
        self,
        filename: str,
        source_type: str,
        source_url: Optional[str] = None,
        mime_type: Optional[str] = None,
        file_size: Optional[int] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> int:
        """Create a document record and return its ID."""
        async with self.pool.acquire() as conn:
            doc_id = await conn.fetchval(
                """
                INSERT INTO documents (filename, source_type, source_url, mime_type, file_size, chunk_size, chunk_overlap)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                RETURNING id;
                """,
                filename,
                source_type,
                source_url,
                mime_type,
                file_size,
                chunk_size,
                chunk_overlap,
            )
        return doc_id

    async def ingest_chunks(self, document_id: int, chunks: List[str], batch_size: int = 10) -> int:
        """Generate embeddings and store chunks for a document, processing in batches."""
        import gc
        total = len(chunks)
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch = chunks[batch_start:batch_end]
            async with self.pool.acquire() as conn:
                for i, chunk_text in enumerate(batch):
                    idx = batch_start + i
                    embedding = await self.generate_embedding(chunk_text)
                    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
                    await conn.execute(
                        """
                        INSERT INTO chunks (document_id, chunk_index, content, embedding)
                        VALUES ($1, $2, $3, $4::vector);
                        """,
                        document_id,
                        idx,
                        chunk_text,
                        embedding_str,
                    )
                    del embedding, embedding_str
            gc.collect()
            _logger.info(f"  Batch {batch_start}-{batch_end}/{total} ingested")

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE documents SET chunk_count = $1, status = 'completed'
                WHERE id = $2;
                """,
                total,
                document_id,
            )
        _logger.info(f"Ingested {total} chunks for document {document_id}")
        return total

    async def list_documents(self) -> List[Dict]:
        """List all ingested documents."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, filename, source_type, source_url, mime_type,
                       file_size, chunk_count, chunk_size, chunk_overlap,
                       ingested_at, status
                FROM documents
                ORDER BY ingested_at DESC;
                """
            )
        return [
            {
                "id": row["id"],
                "filename": row["filename"],
                "source_type": row["source_type"],
                "source_url": row["source_url"],
                "mime_type": row["mime_type"],
                "file_size": row["file_size"],
                "chunk_count": row["chunk_count"],
                "chunk_size": row["chunk_size"],
                "chunk_overlap": row["chunk_overlap"],
                "ingested_at": row["ingested_at"].isoformat() if row["ingested_at"] else None,
                "status": row["status"],
            }
            for row in rows
        ]

    async def delete_document(self, document_id: int) -> bool:
        """Delete a document and its chunks."""
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM documents WHERE id = $1;",
                document_id,
            )
        deleted = result == "DELETE 1"
        if deleted:
            _logger.info(f"Deleted document {document_id}")
        return deleted

    async def get_rag_context(self, query: str, top_k: int = 5) -> Tuple[str, List[Dict], str]:
        """
        Full RAG pipeline: embed query -> search similar chunks -> format context.
        Returns (formatted_context, sources, embedding_model).
        """
        query_embedding = await self.generate_embedding(query)
        results = await self.search_similar(query_embedding, top_k)

        if not results:
            return "", [], self.embedding_model

        context_parts = []
        sources = []
        seen_filenames = set()
        for r in results:
            context_parts.append(f"[Source: {r['filename']}]\n{r['content']}")
            if r["filename"] not in seen_filenames:
                sources.append({
                    "filename": r["filename"],
                    "source_type": r["source_type"],
                    "source_url": r["source_url"],
                    "similarity": r["similarity"],
                })
                seen_filenames.add(r["filename"])

        formatted_context = "\n\n".join(context_parts)
        return formatted_context, sources, self.embedding_model

    async def close(self):
        """Close the connection pool."""
        if self.pool:
            await self.pool.close()
            _logger.info("RAG Engine connection pool closed")
