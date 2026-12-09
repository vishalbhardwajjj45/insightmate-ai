from dataclasses import dataclass

from pgvector.psycopg import register_vector
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, MetaData, String, Table, Text, create_engine, func, text
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.engine import Engine
from sqlalchemy.event import listens_for

from app.rag.chunker import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    source_file: str
    section: str
    doc_type: str
    content: str
    vector_score: float
    keyword_score: float
    rrf_score: float


class PgVectorStore:
    """
    Hybrid vector + full-text PostgreSQL store powered by pgvector and TSVECTOR GIN indexes.

    Combines dense cosine similarity (`<=>`) and sparse lexical ranking (`ts_rank_cd`) via
    Reciprocal Rank Fusion (RRF) inside a single SQL query.
    """

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        self._database_url = database_url
        self._embedding_dim = embedding_dim
        self._engine: Engine = create_engine(database_url, pool_pre_ping=True)

        @listens_for(self._engine, "connect")
        def _on_connect(dbapi_connection, _connection_record) -> None:
            try:
                register_vector(dbapi_connection)
            except Exception:
                # Extension may not be created yet on initial connection; ensure_schema() registers it.
                pass

        self._metadata = MetaData()
        self._table = Table(
            "rag_chunks",
            self._metadata,
            Column("doc_id", String(128), primary_key=True),
            Column("source_file", String(256), nullable=False),
            Column("section", String(256), nullable=False),
            Column("doc_type", String(64), nullable=False),
            Column("content", Text, nullable=False),
            Column("embedding", Vector(embedding_dim), nullable=False),
            Column("search_vector", TSVECTOR),
            Column("updated_at", DateTime(timezone=True), server_default=func.now()),
        )

    def ensure_schema(self) -> None:
        """Create pgvector extension, rag_chunks table, and vector + GIN indexes."""
        with self._engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            if conn.connection and conn.connection.driver_connection:
                register_vector(conn.connection.driver_connection)
            conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        doc_id VARCHAR(128) PRIMARY KEY,
                        source_file VARCHAR(256) NOT NULL,
                        section VARCHAR(256) NOT NULL,
                        doc_type VARCHAR(64) NOT NULL,
                        content TEXT NOT NULL,
                        embedding vector({self._embedding_dim}) NOT NULL,
                        search_vector TSVECTOR GENERATED ALWAYS AS (
                            to_tsvector('english', coalesce(section, '') || ' ' || coalesce(content, ''))
                        ) STORED,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_rag_chunks_fts "
                    "ON rag_chunks USING GIN (search_vector)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw "
                    "ON rag_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )

    def health_check(self) -> tuple[bool, int]:
        """Verify DB connectivity and return current indexed chunk count."""
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                exists = conn.execute(
                    text("SELECT to_regclass('public.rag_chunks') IS NOT NULL")
                ).scalar()
                if not exists:
                    return True, 0
                count = conn.execute(text("SELECT COUNT(*) FROM rag_chunks")).scalar_one()
                return True, int(count)
        except Exception:
            return False, 0

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Idempotently upsert document chunks and their vector embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not chunks:
            return 0

        self.ensure_schema()
        upsert_sql = text(
            """
            INSERT INTO rag_chunks (doc_id, source_file, section, doc_type, content, embedding, updated_at)
            VALUES (:doc_id, :source_file, :section, :doc_type, :content, :embedding, NOW())
            ON CONFLICT (doc_id) DO UPDATE SET
                source_file = EXCLUDED.source_file,
                section = EXCLUDED.section,
                doc_type = EXCLUDED.doc_type,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                updated_at = NOW()
            """
        )

        with self._engine.begin() as conn:
            for chunk, vec in zip(chunks, embeddings, strict=True):
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                conn.execute(
                    upsert_sql,
                    {
                        "doc_id": chunk.doc_id,
                        "source_file": chunk.source_file,
                        "section": chunk.section,
                        "doc_type": chunk.doc_type,
                        "content": chunk.content,
                        "embedding": vec_literal,
                    },
                )
        return len(chunks)

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """
        Execute hybrid dense-vector + sparse-keyword retrieval with Reciprocal Rank Fusion (RRF).
        """
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
        candidate_limit = max(top_k * 3, 15)

        rrf_sql = text(
            """
            WITH q AS (
                SELECT
                    CAST(:qvec AS vector) AS emb,
                    websearch_to_tsquery('english', :qtext) AS tsq
            ),
            vector_candidates AS (
                SELECT
                    c.doc_id,
                    GREATEST(0.0, 1.0 - (c.embedding <=> q.emb)) AS vector_score,
                    ROW_NUMBER() OVER (ORDER BY c.embedding <=> q.emb ASC) AS vec_rank
                FROM rag_chunks c, q
                ORDER BY c.embedding <=> q.emb ASC
                LIMIT :candidate_limit
            ),
            keyword_candidates AS (
                SELECT
                    c.doc_id,
                    ts_rank_cd(c.search_vector, q.tsq) AS keyword_score,
                    ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.search_vector, q.tsq) DESC) AS kw_rank
                FROM rag_chunks c, q
                WHERE c.search_vector @@ q.tsq
                ORDER BY keyword_score DESC
                LIMIT :candidate_limit
            ),
            fused AS (
                SELECT
                    COALESCE(v.doc_id, k.doc_id) AS doc_id,
                    COALESCE(v.vector_score, 0.0) AS vector_score,
                    COALESCE(k.keyword_score, 0.0) AS keyword_score,
                    (
                        COALESCE(1.0 / (60.0 + v.vec_rank), 0.0)
                        + COALESCE(1.0 / (60.0 + k.kw_rank), 0.0)
                    ) AS rrf_score
                FROM vector_candidates v
                FULL OUTER JOIN keyword_candidates k ON v.doc_id = k.doc_id
            )
            SELECT
                c.doc_id,
                c.source_file,
                c.section,
                c.doc_type,
                c.content,
                f.vector_score,
                f.keyword_score,
                f.rrf_score
            FROM fused f
            JOIN rag_chunks c ON c.doc_id = f.doc_id
            ORDER BY f.rrf_score DESC, f.vector_score DESC
            LIMIT :top_k
            """
        )

        with self._engine.connect() as conn:
            rows = conn.execute(
                rrf_sql,
                {
                    "qvec": vec_literal,
                    "qtext": query_text,
                    "candidate_limit": candidate_limit,
                    "top_k": top_k,
                },
            ).mappings()
            return [
                RetrievedChunk(
                    doc_id=row["doc_id"],
                    source_file=row["source_file"],
                    section=row["section"],
                    doc_type=row["doc_type"],
                    content=row["content"],
                    vector_score=float(row["vector_score"]),
                    keyword_score=float(row["keyword_score"]),
                    rrf_score=float(row["rrf_score"]),
                )
                for row in rows
            ]
