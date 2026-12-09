import time
from pathlib import Path

from app.config import Settings
from app.rag.chunker import DocumentChunk, chunk_file
from app.rag.embeddings import EmbeddingProvider
from app.rag.store import PgVectorStore


def collect_knowledge_base_files(kb_dir: Path) -> list[Path]:
    """Collect all .sql and .md knowledge base files sorted deterministically."""
    if not kb_dir.exists():
        return []
    files = [
        p
        for p in kb_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".sql", ".md"}
    ]
    return sorted(files)


def ingest_knowledge_base(
    settings: Settings,
    store: PgVectorStore,
    embedder: EmbeddingProvider,
    kb_dir: Path | None = None,
) -> tuple[int, int, float]:
    """Chunk, embed, and upsert all schema/JPA/rule documents into pgvector."""
    start = time.perf_counter()
    target_dir = kb_dir or settings.knowledge_base_dir
    files = collect_knowledge_base_files(target_dir)

    all_chunks: list[DocumentChunk] = []
    for path in files:
        all_chunks.extend(
            chunk_file(
                file_path=path,
                base_dir=target_dir,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        )

    if all_chunks:
        embeddings = embedder.embed_documents([c.content for c in all_chunks])
        store.upsert_chunks(all_chunks, embeddings)

    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return len(files), len(all_chunks), duration_ms
