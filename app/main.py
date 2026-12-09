import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from mangum import Mangum

from app import __version__
from app.config import Settings, get_settings
from app.models import (
    HealthResponse,
    IngestResponse,
    QueryType,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SqsBatchResult,
    ValidationReport,
    ValidationRequest,
)
from app.rag.embeddings import EmbeddingProvider, build_embedding_provider
from app.rag.ingestion import ingest_knowledge_base
from app.rag.store import PgVectorStore
from app.validator.analyzer import QueryValidationPipeline

logger = logging.getLogger("insightmate")


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder: EmbeddingProvider = build_embedding_provider(settings)
        self.store = PgVectorStore(
            database_url=settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
        self.pipeline = QueryValidationPipeline(
            settings=settings,
            store=self.store,
            embedder=self.embedder,
        )


def _ensure_bootstrapped(state: AppState) -> None:
    """Initialize pgvector schema and auto-ingest the knowledge base on cold start if empty."""
    connected, count = state.store.health_check()
    if connected and count == 0:
        files_count, chunks_count, duration_ms = ingest_knowledge_base(
            settings=state.settings,
            store=state.store,
            embedder=state.embedder,
        )
        logger.info(
            "Auto-ingested %d knowledge base files (%d chunks) in %.2f ms",
            files_count,
            chunks_count,
            duration_ms,
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    logging.basicConfig(level=getattr(logging, resolved_settings.log_level.upper(), logging.INFO))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        app_state = AppState(resolved_settings)
        application.state.container = app_state
        try:
            _ensure_bootstrapped(app_state)
        except Exception as exc:
            logger.warning("Startup bootstrap deferred (DB may still be starting): %s", exc)
        yield

    application = FastAPI(
        title="InsightMate AI",
        description="Event-Driven RAG & SQL/JPA Query Validation Pipeline (FastAPI + Mangum + pgvector)",
        version=__version__,
        lifespan=lifespan,
    )

    def _get_state(request: Request) -> AppState:
        container = getattr(request.app.state, "container", None)
        if container is None:
            container = AppState(resolved_settings)
            request.app.state.container = container
        return container

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        state = _get_state(request)
        connected, count = state.store.health_check()
        mode = "mock" if state.settings.mock_llm_mode else state.settings.llm_provider
        return HealthResponse(
            status="ok" if connected else "degraded",
            database_connected=connected,
            indexed_chunks=count,
            provider_mode=mode,
            version=__version__,
        )

    @application.post("/api/v1/ingest", response_model=IngestResponse)
    def ingest(request: Request) -> IngestResponse:
        state = _get_state(request)
        files_count, chunks_count, duration_ms = ingest_knowledge_base(
            settings=state.settings,
            store=state.store,
            embedder=state.embedder,
        )
        return IngestResponse(
            files_processed=files_count,
            chunks_indexed=chunks_count,
            embedding_provider=state.embedder.name,
            duration_ms=duration_ms,
        )

    @application.post("/api/v1/search", response_model=SearchResponse)
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        state = _get_state(request)
        start = time.perf_counter()
        _ensure_bootstrapped(state)
        q_vec = state.embedder.embed_query(payload.query)
        chunks = state.store.hybrid_search(
            query_text=payload.query,
            query_embedding=q_vec,
            top_k=payload.top_k,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return SearchResponse(
            hits=[
                SearchHit(
                    doc_id=c.doc_id,
                    source_file=c.source_file,
                    section=c.section,
                    doc_type=c.doc_type,
                    content=c.content,
                    vector_score=round(c.vector_score, 4),
                    keyword_score=round(c.keyword_score, 4),
                    rrf_score=round(c.rrf_score, 6),
                )
                for c in chunks
            ],
            latency_ms=elapsed_ms,
        )

    @application.post("/api/v1/validate", response_model=ValidationReport)
    def validate_query(payload: ValidationRequest, request: Request) -> ValidationReport:
        state = _get_state(request)
        try:
            _ensure_bootstrapped(state)
            return state.pipeline.validate(
                query=payload.query,
                query_type=payload.query_type,
                context_hint=payload.context_hint,
                top_k=payload.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return application


app = create_app()
handler = Mangum(app, lifespan="auto")


def sqs_handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    """
    AWS Lambda SQS event handler for asynchronous query validation batches.

    Supports partial batch failure reporting (`batchItemFailures`) so poisoned messages
    route cleanly to the Dead-Letter Queue without dropping healthy records.
    """
    settings = get_settings()
    state = AppState(settings)
    _ensure_bootstrapped(state)

    failures: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []

    for record in event.get("Records", []):
        message_id = record.get("messageId", "unknown")
        try:
            body = json.loads(record.get("body", "{}"))
            query = body["query"]
            q_type = QueryType(body.get("query_type", "AUTO"))
            context_hint = body.get("context_hint")
            report = state.pipeline.validate(
                query=query,
                query_type=q_type,
                context_hint=context_hint,
            )
            results.append({"messageId": message_id, "report": report.model_dump(mode="json")})
        except Exception as exc:
            logger.exception("Failed SQS messageId=%s: %s", message_id, exc)
            failures.append({"itemIdentifier": message_id})

    batch_result = SqsBatchResult(
        batchItemFailures=failures,
        processed_count=len(results),
        results=results,
    )
    return batch_result.model_dump()
