from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryType(str, Enum):
    SQL = "SQL"
    JPA = "JPA"
    JPQL = "JPQL"
    AUTO = "AUTO"


class IssueCategory(str, Enum):
    N_PLUS_ONE = "N_PLUS_ONE"
    MISSING_COMPOSITE_INDEX = "MISSING_COMPOSITE_INDEX"
    FULL_TABLE_SCAN = "FULL_TABLE_SCAN"
    UNSAFE_JOIN = "UNSAFE_JOIN"
    PAGINATION_BOTTLENECK = "PAGINATION_BOTTLENECK"
    SQL_ANTI_PATTERN = "SQL_ANTI_PATTERN"


class Severity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Citation(BaseModel):
    """Reference to a retrieved schema, JPA entity, or rule chunk in pgvector."""

    doc_id: str = Field(..., description="Unique chunk identifier in pgvector store")
    source_file: str = Field(..., description="Relative knowledge base source path")
    section: str = Field(..., description="Section heading or table/rule identifier")
    relevance_score: float = Field(..., ge=0.0, description="Hybrid RRF/similarity score")


class QueryIssue(BaseModel):
    """Individual performance, correctness, or concurrency diagnostic."""

    category: IssueCategory
    severity: Severity
    title: str = Field(..., min_length=3, max_length=160)
    explanation: str = Field(..., min_length=10)
    clause_or_snippet: str = Field(..., description="Offending query fragment or annotation")
    suggested_fix: str = Field(..., min_length=10)


class ValidationReport(BaseModel):
    """Structured Pydantic v2 validation output returned by InsightMate AI."""

    query_type: Literal["SQL", "JPA", "JPQL"]
    overall_risk: RiskLevel
    is_valid_for_prod: bool
    issues: list[QueryIssue] = Field(default_factory=list)
    rewritten_query: str = Field(..., description="Optimized SQL/JPQL/JPA snippet")
    citations: list[Citation] = Field(default_factory=list)
    provider_mode: str = Field(..., description="mock | openai | bedrock")
    latency_ms: float = Field(..., ge=0.0)
    guardrail_warnings: list[str] = Field(default_factory=list)


class ValidationRequest(BaseModel):
    """Incoming request payload to validate a SQL or JPA/JPQL query."""

    query: str = Field(..., min_length=3, max_length=15000)
    query_type: QueryType = QueryType.AUTO
    context_hint: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional repository method or service context",
    )
    top_k: int = Field(default=5, ge=1, le=15)


class SearchRequest(BaseModel):
    """Search query against the hybrid pgvector + tsvector store."""

    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchHit(BaseModel):
    doc_id: str
    source_file: str
    section: str
    doc_type: str
    content: str
    vector_score: float
    keyword_score: float
    rrf_score: float


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    latency_ms: float


class IngestResponse(BaseModel):
    files_processed: int
    chunks_indexed: int
    embedding_provider: str
    duration_ms: float


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    indexed_chunks: int
    provider_mode: str
    version: str


class SqsBatchResult(BaseModel):
    batchItemFailures: list[dict[str, str]]
    processed_count: int
    results: list[dict[str, Any]]
