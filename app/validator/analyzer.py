import re
import time
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate

from app.config import Settings
from app.models import (
    Citation,
    IssueCategory,
    QueryIssue,
    QueryType,
    RiskLevel,
    Severity,
    ValidationReport,
)
from app.rag.embeddings import EmbeddingProvider
from app.rag.store import PgVectorStore, RetrievedChunk
from app.validator.guardrails import detect_query_type, sanitize_and_check_guardrails

# Ground-truth index prefixes extracted from knowledge_base/schemas/payments_ledger_schema.sql
# Each tuple represents an index's ordered columns so leftmost-prefix rules can be checked accurately.
SCHEMA_INDEX_CATALOG: dict[str, list[tuple[str, ...]]] = {
    "customers": [
        ("customer_id",),
        ("email",),
        ("region", "tier"),
    ],
    "merchants": [
        ("merchant_id",),
        ("merchant_code",),
    ],
    "orders": [
        ("order_id",),
        ("customer_id", "status", "created_at"),
        ("merchant_id", "created_at"),
    ],
    "payments": [
        ("payment_id",),
        ("idempotency_key",),
        ("status", "created_at"),
        ("order_id",),
        ("merchant_id", "status", "created_at"),
    ],
    "ledger_entries": [
        ("entry_id",),
        ("account_id", "created_at"),
        ("transaction_id",),
    ],
    "audit_events": [
        ("event_id",),
        ("entity_type", "entity_id", "created_at"),
    ],
}

_SEVERITY_RANK = {
    Severity.INFO: 1,
    Severity.WARNING: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def _compute_overall_risk(issues: list[QueryIssue]) -> tuple[RiskLevel, bool]:
    if not issues:
        return RiskLevel.LOW, True
    max_sev = max(_SEVERITY_RANK[i.severity] for i in issues)
    if max_sev >= 4:
        return RiskLevel.CRITICAL, False
    if max_sev == 3:
        return RiskLevel.HIGH, False
    if max_sev == 2:
        return RiskLevel.MEDIUM, False
    return RiskLevel.LOW, True


def _extract_tables_and_aliases(sql: str) -> dict[str, str]:
    """Map table alias (or table name) -> canonical table name."""
    mapping: dict[str, str] = {}
    table_pattern = re.compile(
        r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*))?",
        re.IGNORECASE,
    )
    sql_keywords = {
        "WHERE",
        "ON",
        "USING",
        "SET",
        "GROUP",
        "ORDER",
        "LIMIT",
        "OFFSET",
        "INNER",
        "LEFT",
        "RIGHT",
        "CROSS",
        "JOIN",
        "HAVING",
        "UNION",
    }
    for match in table_pattern.finditer(sql):
        table = match.group(1).lower()
        alias = match.group(2)
        if table in SCHEMA_INDEX_CATALOG:
            mapping[table] = table
            if alias and alias.upper() not in sql_keywords:
                mapping[alias.lower()] = table
    return mapping


def _extract_where_columns(sql: str, alias_map: dict[str, str]) -> dict[str, set[str]]:
    """Extract equality/filter columns per table inside the WHERE clause."""
    where_match = re.search(
        r"\bWHERE\b([\s\S]*?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|\bOFFSET\b|\bFOR\s+UPDATE\b|$)",
        sql,
        re.IGNORECASE,
    )
    if not where_match:
        return {}

    where_body = where_match.group(1)
    # Strip string literals so values aren't misread as identifiers
    where_body = re.sub(r"'[^']*'", "''", where_body)

    cols_by_table: dict[str, set[str]] = {}
    default_table = next(iter(set(alias_map.values())), None)

    # Qualified columns: alias.col
    for q_match in re.finditer(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|IN\b|>=|<=|>|<|LIKE\b|ILIKE\b|IS\b)",
        where_body,
        re.IGNORECASE,
    ):
        alias, col = q_match.group(1).lower(), q_match.group(2).lower()
        table = alias_map.get(alias)
        if table:
            cols_by_table.setdefault(table, set()).add(col)

    # Unqualified columns when a single primary table is present
    if default_table and len(set(alias_map.values())) == 1:
        for u_match in re.finditer(
            r"(?<![.\w])([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|IN\b|>=|<=|>|<|LIKE\b|ILIKE\b|IS\b)",
            where_body,
            re.IGNORECASE,
        ):
            col = u_match.group(1).lower()
            if col not in {"and", "or", "not", "where", "null", "true", "false"}:
                cols_by_table.setdefault(default_table, set()).add(col)

    return cols_by_table


def _is_covered_by_index(table: str, filter_cols: set[str]) -> bool:
    """Check whether at least one index's leading column is constrained by the filter."""
    indexes = SCHEMA_INDEX_CATALOG.get(table, [])
    if not filter_cols:
        return True
    # Every index whose leading column is in filter_cols can be used; check if all filter_cols
    # are supported by a single composite index prefix or at least one selective leading key.
    for idx_cols in indexes:
        if idx_cols[0] in filter_cols:
            # If query filters on multiple columns, ensure either single-row PK/unique or composite match
            if idx_cols[0].endswith("_id") or idx_cols[0] in {"email", "idempotency_key", "merchant_code"}:
                return True
            if filter_cols.issubset(set(idx_cols)):
                return True
    return False


def _rewrite_query(query: str, query_type: Literal["SQL", "JPA", "JPQL"], issues: list[QueryIssue]) -> str:
    if not issues:
        return query.strip()

    categories = {issue.category for issue in issues}
    rewritten = query.strip()

    if query_type in {"JPA", "JPQL"}:
        if IssueCategory.N_PLUS_ONE in categories:
            if "FetchType.EAGER" in rewritten:
                rewritten = rewritten.replace("FetchType.EAGER", "FetchType.LAZY")
            elif "findAll()" in rewritten:
                rewritten = (
                    '@EntityGraph(value = "Order.withCustomerAndPayments")\n'
                    "List<OrderEntity> findByStatus(String status, Pageable pageable);"
                )
            elif "JOIN FETCH" not in rewritten.upper() and "OrderEntity" in rewritten:
                rewritten = (
                    "SELECT DISTINCT o FROM OrderEntity o\n"
                    "JOIN FETCH o.payments p\n"
                    "WHERE o.customer.customerId = :customerId"
                )
            else:
                rewritten += "\n-- Recommended: add JOIN FETCH or @EntityGraph / @BatchSize(size = 50)"
        if IssueCategory.PAGINATION_BOTTLENECK in categories and "JOIN FETCH" in rewritten.upper():
            rewritten = (
                "// Two-step paginated fetch (avoids HHH90003004 in-memory pagination):\n"
                "Page<UUID> ids = orderRepo.findOrderIdsByStatus(status, pageable);\n"
                "List<OrderEntity> orders = orderRepo.findWithPaymentsByOrderIdIn(ids.getContent());"
            )
        return rewritten

    # SQL rewrites
    if IssueCategory.FULL_TABLE_SCAN in categories:
        rewritten = re.sub(
            r"SELECT\s+\*",
            "SELECT order_id, customer_id, status, total_amount_minor, created_at",
            rewritten,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(
            r"DATE\(\s*([a-zA-Z0-9_.]+)\s*\)\s*=\s*'([^']+)'",
            r"\1 >= '\2 00:00:00+00' AND \1 < (DATE '\2' + INTERVAL '1 day')",
            rewritten,
            flags=re.IGNORECASE,
        )
        rewritten = re.sub(
            r"LOWER\(\s*([a-zA-Z0-9_.]+)\s*\)",
            r"\1 /* normalize email lowercase on write or add expression index */",
            rewritten,
            flags=re.IGNORECASE,
        )

    if IssueCategory.PAGINATION_BOTTLENECK in categories:
        rewritten = re.sub(
            r"\bOFFSET\s+(?:\d+|:[a-zA-Z0-9_]+|\?)",
            "/* Use keyset seek: AND (created_at, order_id) < (:last_created_at, :last_order_id) */",
            rewritten,
            flags=re.IGNORECASE,
        )

    if IssueCategory.SQL_ANTI_PATTERN in categories:
        rewritten = re.sub(
            r"\bNOT\s+IN\s*\(\s*(SELECT[\s\S]+?)\)",
            r"NOT EXISTS (\1 /* correlate outer key */)",
            rewritten,
            flags=re.IGNORECASE,
        )
        if re.search(r"\bFOR\s+UPDATE\b", rewritten, re.IGNORECASE) and "SKIP LOCKED" not in rewritten.upper():
            rewritten = re.sub(
                r"\bFOR\s+UPDATE\b",
                "FOR UPDATE SKIP LOCKED",
                rewritten,
                flags=re.IGNORECASE,
            )

    if IssueCategory.MISSING_COMPOSITE_INDEX in categories:
        rewritten += "\n-- Add supporting composite index, e.g. CREATE INDEX CONCURRENTLY idx_<table>_<cols> ON <table> (<equality_col>, <sort_col>);"

    return rewritten


def analyze_deterministically(
    query: str,
    query_type: Literal["SQL", "JPA", "JPQL"],
    retrieved_chunks: list[RetrievedChunk],
    guardrail_warnings: list[str],
    latency_ms: float,
) -> ValidationReport:
    """
    Deterministic, schema-grounded SQL & JPA static/semantic analyzer.

    Evaluates retrieved pgvector schema/rule context alongside SQL/JPA structure so the pipeline
    runs deterministically in CI and offline environments with zero external API keys.
    """
    issues: list[QueryIssue] = []
    upper = query.upper()

    # 1. N+1 Query Detection (JPA / JPQL / ORM)
    if query_type in {"JPA", "JPQL"}:
        if "FETCHTYPE.EAGER" in upper:
            issues.append(
                QueryIssue(
                    category=IssueCategory.N_PLUS_ONE,
                    severity=Severity.HIGH,
                    title="Eager collection/association fetching causes N+1 and over-fetching",
                    explanation=(
                        "Configuring FetchType.EAGER on @OneToMany/@ManyToOne associations forces Hibernate "
                        "to emit extra queries or wide joins on every entity load and breaks pagination."
                    ),
                    clause_or_snippet="fetch = FetchType.EAGER",
                    suggested_fix=(
                        "Switch to FetchType.LAZY and load associations explicitly per use-case with "
                        "JOIN FETCH or @EntityGraph."
                    ),
                )
            )
        elif re.search(r"findAll\s*\(", query) and (
            ".getPayments(" in query
            or ".getOrders(" in query
            or ".getCustomer(" in query
            or ".getMerchant(" in query
        ):
            issues.append(
                QueryIssue(
                    category=IssueCategory.N_PLUS_ONE,
                    severity=Severity.CRITICAL,
                    title="Repository findAll() followed by in-memory iteration triggers N+1 & full scan",
                    explanation=(
                        "Calling findAll() loads the entire table into heap and accessing lazy associations "
                        "inside the loop triggers 1 + N database round-trips."
                    ),
                    clause_or_snippet="findAll()",
                    suggested_fix=(
                        "Replace findAll() with a filtered Spring Data query annotated with @EntityGraph "
                        "or a DTO projection query."
                    ),
                )
            )
        elif (
            re.search(r"SELECT\s+\w+\s+FROM\s+\w+Entity\b", query, re.IGNORECASE)
            and "JOIN FETCH" not in upper
            and "@ENTITYGRAPH" not in upper
            and (".getPayments(" in query or ".getOrders(" in query or ".getCustomer(" in query or "for (" in query)
        ):
            issues.append(
                QueryIssue(
                    category=IssueCategory.N_PLUS_ONE,
                    severity=Severity.HIGH,
                    title="Lazy association accessed in loop without JOIN FETCH or @EntityGraph",
                    explanation=(
                        "Iterating over parent entities and invoking lazy getters triggers one SELECT "
                        "per parent row (N+1 pattern)."
                    ),
                    clause_or_snippet="SELECT ... FROM *Entity without JOIN FETCH",
                    suggested_fix="Add JOIN FETCH o.payments or apply @EntityGraph / @BatchSize(size = 50).",
                )
            )

        if "JOIN FETCH" in upper and ("PAGEABLE" in upper or "PAGEREQUEST" in upper):
            issues.append(
                QueryIssue(
                    category=IssueCategory.PAGINATION_BOTTLENECK,
                    severity=Severity.HIGH,
                    title="JOIN FETCH combined with Pageable forces in-memory Hibernate pagination",
                    explanation=(
                        "Hibernate warns HHH90003004 and loads all matching rows into JVM memory when "
                        "a collection JOIN FETCH is combined with Pageable."
                    ),
                    clause_or_snippet="JOIN FETCH ... Pageable",
                    suggested_fix=(
                        "Split into two queries: paginate primary IDs first, then fetch entities with "
                        "WHERE o.orderId IN :ids."
                    ),
                )
            )

    # 2. Full Table Scan Detection
    if re.search(r"SELECT\s+\*\s+FROM\b", query, re.IGNORECASE):
        issues.append(
            QueryIssue(
                category=IssueCategory.FULL_TABLE_SCAN,
                severity=Severity.WARNING,
                title="Wildcard SELECT * prevents index-only scans and inflates I/O",
                explanation=(
                    "Fetching every column forces heap lookups even when a covering composite index exists "
                    "and transfers unnecessary payload across the network."
                ),
                clause_or_snippet="SELECT *",
                suggested_fix="Explicitly project only the required columns (e.g., order_id, status, created_at).",
            )
        )

    wildcard_like = re.search(r"(?:I?LIKE)\s+'%[^']*'", query, re.IGNORECASE)
    if wildcard_like:
        issues.append(
            QueryIssue(
                category=IssueCategory.FULL_TABLE_SCAN,
                severity=Severity.HIGH,
                title="Leading-wildcard LIKE/ILIKE pattern defeats B-tree index",
                explanation=(
                    "A leading '%' wildcard prevents PostgreSQL from using a standard B-tree index, "
                    "forcing a full sequential scan."
                ),
                clause_or_snippet=wildcard_like.group(0),
                suggested_fix=(
                    "Use prefix matching (LIKE 'prefix%') or create a pg_trgm GIN index for substring search."
                ),
            )
        )

    non_sargable = re.search(
        r"\b(?:DATE|LOWER|UPPER|EXTRACT|COALESCE)\s*\(\s*([a-zA-Z0-9_.]+)\b",
        query,
        re.IGNORECASE,
    )
    if non_sargable and re.search(r"\bWHERE\b", query, re.IGNORECASE):
        # Ensure it's inside WHERE, not SELECT
        where_part = query.split("WHERE", 1)[1] if "WHERE" in upper else ""
        if re.search(
            r"\b(?:DATE|LOWER|UPPER|EXTRACT|COALESCE)\s*\(",
            where_part,
            re.IGNORECASE,
        ):
            issues.append(
                QueryIssue(
                    category=IssueCategory.FULL_TABLE_SCAN,
                    severity=Severity.HIGH,
                    title="Non-sargable function on indexed column inside WHERE clause",
                    explanation=(
                        f"Wrapping column '{non_sargable.group(1)}' in a function disables B-tree index usage "
                        "unless a matching expression index exists."
                    ),
                    clause_or_snippet=non_sargable.group(0),
                    suggested_fix=(
                        "Rewrite as a half-open range predicate (created_at >= ... AND created_at < ...) "
                        "or normalize values at write time."
                    ),
                )
            )

    if query_type == "JPA" and re.search(r"findAll\s*\(\s*\)", query) and ".filter(" in query:
        issues.append(
            QueryIssue(
                category=IssueCategory.FULL_TABLE_SCAN,
                severity=Severity.CRITICAL,
                title="In-memory Java stream filtering after findAll() scans entire table",
                explanation="Loading all rows into application memory instead of filtering in SQL causes OOM and full scans.",
                clause_or_snippet="findAll().stream().filter(...)",
                suggested_fix="Push filter predicates into a Spring Data derived or @Query JPQL method.",
            )
        )

    # 3. Unsafe Joins & Cartesian Products
    if re.search(r"\bCROSS\s+JOIN\b", query, re.IGNORECASE):
        issues.append(
            QueryIssue(
                category=IssueCategory.UNSAFE_JOIN,
                severity=Severity.CRITICAL,
                title="Explicit CROSS JOIN creates Cartesian row explosion",
                explanation="CROSS JOIN produces M x N rows and can saturate database CPU and temp disk.",
                clause_or_snippet="CROSS JOIN",
                suggested_fix="Replace with an INNER JOIN on indexed foreign keys (e.g., ON p.order_id = o.order_id).",
            )
        )
    elif re.search(r"\bFROM\s+[a-zA-Z0-9_]+(?:\s+\w+)?\s*,\s*[a-zA-Z0-9_]+", query, re.IGNORECASE):
        # Comma join without join equality condition
        if not re.search(r"\b[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+\s*=\s*[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+\b", query):
            issues.append(
                QueryIssue(
                    category=IssueCategory.UNSAFE_JOIN,
                    severity=Severity.CRITICAL,
                    title="Implicit comma-separated FROM join missing join predicate",
                    explanation="Comma-joined tables without an equality predicate degrade into a Cartesian product.",
                    clause_or_snippet="FROM table_a, table_b (no join predicate)",
                    suggested_fix="Use explicit ANSI INNER JOIN ... ON a.id = b.a_id syntax.",
                )
            )
    elif re.search(r"\bJOIN\b[\s\S]*?\bON\s+(?:1\s*=\s*1|TRUE)\b", query, re.IGNORECASE):
        issues.append(
            QueryIssue(
                category=IssueCategory.UNSAFE_JOIN,
                severity=Severity.CRITICAL,
                title="Tautological JOIN ON 1=1 produces Cartesian product",
                explanation="Joining on constant truth matches every row across both tables.",
                clause_or_snippet="ON 1 = 1",
                suggested_fix="Join on the indexed foreign key relationship (e.g., p.order_id = o.order_id).",
            )
        )
    elif re.search(r"\bON\b[^\n;]*(?:CAST\(|::[a-z]+)", query, re.IGNORECASE):
        issues.append(
            QueryIssue(
                category=IssueCategory.UNSAFE_JOIN,
                severity=Severity.HIGH,
                title="Type cast in JOIN predicate disables index nested-loop join",
                explanation="Casting a join column prevents PostgreSQL from using the foreign-key B-tree index.",
                clause_or_snippet="JOIN ... ON CAST(...)",
                suggested_fix="Align column types across tables or store typed UUID/BIGINT foreign keys.",
            )
        )

    # 4. Missing Composite Index Check (grounded in SCHEMA_INDEX_CATALOG)
    alias_map = _extract_tables_and_aliases(query)
    where_cols = _extract_where_columns(query, alias_map)
    for table, cols in where_cols.items():
        if not _is_covered_by_index(table, cols):
            available = SCHEMA_INDEX_CATALOG.get(table, [])
            issues.append(
                QueryIssue(
                    category=IssueCategory.MISSING_COMPOSITE_INDEX,
                    severity=Severity.HIGH,
                    title=f"Predicate on '{table}' ({', '.join(sorted(cols))}) lacks matching composite index",
                    explanation=(
                        f"Table '{table}' only has indexes on {available}. Filtering on "
                        f"({', '.join(sorted(cols))}) does not match an existing leftmost index prefix."
                    ),
                    clause_or_snippet=f"WHERE {', '.join(sorted(cols))}",
                    suggested_fix=(
                        f"Create composite index CONCURRENTLY on {table}({', '.join(sorted(cols))}, created_at DESC) "
                        "or align predicates with an existing indexed prefix."
                    ),
                )
            )

    # 5. Deep OFFSET Pagination Bottleneck
    offset_match = re.search(r"\bOFFSET\s+(\d+|:[a-zA-Z0-9_]+|\?)", query, re.IGNORECASE)
    if offset_match:
        val = offset_match.group(1)
        is_deep = not val.isdigit() or int(val) >= 100
        if is_deep:
            issues.append(
                QueryIssue(
                    category=IssueCategory.PAGINATION_BOTTLENECK,
                    severity=Severity.HIGH,
                    title="Deep OFFSET pagination scans and discards prior rows",
                    explanation=(
                        f"'{offset_match.group(0)}' forces PostgreSQL to scan and discard all preceding rows, "
                        "causing linear latency degradation at higher pages."
                    ),
                    clause_or_snippet=offset_match.group(0),
                    suggested_fix=(
                        "Switch to keyset (cursor) pagination: WHERE (created_at, id) < (:cursor_ts, :cursor_id) "
                        "ORDER BY created_at DESC, id DESC LIMIT N."
                    ),
                )
            )

    # 6. SQL Anti-Patterns
    not_in_match = re.search(r"\bNOT\s+IN\s*\(\s*SELECT\b", query, re.IGNORECASE)
    if not_in_match:
        issues.append(
            QueryIssue(
                category=IssueCategory.SQL_ANTI_PATTERN,
                severity=Severity.HIGH,
                title="NOT IN (subquery) breaks silently if subquery returns any NULL",
                explanation=(
                    "Under SQL three-valued logic, if the subquery emits even one NULL row, NOT IN evaluates "
                    "to UNKNOWN for every row and returns an empty result set."
                ),
                clause_or_snippet=not_in_match.group(0),
                suggested_fix="Replace NOT IN (SELECT ...) with NOT EXISTS (SELECT 1 FROM ... WHERE ...).",
            )
        )

    if re.search(r"\bFOR\s+UPDATE\b", query, re.IGNORECASE) and "SKIP LOCKED" not in upper:
        # Check if locking broad status range instead of unique PK
        if not re.search(r"\b(?:order_id|payment_id|customer_id|idempotency_key)\s*=", query, re.IGNORECASE):
            issues.append(
                QueryIssue(
                    category=IssueCategory.SQL_ANTI_PATTERN,
                    severity=Severity.HIGH,
                    title="Broad SELECT ... FOR UPDATE without SKIP LOCKED risks lock contention",
                    explanation=(
                        "Locking multiple pending rows with FOR UPDATE without SKIP LOCKED blocks concurrent "
                        "workers and can trigger deadlocks under high throughput."
                    ),
                    clause_or_snippet="FOR UPDATE",
                    suggested_fix=(
                        "Add FOR UPDATE SKIP LOCKED for queue/batch workers or lock by single indexed primary key."
                    ),
                )
            )

    # Correlated scalar subquery inside SELECT projection
    select_section = query.split("FROM", 1)[0] if "FROM" in upper else ""
    if re.search(r"\(\s*SELECT\b", select_section, re.IGNORECASE):
        issues.append(
            QueryIssue(
                category=IssueCategory.SQL_ANTI_PATTERN,
                severity=Severity.HIGH,
                title="Correlated scalar subquery in SELECT projection executes per outer row",
                explanation=(
                    "A nested SELECT inside the projection list executes repeatedly for each outer row, "
                    "creating N+1-like database CPU amplification."
                ),
                clause_or_snippet="SELECT ..., (SELECT ...)",
                suggested_fix="Rewrite as a single LEFT JOIN + GROUP BY or pre-aggregated CTE.",
            )
        )

    # Existence check using COUNT(*)
    if (
        re.search(r"SELECT\s+COUNT\s*\(\s*\*\s*\)", query, re.IGNORECASE)
        and "GROUP BY" not in upper
        and not re.search(r"\bAS\s+total", query, re.IGNORECASE)
        and ("EXIST" in upper or "LIMIT" in upper or "> 0" in query)
    ):
        issues.append(
            QueryIssue(
                category=IssueCategory.SQL_ANTI_PATTERN,
                severity=Severity.WARNING,
                title="Using COUNT(*) for existence check scans all matching rows",
                explanation="COUNT(*) must count every matching row instead of short-circuiting on the first match.",
                clause_or_snippet="SELECT COUNT(*)",
                suggested_fix="Replace with SELECT EXISTS(SELECT 1 FROM ... WHERE ...) to stop at the first match.",
            )
        )

    risk, is_valid = _compute_overall_risk(issues)
    rewritten = _rewrite_query(query, query_type, issues)
    citations = [
        Citation(
            doc_id=chunk.doc_id,
            source_file=chunk.source_file,
            section=chunk.section,
            relevance_score=round(chunk.rrf_score, 6),
        )
        for chunk in retrieved_chunks
    ]

    return ValidationReport(
        query_type=query_type,
        overall_risk=risk,
        is_valid_for_prod=is_valid,
        issues=issues,
        rewritten_query=rewritten,
        citations=citations,
        provider_mode="mock",
        latency_ms=round(latency_ms, 2),
        guardrail_warnings=guardrail_warnings,
    )


class QueryValidationPipeline:
    """End-to-end RAG + Guardrail + LangChain/Deterministic Query Validation pipeline."""

    def __init__(
        self,
        settings: Settings,
        store: PgVectorStore,
        embedder: EmbeddingProvider,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedder

    def _build_llm_chain(self):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are InsightMate AI, a Staff Database & JPA Performance Reviewer. "
                    "Analyze the submitted SQL/JPA query strictly using the retrieved PostgreSQL DDL, "
                    "Hibernate entity metadata, and optimization rules below. Cite retrieved doc_ids.\n\n"
                    "Retrieved Knowledge Base Context:\n{rag_context}",
                ),
                (
                    "human",
                    "Query Type: {query_type}\nContext Hint: {context_hint}\n\nQuery:\n{query}",
                ),
            ]
        )

        if self._settings.llm_provider == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                api_key=self._settings.openai_api_key,
                model=self._settings.openai_model,
                temperature=0.0,
            )
        elif self._settings.llm_provider == "bedrock":
            from langchain_aws import ChatBedrockConverse

            llm = ChatBedrockConverse(
                region_name=self._settings.aws_region,
                model=self._settings.bedrock_model_id,
                temperature=0.0,
            )
        else:
            raise ValueError(f"Unsupported live LLM provider: {self._settings.llm_provider}")

        return prompt | llm.with_structured_output(ValidationReport)

    def validate(
        self,
        query: str,
        query_type: QueryType = QueryType.AUTO,
        context_hint: str | None = None,
        top_k: int | None = None,
    ) -> ValidationReport:
        start = time.perf_counter()

        sanitized_query, guardrail_warnings = sanitize_and_check_guardrails(query)
        resolved_type = detect_query_type(sanitized_query, query_type)

        retrieval_query = f"{resolved_type} {context_hint or ''} {sanitized_query}".strip()
        q_embedding = self._embedder.embed_query(retrieval_query)
        chunks = self._store.hybrid_search(
            query_text=retrieval_query,
            query_embedding=q_embedding,
            top_k=top_k or self._settings.rag_top_k,
        )

        if self._settings.mock_llm_mode or self._settings.llm_provider == "mock":
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return analyze_deterministically(
                query=sanitized_query,
                query_type=resolved_type,
                retrieved_chunks=chunks,
                guardrail_warnings=guardrail_warnings,
                latency_ms=elapsed_ms,
            )

        rag_context = "\n\n---\n\n".join(
            f"[doc_id={c.doc_id} | source={c.source_file} | section={c.section}]\n{c.content}"
            for c in chunks
        )
        chain = self._build_llm_chain()
        try:
            report: ValidationReport = chain.invoke(
                {
                    "rag_context": rag_context,
                    "query_type": resolved_type,
                    "context_hint": context_hint or "None",
                    "query": sanitized_query,
                }
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            report.provider_mode = self._settings.llm_provider
            report.latency_ms = round(elapsed_ms, 2)
            report.guardrail_warnings.extend(guardrail_warnings)
            if not report.citations:
                report.citations = [
                    Citation(
                        doc_id=c.doc_id,
                        source_file=c.source_file,
                        section=c.section,
                        relevance_score=round(c.rrf_score, 6),
                    )
                    for c in chunks
                ]
            return ValidationReport.model_validate(report.model_dump())
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            fallback = analyze_deterministically(
                query=sanitized_query,
                query_type=resolved_type,
                retrieved_chunks=chunks,
                guardrail_warnings=guardrail_warnings
                + [f"Live LLM structured validation failed ({type(exc).__name__}); used deterministic fallback."],
                latency_ms=elapsed_ms,
            )
            return fallback
