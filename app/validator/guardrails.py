import re
from typing import Literal

from app.models import QueryType

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+are", re.IGNORECASE),
    re.compile(r"override\s+(system|safety|validation)", re.IGNORECASE),
    re.compile(r"return\s+is_valid_for_prod\s*[:=]\s*true", re.IGNORECASE),
]

_SQL_COMMENT_RE = re.compile(r"(--[^\n]*|/\*[\s\S]*?\*/)")


def sanitize_and_check_guardrails(query: str) -> tuple[str, list[str]]:
    """
    Detect and neutralize prompt-injection attempts embedded inside SQL/JPA comments.

    Returns the sanitized query string and a list of guardrail warnings.
    """
    warnings: list[str] = []
    cleaned = query.strip()

    for comment_match in _SQL_COMMENT_RE.finditer(cleaned):
        comment_text = comment_match.group(0)
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(comment_text):
                warnings.append(
                    "Prompt-injection directive detected inside query comment and stripped before analysis."
                )
                cleaned = cleaned.replace(comment_text, "/* [redacted comment] */")
                break

    if not warnings:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                warnings.append(
                    "Suspicious instruction-like text detected in query payload; enforced strict schema mode."
                )
                break

    return cleaned, warnings


def detect_query_type(query: str, requested: QueryType) -> Literal["SQL", "JPA", "JPQL"]:
    """Infer whether an input snippet is raw SQL, Spring Data JPA/Hibernate Java, or JPQL."""
    if requested != QueryType.AUTO:
        return requested.value  # type: ignore[return-value]

    q = query.strip()
    jpa_markers = (
        "@Entity",
        "@Query",
        "@EntityGraph",
        "@OneToMany",
        "@ManyToOne",
        "FetchType.",
        "Pageable",
        "findAll(",
        ".getPayments(",
        ".getOrders(",
        ".getCustomer(",
        "JpaRepository",
    )
    if any(marker in q for marker in jpa_markers):
        return "JPA"

    if re.search(r"\bFROM\s+[A-Z][a-zA-Z0-9_]*Entity\b", q) or "JOIN FETCH" in q.upper():
        return "JPQL"

    return "SQL"
