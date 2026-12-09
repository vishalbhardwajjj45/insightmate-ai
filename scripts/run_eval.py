#!/usr/bin/env python3
"""
Automated evaluation runner for InsightMate AI against the 25-case golden SQL/JPA dataset.

Measures:
  - Issue category Precision, Recall, and F1
  - Clean-query false-positive rate (specificity)
  - Pydantic v2 structured JSON schema validity rate
  - Citation grounding rate against pgvector chunks
  - End-to-end retrieval + validation p50 and p95 latency (ms)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.models import QueryType, ValidationReport  # noqa: E402
from app.rag.embeddings import build_embedding_provider  # noqa: E402
from app.rag.ingestion import ingest_knowledge_base  # noqa: E402
from app.rag.store import PgVectorStore  # noqa: E402
from app.validator.analyzer import QueryValidationPipeline  # noqa: E402


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round((pct / 100.0) * (len(sorted_values) - 1)))))
    return sorted_values[idx]


def run_evaluation(dataset_path: Path, output_path: Path | None = None) -> dict:
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    store = PgVectorStore(
        database_url=settings.database_url,
        embedding_dim=settings.embedding_dim,
    )
    ingest_knowledge_base(settings=settings, store=store, embedder=embedder)
    pipeline = QueryValidationPipeline(settings=settings, store=store, embedder=embedder)

    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    tp = 0
    fp = 0
    fn = 0
    schema_valid = 0
    citation_grounded = 0
    clean_total = 0
    clean_correct = 0
    latencies: list[float] = []
    failures: list[dict] = []

    for case in cases:
        report = pipeline.validate(
            query=case["query"],
            query_type=QueryType(case.get("query_type", "AUTO")),
            context_hint=case.get("context_hint"),
        )
        # Validate strict Pydantic v2 JSON round-trip
        validated = ValidationReport.model_validate_json(report.model_dump_json())
        schema_valid += 1
        latencies.append(validated.latency_ms)

        if validated.citations:
            citation_grounded += 1

        predicted_cats = {issue.category.value for issue in validated.issues}
        expected_cats = set(case["expected_categories"])

        if not expected_cats:
            clean_total += 1
            if not predicted_cats and validated.is_valid_for_prod == case["expected_valid_for_prod"]:
                clean_correct += 1
            else:
                failures.append(
                    {
                        "id": case["id"],
                        "expected": [],
                        "predicted": sorted(predicted_cats),
                    }
                )
        else:
            case_tp = len(predicted_cats & expected_cats)
            case_fp = len(predicted_cats - expected_cats)
            case_fn = len(expected_cats - predicted_cats)
            tp += case_tp
            fp += case_fp
            fn += case_fn
            if case_fp > 0 or case_fn > 0:
                failures.append(
                    {
                        "id": case["id"],
                        "expected": sorted(expected_cats),
                        "predicted": sorted(predicted_cats),
                    }
                )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    sorted_lat = sorted(latencies)

    summary = {
        "total_cases": len(cases),
        "provider_mode": "mock" if settings.mock_llm_mode else settings.llm_provider,
        "embedding_provider": embedder.name,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "clean_query_specificity": round(clean_correct / clean_total, 4) if clean_total else 1.0,
        "schema_validity_rate": round(schema_valid / len(cases), 4),
        "citation_grounding_rate": round(citation_grounded / len(cases), 4),
        "latency_p50_ms": round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0,
        "latency_p95_ms": round(percentile(sorted_lat, 95), 2),
        "latency_mean_ms": round(statistics.mean(sorted_lat), 2) if sorted_lat else 0.0,
        "mismatches": failures,
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run InsightMate AI 25-case evaluation suite.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "evals" / "golden_dataset.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evals" / "results" / "latest_eval.json",
    )
    args = parser.parse_args()

    summary = run_evaluation(args.dataset, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
