# InsightMate AI — Event-Driven RAG & SQL/JPA Query Validation Pipeline

Production-grade **SQL & Spring Data JPA/Hibernate query validation service** powered by **FastAPI**, **AWS Lambda (`Mangum` + SQS)**, **LangChain + Pydantic v2**, and **PostgreSQL `pgvector`** hybrid retrieval.

Designed so the exact same codebase runs locally via `docker compose up` with zero paid API keys (`MOCK_LLM_MODE=true`) and deploys cleanly to **AWS API Gateway + Lambda + SQS** via AWS SAM (`template.yaml`) with **OpenAI** or **AWS Bedrock**.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / CI Gate"] -->|HTTP POST /api/v1/validate| APIGW["FastAPI / AWS API Gateway (Mangum)"]
    Producer["Microservice / Event Bus"] -->|Batch Events| SQS["AWS SQS Queue + DLQ"]
    SQS -->|Partial Batch Lambda Trigger| Worker["sqs_handler() Lambda"]

    APIGW --> Guard["Prompt-Injection & Schema Guardrails"]
    Worker --> Guard

    Guard --> Embed["Embedding Provider<br/>(Local 384d / OpenAI / Bedrock)"]
    Embed --> Hybrid["PostgreSQL pgvector Hybrid Search<br/>(Cosine HNSW + TSVECTOR GIN + RRF)"]

    KB["Knowledge Base<br/>DDL Schemas · JPA Entities · Rules"] -->|Chunk & Index| Hybrid

    Hybrid --> Analyzer{"LLM Provider Mode"}
    Analyzer -->|MOCK_LLM_MODE=true| Det["Deterministic Schema-Grounded Analyzer"]
    Analyzer -->|OpenAI / AWS Bedrock| LC["LangChain + Pydantic v2<br/>with_structured_output()"]

    Det --> Report["Typed ValidationReport JSON<br/>(Issues + Rewrites + Citations)"]
    LC --> Report
```

---

## Key Engineering Features

- **API & Serverless Parity:** Single FastAPI application (`app/main.py`) wrapped with `Mangum` (`handler`) for AWS API Gateway HTTP APIs, plus an SQS batch Lambda entrypoint (`sqs_handler`) supporting `ReportBatchItemFailures` and DLQ redrive (`template.yaml`).
- **Hybrid `pgvector` + Full-Text RRF Retrieval (`app/rag/store.py`):** Indexes PostgreSQL DDL schemas, composite index definitions, Hibernate entity metadata, and optimization rules into `rag_chunks` with both an **HNSW cosine vector index** and a **`TSVECTOR` GIN full-text index**, fused using **Reciprocal Rank Fusion (RRF)**.
- **Typed Guardrails & Structured Diagnostics (`app/models.py`, `app/validator/`):**
  - Strips prompt-injection directives embedded inside SQL comments (`guardrails.py`).
  - Detects `N_PLUS_ONE`, `MISSING_COMPOSITE_INDEX`, `FULL_TABLE_SCAN`, `UNSAFE_JOIN`, `PAGINATION_BOTTLENECK`, and `SQL_ANTI_PATTERN`.
  - Enforces strict **Pydantic v2** `ValidationReport` output with actionable query rewrites and `pgvector` chunk `citations`.
- **Dual Provider Mode (Zero-Key Local Demo):**
  - `MOCK_LLM_MODE=true` (default): Uses deterministic 384-d embeddings + schema-grounded static/semantic analyzer backed by real PostgreSQL `pgvector` retrieval—ideal for offline demos and CI.
  - `MOCK_LLM_MODE=false`: Switches seamlessly to **OpenAI** (`ChatOpenAI`) or **AWS Bedrock** (`ChatBedrockConverse`) structured output via LangChain.

---

## Measured Evaluation Results (25-Case Golden Suite)

Evaluated locally against **PostgreSQL 16 + `pgvector`** (`pgvector/pgvector:pg16`) using `scripts/run_eval.py` across 25 SQL/JPA/JPQL cases (21 defective queries across 6 categories + 4 clean indexed negative controls) in deterministic `MOCK_LLM_MODE=true`:

| Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **Issue Precision** | **1.0000** (`21 TP / 0 FP`) | Zero false positives across all 25 cases |
| **Issue Recall** | **1.0000** (`0 FN`) | All 21 SQL/JPA defects detected |
| **F1 Score** | **1.0000** | Macro/micro category alignment |
| **Clean-Query Specificity** | **1.0000** (`4 / 4`) | Properly indexed queries pass `is_valid_for_prod=true` |
| **Structured JSON Schema Validity** | **100%** (`25 / 25`) | Strict Pydantic v2 `ValidationReport` round-trip |
| **Citation Grounding Rate** | **100%** (`25 / 25`) | Every report cites retrieved `pgvector` chunks |
| **Retrieval + Validation p50 Latency** | **1.67 ms** | End-to-end local `pgvector` hybrid RRF + analysis |
| **Retrieval + Validation p95 Latency** | **1.79 ms** | Mean latency: **1.70 ms** |

*(Automated `pytest` suite: **10 / 10 passed** covering FastAPI endpoints, `pgvector` hybrid search, Mangum API Gateway adapter, SQS partial-batch failures, guardrails, and the 25-case evaluation gate.)*

---

## Quickstart (Docker Compose — Zero Paid Keys)

```bash
cp .env.example .env
docker compose up -d --build
```

Verify health and validate a query:

```bash
curl -s http://localhost:8000/health | python3 -m json.tool

curl -s -X POST http://localhost:8000/api/v1/validate \
  -H "Content-Type: application/json" \
  -d '{
    "query": "SELECT * FROM orders WHERE DATE(created_at) = '\''2026-11-01'\'';",
    "query_type": "AUTO"
  }' | python3 -m json.tool
```

### Switching to Live OpenAI or AWS Bedrock

```bash
# OpenAI
export MOCK_LLM_MODE=false
export LLM_PROVIDER=openai
export EMBEDDING_PROVIDER=openai
export OPENAI_API_KEY=sk-...

# OR AWS Bedrock
export MOCK_LLM_MODE=false
export LLM_PROVIDER=bedrock
export EMBEDDING_PROVIDER=bedrock
export AWS_REGION=us-east-1
```

---

## Running Tests & Evaluation Suite Locally

```bash
# Start pgvector database
docker compose up -d pgvector

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run lint, pytest suite, and 25-case benchmark
ruff check app tests scripts
pytest
python scripts/run_eval.py
```

---

## Project Layout

```text
insightmate-ai/
├── app/
│   ├── main.py                  # FastAPI routes, Mangum Lambda handler, sqs_handler
│   ├── config.py                # Pydantic settings (mock | openai | bedrock)
│   ├── models.py                # Pydantic v2 ValidationReport & API schemas
│   ├── rag/
│   │   ├── chunker.py           # DDL & Markdown section-aware chunker
│   │   ├── embeddings.py        # Local 384d, OpenAI, and Bedrock embedders
│   │   ├── store.py             # pgvector HNSW + TSVECTOR GIN hybrid RRF store
│   │   └── ingestion.py         # Knowledge base ingestion orchestrator
│   └── validator/
│       ├── guardrails.py        # SQL-comment prompt-injection sanitizer & type detector
│       └── analyzer.py          # LangChain structured output + deterministic analyzer
├── knowledge_base/
│   ├── schemas/                 # Production PostgreSQL DDL & composite indexes
│   ├── jpa/                     # Hibernate/JPA entity metadata & fetch rules
│   └── rules/                   # SQL/JPA optimization rules catalog
├── evals/
│   └── golden_dataset.json      # 25-case golden SQL/JPA benchmark dataset
├── scripts/
│   └── run_eval.py              # Precision/recall/p95 latency evaluation runner
├── tests/                       # FastAPI, Lambda, RAG, guardrails, and eval tests
├── template.yaml                # AWS SAM deployment (API Gateway + Lambda + SQS + DLQ)
├── docker-compose.yml           # FastAPI + pgvector/pgvector:pg16
└── .github/workflows/ci.yml     # CI pipeline with pgvector service container
```
