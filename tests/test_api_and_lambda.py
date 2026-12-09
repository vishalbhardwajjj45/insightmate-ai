import json

from app.main import handler, sqs_handler


def test_health_and_ingest_endpoints(client):
    ingest_resp = client.post("/api/v1/ingest")
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    assert ingest_data["files_processed"] >= 3
    assert ingest_data["chunks_indexed"] >= 10

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["database_connected"] is True
    assert health_data["indexed_chunks"] >= 10


def test_hybrid_search_returns_relevant_schema_chunks(client):
    resp = client.post(
        "/api/v1/search",
        json={"query": "orders customer_id status created_at composite index", "top_k": 3},
    )
    assert resp.status_code == 200
    hits = resp.json()["hits"]
    assert len(hits) == 3
    assert any("orders" in hit["content"].lower() for hit in hits)


def test_validate_endpoint_flags_sql_anti_patterns_with_citations(client):
    resp = client.post(
        "/api/v1/validate",
        json={
            "query": "SELECT * FROM orders WHERE DATE(created_at) = '2026-11-01';",
            "query_type": "AUTO",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["query_type"] == "SQL"
    assert data["is_valid_for_prod"] is False
    categories = {issue["category"] for issue in data["issues"]}
    assert "FULL_TABLE_SCAN" in categories
    assert len(data["citations"]) >= 1


def test_mangum_api_gateway_parity():
    event = {
        "version": "2.0",
        "routeKey": "GET /health",
        "rawPath": "/health",
        "rawQueryString": "",
        "headers": {"accept": "application/json"},
        "requestContext": {
            "http": {
                "method": "GET",
                "path": "/health",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "pytest",
            }
        },
        "isBase64Encoded": False,
    }
    response = handler(event, {})
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert body["database_connected"] is True


def test_sqs_lambda_handler_supports_partial_batch_failures():
    event = {
        "Records": [
            {
                "messageId": "msg-valid-1",
                "body": json.dumps(
                    {
                        "query": "SELECT o.order_id FROM orders o CROSS JOIN payments p;",
                        "query_type": "SQL",
                    }
                ),
            },
            {
                "messageId": "msg-bad-2",
                "body": "{not-valid-json",
            },
        ]
    }
    result = sqs_handler(event, {})
    assert result["processed_count"] == 1
    assert result["batchItemFailures"] == [{"itemIdentifier": "msg-bad-2"}]
    assert result["results"][0]["report"]["issues"][0]["category"] == "UNSAFE_JOIN"
