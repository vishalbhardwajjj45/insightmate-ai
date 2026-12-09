import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://insightmate:insightmate@localhost:5432/insightmate",
    )
    return Settings(
        app_env="test",
        mock_llm_mode=True,
        llm_provider="mock",
        embedding_provider="local",
        database_url=db_url,
    )


@pytest.fixture(scope="session")
def client(test_settings: Settings):
    application = create_app(test_settings)
    with TestClient(application) as test_client:
        yield test_client
