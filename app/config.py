from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "local"
    log_level: str = "INFO"

    # Provider modes
    mock_llm_mode: bool = True
    llm_provider: Literal["mock", "openai", "bedrock"] = "mock"
    embedding_provider: Literal["local", "openai", "bedrock"] = "local"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # AWS Bedrock
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"

    # PostgreSQL + pgvector
    database_url: str = "postgresql+psycopg://insightmate:insightmate@localhost:5432/insightmate"
    embedding_dim: int = 384
    rag_top_k: int = 5
    chunk_size: int = 650
    chunk_overlap: int = 100

    # Knowledge base directory
    knowledge_base_dir: Path = Path(__file__).resolve().parent.parent / "knowledge_base"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
