import hashlib
import re
from typing import Protocol

import numpy as np

from app.config import Settings

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class EmbeddingProvider(Protocol):
    """Protocol for text embedding backends."""

    @property
    def name(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalDeterministicEmbeddings:
    """
    Zero-dependency, deterministic feature-hashing embeddings for local/CI pgvector runs.

    Combines unigram tokens, token bigrams, and character 3-grams into a signed L2-normalized
    dense vector so SQL/JPA identifiers and optimization concepts retain cosine similarity.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return "local-deterministic-384"

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        features: list[tuple[str, float]] = []
        for idx, tok in enumerate(tokens):
            features.append((f"w:{tok}", 2.0))
            if idx + 1 < len(tokens):
                features.append((f"bi:{tok}_{tokens[idx + 1]}", 1.5))
            if len(tok) >= 4:
                for pos in range(len(tok) - 2):
                    features.append((f"tri:{tok[pos:pos + 3]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            bucket = raw % self._dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OpenAIEmbeddingAdapter:
    """Adapter around langchain-openai OpenAIEmbeddings."""

    def __init__(self, api_key: str, model: str) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._model = model
        self._client = OpenAIEmbeddings(api_key=api_key, model=model)

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


class BedrockEmbeddingAdapter:
    """Adapter around langchain-aws BedrockEmbeddings."""

    def __init__(self, region: str, model_id: str) -> None:
        from langchain_aws import BedrockEmbeddings

        self._model_id = model_id
        self._client = BedrockEmbeddings(region_name=region, model_id=model_id)

    @property
    def name(self) -> str:
        return f"bedrock:{self._model_id}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Select local deterministic, OpenAI, or AWS Bedrock embeddings based on settings."""
    if settings.mock_llm_mode or settings.embedding_provider == "local":
        return LocalDeterministicEmbeddings(dim=settings.embedding_dim)
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        return OpenAIEmbeddingAdapter(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
        )
    if settings.embedding_provider == "bedrock":
        return BedrockEmbeddingAdapter(
            region=settings.aws_region,
            model_id=settings.bedrock_embedding_model_id,
        )
    return LocalDeterministicEmbeddings(dim=settings.embedding_dim)
