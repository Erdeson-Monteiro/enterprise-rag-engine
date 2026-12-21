import hashlib
import itertools
import math
from typing import Protocol

import httpx

from app.config import Settings
from app.text import tokenize


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedding:
    """Deterministic accent-normalized feature-hashing embedding.

    Uses signed hashing (Weinberger et al.) over unigrams, word bigrams, and character
    4-grams to minimize hash collision bias without external network calls.
    """

    def __init__(self, size: int = 384) -> None:
        self._size = size

    @property
    def dimension(self) -> int:
        return self._size

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._size
        tokens = tokenize(text)
        if not tokens:
            return vector

        # Weighted unigrams
        for token in tokens:
            self._add_feature(vector, f"u:{token}", 1.0)
            # Subword 4-grams help match morphological variants (e.g. "seguranca" / "seguro")
            if len(token) >= 5:
                padded = f"<{token}>"
                for i in range(len(padded) - 3):
                    self._add_feature(vector, f"c:{padded[i : i + 4]}", 0.35)

        # Word bigrams capture phrase semantics
        for left, right in itertools.pairwise(tokens):
            self._add_feature(vector, f"b:{left}_{right}", 0.75)

        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm > 0 else vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def _add_feature(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "big")
        index = raw % self._size
        sign = 1.0 if (raw >> 63) == 0 else -1.0
        vector[index] += sign * weight


class OpenAIEmbedding:
    """OpenAI-compatible HTTP embedding provider (OpenAI, Azure, vLLM, LiteLLM)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 384,
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension = dimension
        self._timeout = timeout
        self._client = client

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, object] = {"model": self._model, "input": texts}
        if self._model.startswith("text-embedding-3"):
            payload["dimensions"] = self._dimension
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._client is not None:
            response = self._client.post(
                f"{self._base_url}/embeddings", json=payload, headers=headers
            )
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url}/embeddings", json=payload, headers=headers
                )
        response.raise_for_status()
        data = response.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        return [_normalize_vector(item["embedding"]) for item in ordered]


class OllamaEmbedding:
    """Local Ollama HTTP embedding provider."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension = dimension
        self._timeout = timeout
        self._client = client

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self._model, "input": texts}
        if self._client is not None:
            response = self._client.post(f"{self._base_url}/api/embed", json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(f"{self._base_url}/api/embed", json=payload)
        response.raise_for_status()
        embeddings = response.json()["embeddings"]
        return [_normalize_vector(vector) for vector in embeddings]


def _normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm > 0 else list(vector)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"vector dimension mismatch: {len(left)} != {len(right)}")
    return sum(a * b for a, b in zip(left, right, strict=True))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        return OpenAIEmbedding(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            base_url=settings.openai_base_url,
            dimension=settings.vector_size,
            timeout=settings.provider_timeout_seconds,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbedding(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
            dimension=settings.vector_size,
            timeout=settings.provider_timeout_seconds,
        )
    return HashEmbedding(settings.vector_size)
