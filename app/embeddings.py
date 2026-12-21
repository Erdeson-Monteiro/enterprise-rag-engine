import hashlib
import itertools
import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.config import Settings
from app.text import tokenize


@dataclass
class SparseVectorData:
    indices: list[int]
    values: list[float]


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def provider_name(self) -> str: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class SparseEmbedder(Protocol):
    @property
    def provider_name(self) -> str: ...

    def embed(self, text: str) -> SparseVectorData: ...

    def embed_query(self, text: str) -> SparseVectorData: ...

    def embed_batch(self, texts: list[str]) -> list[SparseVectorData]: ...


class FastEmbedDenseEmbedding:
    """Real multilingual neural dense embeddings powered by FastEmbed (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        if model is not None:
            self._model = model
        else:
            from fastembed import TextEmbedding

            resolved_cache = cache_dir or os.getenv("FASTEMBED_CACHE_DIR")
            self._model = TextEmbedding(model_name=model_name, cache_dir=resolved_cache)

        probe = next(iter(self._model.embed(["probe"])))
        self._dimension = len(probe)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return f"fastembed:{self._model_name}"

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> list[float]:
        raw = next(iter(self._model.query_embed([text])))
        return _normalize_vector([float(v) for v in raw])

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.embed(texts)
        return [_normalize_vector([float(v) for v in vec]) for vec in vectors]


class FastEmbedSparseEmbedding:
    """Qdrant/bm25 sparse tokenizer + Portuguese stemmer for native server-side IDF in Qdrant."""

    def __init__(
        self,
        model_name: str = "Qdrant/bm25",
        language: str = "portuguese",
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        self._language = language
        if model is not None:
            self._model = model
        else:
            from fastembed import SparseTextEmbedding

            resolved_cache = cache_dir or os.getenv("FASTEMBED_CACHE_DIR")
            self._model = SparseTextEmbedding(
                model_name=model_name,
                language=language,
                cache_dir=resolved_cache,
            )

    @property
    def provider_name(self) -> str:
        return f"fastembed:{self._model_name}({self._language})"

    def embed(self, text: str) -> SparseVectorData:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> SparseVectorData:
        raw = next(iter(self._model.query_embed([text])))
        return SparseVectorData(
            indices=[int(i) for i in raw.indices],
            values=[float(v) for v in raw.values],
        )

    def embed_batch(self, texts: list[str]) -> list[SparseVectorData]:
        if not texts:
            return []
        results: list[SparseVectorData] = []
        for raw in self._model.embed(texts):
            results.append(
                SparseVectorData(
                    indices=[int(i) for i in raw.indices],
                    values=[float(v) for v in raw.values],
                )
            )
        return results


class LexicalHashBaseline:
    """Deterministic lexical feature-hashing baseline for offline unit tests (NOT semantic).

    Uses signed hashing over accent-normalized unigrams, word bigrams, and character 4-grams.
    Intended strictly as a fast, zero-download baseline for unit tests; use FastEmbed, OpenAI,
    or Ollama for true semantic retrieval.
    """

    def __init__(self, size: int = 384) -> None:
        self._size = size

    @property
    def dimension(self) -> int:
        return self._size

    @property
    def provider_name(self) -> str:
        return "lexical_hash"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._size
        tokens = tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            self._add_feature(vector, f"u:{token}", 1.0)
            if len(token) >= 5:
                padded = f"<{token}>"
                for i in range(len(padded) - 3):
                    self._add_feature(vector, f"c:{padded[i : i + 4]}", 0.35)

        for left, right in itertools.pairwise(tokens):
            self._add_feature(vector, f"b:{left}_{right}", 0.75)

        return _normalize_vector(vector)

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def _add_feature(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "big")
        index = raw % self._size
        sign = 1.0 if (raw >> 63) == 0 else -1.0
        vector[index] += sign * weight


class LexicalSparseBaseline:
    """Zero-download deterministic term-frequency sparse encoder for fast offline unit tests."""

    @property
    def provider_name(self) -> str:
        return "lexical_tf"

    def embed(self, text: str) -> SparseVectorData:
        tokens = tokenize(text)
        if not tokens:
            return SparseVectorData(indices=[], values=[])
        counts = Counter(tokens)
        by_index: dict[int, float] = {}
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "big") & 0x7FFFFFFF
            by_index[idx] = by_index.get(idx, 0.0) + float(count)
        ordered = sorted(by_index.items())
        return SparseVectorData(
            indices=[idx for idx, _ in ordered],
            values=[val for _, val in ordered],
        )

    def embed_query(self, text: str) -> SparseVectorData:
        return self.embed(text)

    def embed_batch(self, texts: list[str]) -> list[SparseVectorData]:
        return [self.embed(text) for text in texts]


class OpenAIEmbedding:
    """OpenAI-compatible HTTP embedding provider (OpenAI, Azure, vLLM, LiteLLM)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 384,
        timeout: float = 20.0,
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

    @property
    def provider_name(self) -> str:
        return f"openai:{self._model}"

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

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
        return [_normalize_vector([float(v) for v in item["embedding"]]) for item in ordered]


class OllamaEmbedding:
    """Local Ollama HTTP embedding provider."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
        timeout: float = 20.0,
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

    @property
    def provider_name(self) -> str:
        return f"ollama:{self._model}"

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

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
        return [_normalize_vector([float(v) for v in vector]) for vector in embeddings]


def _normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm > 0 else list(vector)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"vector dimension mismatch: {len(left)} != {len(right)}")
    return sum(a * b for a, b in zip(left, right, strict=True))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "fastembed":
        return FastEmbedDenseEmbedding(
            model_name=settings.fastembed_dense_model,
            cache_dir=settings.fastembed_cache_dir,
        )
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
    return LexicalHashBaseline(settings.vector_size)


def build_sparse_embedder(settings: Settings) -> SparseEmbedder:
    if settings.sparse_provider == "fastembed_bm25":
        return FastEmbedSparseEmbedding(
            model_name=settings.fastembed_sparse_model,
            language=settings.fastembed_bm25_language,
            cache_dir=settings.fastembed_cache_dir,
        )
    return LexicalSparseBaseline()
