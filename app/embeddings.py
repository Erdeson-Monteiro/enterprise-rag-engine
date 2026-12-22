import hashlib
import itertools
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings
from app.http_client import ProviderClient
from app.text import tokenize

_HTTP_BATCH_SIZE = 256


@dataclass(frozen=True)
class SparseVectorData:
    indices: list[int]
    values: list[float]


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def provider_name(self) -> str: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class SparseEmbedder(Protocol):
    @property
    def provider_name(self) -> str: ...

    def embed_query(self, text: str) -> SparseVectorData: ...

    def embed_batch(self, texts: list[str]) -> list[SparseVectorData]: ...


class FastEmbedDenseEmbedding:
    """Multilingual neural embeddings running locally on ONNX Runtime."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        if model is None:
            from fastembed import TextEmbedding

            model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._model: Any = model
        self._dimension = len(self.embed_query("probe"))

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return f"fastembed:{self._model_name}"

    def embed_query(self, text: str) -> list[float]:
        return _normalize(next(iter(self._model.query_embed([text]))))

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [_normalize(vector) for vector in self._model.embed(texts)] if texts else []


class FastEmbedSparseEmbedding:
    """BM25 term weights with a language stemmer. Qdrant applies the IDF on its side."""

    def __init__(
        self,
        model_name: str = "Qdrant/bm25",
        language: str = "portuguese",
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        self._language = language
        if model is None:
            from fastembed import SparseTextEmbedding

            model = SparseTextEmbedding(
                model_name=model_name, language=language, cache_dir=cache_dir
            )
        self._model = model

    @property
    def provider_name(self) -> str:
        return f"fastembed:{self._model_name}({self._language})"

    def embed_query(self, text: str) -> SparseVectorData:
        return _to_sparse(next(iter(self._model.query_embed([text]))))

    def embed_batch(self, texts: list[str]) -> list[SparseVectorData]:
        return [_to_sparse(vector) for vector in self._model.embed(texts)] if texts else []


class LexicalHashEmbedding:
    """Deterministic feature hashing over words and character n-grams. NOT semantic.

    It needs no model download, which keeps unit tests and smoke runs fast and offline.
    """

    def __init__(self, size: int = 384) -> None:
        self._size = size

    @property
    def dimension(self) -> int:
        return self._size

    @property
    def provider_name(self) -> str:
        return "lexical_hash"

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self._size
        tokens = tokenize(text)
        for token in tokens:
            self._add_feature(vector, f"u:{token}", 1.0)
            if len(token) >= 5:
                padded = f"<{token}>"
                for start in range(len(padded) - 3):
                    self._add_feature(vector, f"c:{padded[start : start + 4]}", 0.35)
        for left, right in itertools.pairwise(tokens):
            self._add_feature(vector, f"b:{left}_{right}", 0.75)
        return _normalize(vector)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def _add_feature(self, vector: list[float], feature: str, weight: float) -> None:
        raw = _hash(feature, digest_size=8)
        vector[raw % self._size] += weight if raw >> 63 == 0 else -weight


class LexicalSparseEmbedding:
    """Deterministic term-frequency encoder, the sparse counterpart of LexicalHashEmbedding."""

    @property
    def provider_name(self) -> str:
        return "lexical_tf"

    def embed_query(self, text: str) -> SparseVectorData:
        weights: Counter[int] = Counter(
            _hash(token, digest_size=4) & 0x7FFFFFFF for token in tokenize(text)
        )
        indices = sorted(weights)
        return SparseVectorData(indices, [float(weights[index]) for index in indices])

    def embed_batch(self, texts: list[str]) -> list[SparseVectorData]:
        return [self.embed_query(text) for text in texts]


class _HTTPEmbedding:
    """Batching, normalization and dimension checks shared by the HTTP embedding providers."""

    _provider = ""

    def __init__(self, http: ProviderClient, *, model: str, dimension: int) -> None:
        self._http = http
        self._model = model
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return f"{self._provider}:{self._model}"

    def embed_query(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _HTTP_BATCH_SIZE):
            vectors.extend(self._request(texts[start : start + _HTTP_BATCH_SIZE]))
        for vector in vectors:
            if len(vector) != self._dimension:
                raise ValueError(
                    f"{self.provider_name} returned {len(vector)}-dimensional vectors but "
                    f"VECTOR_SIZE is {self._dimension}. Set VECTOR_SIZE={len(vector)}."
                )
        return [_normalize(vector) for vector in vectors]

    def close(self) -> None:
        self._http.close()

    def _request(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class OpenAIEmbedding(_HTTPEmbedding):
    """OpenAI embeddings API and compatible gateways (Azure, vLLM, LiteLLM)."""

    _provider = "openai"

    def _request(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self._model, "input": texts}
        if self._model.startswith("text-embedding-3"):
            payload["dimensions"] = self._dimension

        def parse(body: Any) -> list[list[float]]:
            ordered = sorted(body["data"], key=lambda item: item["index"])
            return [item["embedding"] for item in ordered]

        return self._http.post("/embeddings", payload, parse)


class OllamaEmbedding(_HTTPEmbedding):
    """Embeddings from a local Ollama server."""

    _provider = "ollama"

    def _request(self, texts: list[str]) -> list[list[float]]:
        def parse(body: Any) -> list[list[float]]:
            return list(body["embeddings"])

        return self._http.post("/api/embed", {"model": self._model, "input": texts}, parse)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity of vectors that are already normalized."""
    return sum(a * b for a, b in zip(left, right, strict=True))


def _normalize(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values] if norm > 0 else values


def _to_sparse(raw: Any) -> SparseVectorData:
    return SparseVectorData([int(i) for i in raw.indices], [float(v) for v in raw.values])


def _hash(value: str, *, digest_size: int) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=digest_size).digest(), "big")


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "fastembed":
        return FastEmbedDenseEmbedding(settings.fastembed_dense_model, settings.fastembed_cache_dir)
    if settings.embedding_provider == "openai":
        if settings.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        http = ProviderClient(
            "embeddings",
            settings.openai_base_url,
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.provider_timeout_seconds,
            max_retries=settings.provider_max_retries,
        )
        return OpenAIEmbedding(
            http, model=settings.openai_embedding_model, dimension=settings.vector_size
        )
    if settings.embedding_provider == "ollama":
        http = ProviderClient(
            "embeddings",
            settings.ollama_base_url,
            timeout=settings.provider_timeout_seconds,
            max_retries=settings.provider_max_retries,
        )
        return OllamaEmbedding(
            http, model=settings.ollama_embedding_model, dimension=settings.vector_size
        )
    return LexicalHashEmbedding(settings.vector_size)


def build_sparse_embedder(settings: Settings) -> SparseEmbedder:
    if settings.sparse_provider == "fastembed_bm25":
        return FastEmbedSparseEmbedding(
            settings.fastembed_sparse_model,
            settings.fastembed_bm25_language,
            settings.fastembed_cache_dir,
        )
    return LexicalSparseEmbedding()
