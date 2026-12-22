import itertools
import math
from typing import Any, Protocol

from app.config import Settings
from app.schemas import SearchResult
from app.text import normalize_text, tokenize


class Reranker(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def is_calibrated(self) -> bool:
        """Whether scores measure absolute relevance, so a fixed cutoff makes sense."""
        ...

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int
    ) -> list[SearchResult]: ...


class FastEmbedCrossEncoderReranker:
    """Multilingual cross-encoder running locally on ONNX Runtime.

    Cost grows linearly with the number of candidates, which RERANK_CANDIDATES keeps bounded.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3-int8",
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        if model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)
        self._model = model

    @property
    def provider_name(self) -> str:
        return f"fastembed:{self._model_name}"

    @property
    def is_calibrated(self) -> bool:
        return True

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not candidates:
            return []
        logits = self._model.rerank(query, [candidate.text for candidate in candidates])
        scored = [
            _with_rerank_score(candidate, score := _sigmoid(float(logit)), score)
            for candidate, logit in zip(candidates, logits, strict=True)
        ]
        return _best(scored, top_k)


class LexicalReranker:
    """Deterministic term-overlap reranker for tests and runs without model downloads."""

    @property
    def provider_name(self) -> str:
        return "lexical"

    @property
    def is_calibrated(self) -> bool:
        return False

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        scored = []
        for candidate in candidates:
            overlap = _lexical_overlap(query, candidate.text)
            final = min(1.0, 0.65 * candidate.score + 0.35 * overlap)
            scored.append(_with_rerank_score(candidate, final, overlap))
        return _best(scored, top_k)


def _with_rerank_score(result: SearchResult, score: float, rerank: float) -> SearchResult:
    scores = result.scores.model_copy(update={"rerank": round(rerank, 6)})
    return result.model_copy(update={"score": round(score, 6), "scores": scores})


def _best(results: list[SearchResult], top_k: int) -> list[SearchResult]:
    return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _lexical_overlap(query: str, text: str) -> float:
    """Blend term coverage, exact phrase match and shared bigrams into a score in [0, 1]."""
    query_tokens, text_tokens = tokenize(query), tokenize(text)
    if not query_tokens:
        return 0.0
    coverage = len(set(query_tokens) & set(text_tokens)) / len(set(query_tokens))
    phrase = 1.0 if normalize_text(query).strip() in normalize_text(text) else 0.0
    query_bigrams = set(itertools.pairwise(query_tokens))
    shared = query_bigrams & set(itertools.pairwise(text_tokens))
    bigrams = len(shared) / len(query_bigrams) if query_bigrams else coverage
    return 0.5 * coverage + 0.25 * phrase + 0.25 * bigrams


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "fastembed":
        return FastEmbedCrossEncoderReranker(
            settings.fastembed_reranker_model, settings.fastembed_cache_dir
        )
    if settings.reranker_provider == "lexical":
        return LexicalReranker()
    return None
