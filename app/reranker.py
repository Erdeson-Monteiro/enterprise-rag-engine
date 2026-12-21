import itertools
import math
import os
from typing import Any, Protocol

from app.config import Settings
from app.schemas import ScoreBreakdown, SearchResult
from app.text import normalize_text, tokenize


class Reranker(Protocol):
    @property
    def provider_name(self) -> str: ...

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int
    ) -> list[SearchResult]: ...


class FastEmbedCrossEncoderReranker:
    """Real multilingual neural Cross-Encoder reranker via FastEmbed (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3-int8",
        cache_dir: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        if model is not None:
            self._model = model
        else:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            resolved_cache = cache_dir or os.getenv("FASTEMBED_CACHE_DIR")
            self._model = TextCrossEncoder(model_name=model_name, cache_dir=resolved_cache)

    @property
    def provider_name(self) -> str:
        return f"fastembed:{self._model_name}"

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not candidates:
            return []

        texts = [candidate.text for candidate in candidates]
        raw_logits = [float(score) for score in self._model.rerank(query, texts)]

        reranked: list[SearchResult] = []
        for candidate, logit in zip(candidates, raw_logits, strict=True):
            calibrated = round(_sigmoid(logit), 6)
            breakdown = (
                ScoreBreakdown(
                    vector=candidate.scores.vector,
                    lexical=candidate.scores.lexical,
                    fused=candidate.scores.fused,
                    rerank=calibrated,
                )
                if candidate.scores is not None
                else ScoreBreakdown(
                    vector=0.0, lexical=0.0, fused=candidate.score, rerank=calibrated
                )
            )
            reranked.append(
                SearchResult(
                    id=candidate.id,
                    text=candidate.text,
                    score=calibrated,
                    metadata=candidate.metadata,
                    scores=breakdown,
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


class LexicalCrossReranker:
    """Deterministic lexical cross-feature reranker for offline unit tests and CPU-minimal runs."""

    @property
    def provider_name(self) -> str:
        return "lexical"

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not candidates:
            return []

        query_norm = normalize_text(query).strip()
        query_tokens = tokenize(query)
        unique_query_tokens = set(query_tokens)
        query_bigrams = set(itertools.pairwise(query_tokens))

        reranked: list[SearchResult] = []
        for candidate in candidates:
            doc_norm = normalize_text(candidate.text)
            doc_tokens = tokenize(candidate.text)
            doc_token_set = set(doc_tokens)

            coverage = (
                len(unique_query_tokens & doc_token_set) / len(unique_query_tokens)
                if unique_query_tokens
                else 0.0
            )
            exact_phrase = 1.0 if query_norm and query_norm in doc_norm else 0.0

            if query_bigrams:
                doc_bigrams = set(itertools.pairwise(doc_tokens))
                bigram_overlap = len(query_bigrams & doc_bigrams) / len(query_bigrams)
            else:
                bigram_overlap = coverage

            proximity = _term_proximity_score(query_tokens, doc_tokens)
            cross_signal = (
                0.45 * coverage + 0.25 * exact_phrase + 0.15 * bigram_overlap + 0.15 * proximity
            )
            final_score = round(min(1.0, 0.65 * candidate.score + 0.35 * cross_signal), 6)

            breakdown = (
                ScoreBreakdown(
                    vector=candidate.scores.vector,
                    lexical=candidate.scores.lexical,
                    fused=candidate.scores.fused,
                    rerank=round(cross_signal, 6),
                )
                if candidate.scores is not None
                else None
            )
            reranked.append(
                SearchResult(
                    id=candidate.id,
                    text=candidate.text,
                    score=final_score,
                    metadata=candidate.metadata,
                    scores=breakdown,
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp_neg = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(max(value, -60.0))
    return exp_pos / (1.0 + exp_pos)


def _term_proximity_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    if len(query_tokens) < 2 or not doc_tokens:
        return 0.0
    target_set = set(query_tokens)
    positions = [idx for idx, token in enumerate(doc_tokens) if token in target_set]
    if len(positions) < 2:
        return 0.0

    best_span: int | None = None
    for i in range(len(positions) - 1):
        left_tok = doc_tokens[positions[i]]
        right_tok = doc_tokens[positions[i + 1]]
        if left_tok != right_tok:
            span = positions[i + 1] - positions[i]
            if best_span is None or span < best_span:
                best_span = span

    if best_span is None:
        return 0.0
    return 1.0 / float(best_span)


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "none":
        return None
    if settings.reranker_provider == "fastembed":
        return FastEmbedCrossEncoderReranker(
            model_name=settings.fastembed_reranker_model,
            cache_dir=settings.fastembed_cache_dir,
        )
    return LexicalCrossReranker()
