import itertools
from typing import Protocol

from app.schemas import ScoreBreakdown, SearchResult
from app.text import normalize_text, tokenize


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int
    ) -> list[SearchResult]: ...


class LexicalCrossReranker:
    """Fast, deterministic cross-feature reranker for precision refinement.

    Combines base hybrid score with query token coverage, bigram order overlap,
    exact phrase matching, and term proximity—serving as a zero-latency default
    behind the same Protocol as a neural Cross-Encoder.
    """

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


def _term_proximity_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Score how tightly matched query terms appear together in the document."""
    if len(query_tokens) < 2 or not doc_tokens:
        return 0.0
    target_set = set(query_tokens)
    positions = [idx for idx, token in enumerate(doc_tokens) if token in target_set]
    if len(positions) < 2:
        return 0.0

    # Find smallest span covering at least 2 distinct query tokens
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
