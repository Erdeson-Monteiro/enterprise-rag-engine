import re
import unicodedata

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    """Normalize text to ASCII-folded lowercase for accent-insensitive multilingual retrieval."""
    normalized = unicodedata.normalize("NFKD", text)
    without_accents = "".join(char for char in normalized if not unicodedata.combining(char))
    return without_accents.casefold()


def tokenize(text: str) -> list[str]:
    """Tokenize text consistently across embeddings, BM25, and reranking."""
    return _TOKEN_RE.findall(normalize_text(text))


def split_sentences(text: str) -> list[str]:
    """Split text into clean, non-empty sentences."""
    return [
        segment.strip() for segment in _SENTENCE_SPLIT_RE.split(text.strip()) if segment.strip()
    ]


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """Split long text into sentence-aware overlapping chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    overlap = min(chunk_overlap, max(0, chunk_size - 1))
    sentences = split_sentences(cleaned)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            step = max(1, chunk_size - overlap)
            for start in range(0, len(sentence), step):
                part = sentence[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
                if start + chunk_size >= len(sentence):
                    break
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:].strip() if overlap and current else ""
            if tail and len(f"{tail} {sentence}") <= chunk_size:
                current = f"{tail} {sentence}"
            else:
                current = sentence

    if current:
        chunks.append(current)

    return chunks
