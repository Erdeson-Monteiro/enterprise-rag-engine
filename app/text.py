import re
import unicodedata
from collections.abc import Iterator

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    """Strip accents and case, so "Férias" and "ferias" compare equal."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_text(text))


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]


def chunk_text(text: str, chunk_size: int = 400, chunk_overlap: int = 60) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters.

    Chunks end at sentence boundaries when possible and at word boundaries otherwise. Each one
    starts with up to `chunk_overlap` characters of the previous chunk to keep local context.
    """
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    chunks: list[str] = []
    current = ""
    for unit in _split_units(cleaned, chunk_size, chunk_overlap):
        candidate = f"{current} {unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        with_overlap = f"{_overlap_tail(current, chunk_overlap)} {unit}".strip()
        current = with_overlap if len(with_overlap) <= chunk_size else unit
    chunks.append(current)
    return chunks


def _split_units(text: str, chunk_size: int, chunk_overlap: int) -> Iterator[str]:
    """Yield sentences, breaking the ones that would not fit in a chunk at word boundaries."""
    piece_size = max(1, chunk_size - chunk_overlap - 1)
    for sentence in split_sentences(text):
        if len(sentence) <= chunk_size:
            yield sentence
            continue
        rest = sentence
        while len(rest) > piece_size:
            boundary = rest.rfind(" ", 1, piece_size + 1)
            cut = boundary if boundary > 0 else piece_size
            yield rest[:cut].rstrip()
            rest = rest[cut:].lstrip()
        if rest:
            yield rest


def _overlap_tail(text: str, size: int) -> str:
    """Return at most `size` trailing characters of `text`, without a leading partial word."""
    if size <= 0:
        return ""
    if len(text) <= size:
        return text
    tail = text[-size:]
    if not text[-size - 1].isspace():
        _, _, tail = tail.partition(" ")
    return tail.strip()
