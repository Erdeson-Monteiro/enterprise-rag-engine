import hashlib
import math
import re


class HashEmbedding:
    """Deterministic local embedding used until a hosted model is configured."""

    def __init__(self, size: int = 384) -> None:
        self.size = size

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        tokens = re.findall(r"\w+", text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self.size
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))
