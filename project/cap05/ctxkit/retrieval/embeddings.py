"""Chapter 5: turning text into vectors.

Real systems call a hosted embedding model (Voyage, OpenAI, Cohere). We keep
the interface provider-agnostic — ``embed(texts) -> list[list[float]]`` — and
ship a deterministic, dependency-free hashing bag-of-words fallback so every
example in the book runs offline. Swap ``provider`` for a real client and the
rest of ctxkit does not change.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Embedder:
    """Embed text into fixed-length vectors.

    With no ``provider`` this uses the hashing trick: every token is hashed
    into one of ``dim`` buckets and the resulting bag-of-words vector is
    L2-normalized. It is crude (no semantics beyond word overlap) but stable
    and fast, which is all the examples need. In production, pass a ``provider``
    with an ``embed(texts)`` method and this class just delegates.
    """

    def __init__(self, dim: int = 256, provider: Any | None = None) -> None:
        self.dim = dim
        self.provider = provider

    def _hash_embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            bucket = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.provider is not None:
            return self.provider.embed(texts)
        return [self._hash_embed(t) for t in texts]


if __name__ == "__main__":
    e = Embedder(dim=64)
    a, b = e.embed(["refund policy window", "refund window policy"])
    dot = sum(x * y for x, y in zip(a, b))
    print(f"cosine(similar phrases)={dot:.3f}")
