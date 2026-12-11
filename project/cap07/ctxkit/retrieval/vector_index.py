"""Chapter 5: a tiny in-memory vector index with cosine search.

This is the smallest thing that behaves like a real vector store: you ``add``
text plus its vector, then ``search`` with a query vector and get the nearest
records back by cosine similarity. Chapter 8's ``VectorMemory`` stores durable
facts here; a production system swaps this for FAISS/pgvector/a managed store
behind the same two methods.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class IndexRecord:
    text: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class VectorIndex:
    """Add records, search by cosine similarity. No external dependencies."""

    def __init__(self) -> None:
        self._records: list[IndexRecord] = []

    def __len__(self) -> int:
        return len(self._records)

    def add(self, text: str, vector: list[float], metadata: dict[str, Any] | None = None) -> None:
        self._records.append(IndexRecord(text=text, vector=vector, metadata=metadata or {}))

    def search(self, vector: list[float], k: int = 5) -> list[tuple[float, IndexRecord]]:
        scored = [(_cosine(vector, r.vector), r) for r in self._records]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:k]
