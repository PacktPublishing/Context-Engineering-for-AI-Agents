"""Chapter 8: vector-backed long-term memory.

A summary keeps the gist but blurs specifics. When the agent needs to recall an
exact fact from thousands of past turns — "what was that account ID?" — you
want semantic search, not a digest. ``VectorMemory`` embeds every fact you add
and retrieves the nearest ones at recall time, reusing Chapter 5's ``Embedder``
and ``VectorIndex`` verbatim. Nothing here is conversation-specific; it is a
durable store of facts that survives across sessions.
"""

from __future__ import annotations

from typing import Any

from ..core import ContextItem
from ..retrieval import Embedder, VectorIndex


class VectorMemory:
    """Durable memory with semantic recall over stored facts."""

    def __init__(self, embedder: Embedder | None = None, index: VectorIndex | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.index = index or VectorIndex()

    def add(self, text: str, **metadata: Any) -> None:
        vector = self.embedder.embed([text])[0]
        self.index.add(text=text, vector=vector, metadata=metadata)

    def recall(self, query: str, k: int = 5) -> list[ContextItem]:
        if len(self.index) == 0:
            return []
        query_vec = self.embedder.embed([query])[0]
        hits = self.index.search(query_vec, k=k)
        return [
            ContextItem(
                text=record.text,
                source="memory:vector",
                score=round(score, 4),
                metadata=record.metadata,
            ).ensure_tokens()
            for score, record in hits
        ]


if __name__ == "__main__":
    mem = VectorMemory()
    mem.add("The billing pipeline runs nightly at 02:00 UTC.", topic="schedule")
    mem.add("Alerts page the on-call engineer instead of emailing.", topic="alerting")
    mem.add("The source database is a read-only Postgres replica.", topic="source")
    for it in mem.recall("when does the pipeline run?", k=2):
        print(f"{it.score:.3f}  {it.text}")
