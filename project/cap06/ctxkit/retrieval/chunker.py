"""Chapter 5: chunking — turn a document into retrievable units.

An embedding model gives one vector per chunk, so the chunk *is* the unit of
retrieval: too big and a hit drags in paragraphs of noise; too small and a
single fact gets split across two vectors and neither scores well. This is the
smallest sentence-packing chunker that behaves sensibly — greedily fill a chunk
up to ``max_tokens``, keep a little ``overlap`` so a fact on a boundary is not
lost. Chapters 8 and 15 feed these chunks straight into ``VectorMemory``.
"""

from __future__ import annotations

import re

from ..tokens import estimate_tokens


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_tokens: int = 80, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences into chunks of at most ``max_tokens`` tokens.

    ``overlap_sentences`` sentences from the tail of one chunk are repeated at
    the head of the next, so a claim spanning a boundary still lands intact in
    at least one chunk. Sentences longer than ``max_tokens`` become their own
    (oversized) chunk rather than being silently dropped.
    """
    sentences = _sentences(text)
    if not sentences:
        return []
    chunks: list[str] = []
    current: list[str] = []
    used = 0
    for sentence in sentences:
        cost = estimate_tokens(sentence)
        if current and used + cost > max_tokens:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            used = sum(estimate_tokens(s) for s in current)
        current.append(sentence)
        used += cost
    if current:
        chunks.append(" ".join(current))
    return chunks


if __name__ == "__main__":
    doc = (
        "The Meridian ETL job runs nightly at 02:00 UTC. It reads from a "
        "read-only Postgres replica. Alerts page the on-call engineer. "
        "Retries use exponential backoff, capped at five attempts."
    )
    for i, c in enumerate(chunk_text(doc, max_tokens=20), start=1):
        print(f"[chunk {i}] {c}")
