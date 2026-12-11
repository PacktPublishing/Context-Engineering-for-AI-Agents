"""Chapter 5: retrieval foundations — chunking, embeddings, a cosine index,
and a ``VectorSource`` that plugs retrieval into the Chapter 3 pipeline.

Chapter 8 reuses ``Embedder`` and ``VectorIndex`` unchanged to build a durable
vector-backed memory; Chapter 15's engine uses ``chunk_text`` to ingest
documents. Re-exported so callers can write
``from ctxkit.retrieval import chunk_text, Embedder, VectorIndex, VectorSource``.
"""

from __future__ import annotations

from .chunker import chunk_text
from .embeddings import Embedder
from .vector_index import IndexRecord, VectorIndex
from .vector_source import VectorSource, vector_source_from_documents

__all__ = [
    "chunk_text",
    "Embedder",
    "VectorIndex",
    "IndexRecord",
    "VectorSource",
    "vector_source_from_documents",
]
