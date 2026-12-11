"""Retrieval: chunking, embeddings, a cosine index, a ``VectorSource``, and the
Chapter 6 agentic retriever.

Chapter 8 reuses ``Embedder`` and ``VectorIndex`` unchanged to build a durable
vector-backed memory; Chapter 15's engine uses ``chunk_text`` to ingest
documents.
"""

from __future__ import annotations

from .agentic import AgenticRetriever, QueryPlan, QueryPlanner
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
    "QueryPlanner",
    "QueryPlan",
    "AgenticRetriever",
]
