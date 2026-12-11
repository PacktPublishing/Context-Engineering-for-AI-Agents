"""ctxkit — a context engine you build one chapter at a time.

Final state (Chapter 15):
- ``naive.py``    — Ch1 baseline: stuff everything into one prompt.
- ``tokens.py``   — Ch2: token estimation and counting.
- ``budget.py``   — Ch2: the ``Budget`` for a context window.
- ``core.py``     — Ch3: ``ContextItem`` and the ``Source`` protocol.
- ``pipeline.py`` — Ch3: ``ContextBuilder`` (retrieve -> assemble -> compress).
- ``template.py`` — Ch4: ``PromptTemplate`` — static vs dynamic context.
- ``retrieval/``  — Ch5-6: chunking, embeddings, vector index.
- ``memory/``     — Ch7-8: buffer, rolling summary, vector, graph memory.
- ``assembly.py`` — Ch9: the ``Assembler`` (rank, dedup, order, pack).
- ``compress.py`` — Ch10: extractive/abstractive compressors, compress-to-budget.
- ``tools.py``    — Ch11: tool definitions and structured blocks as context.
- ``session.py``  — Ch12: the ``Session`` — long-horizon multi-turn control.
- ``evals.py``    — Ch13: metrics for context quality + an eval harness.
- ``cache.py``    — Ch14: prompt caching + a client-side memo cache.
- ``cost.py``     — Ch14: token-cost accounting, request budgets, latency.
- ``engine.py``   — Ch15: the ``ContextEngine`` — everything behind one call.

Run the capstone demo with ``python3 -m ctxkit`` (offline).
"""

from .engine import BuildResult, ContextEngine

__all__ = [
    "ContextEngine",
    "BuildResult",
    "naive",
    "tokens",
    "budget",
    "core",
    "pipeline",
    "template",
    "assembly",
    "compress",
    "tools",
    "session",
    "evals",
    "cache",
    "cost",
    "engine",
]
