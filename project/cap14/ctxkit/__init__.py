"""ctxkit — a context engine you build one chapter at a time.

State after Chapter 14:
- ``naive.py``    — Ch1 baseline: stuff everything into one prompt.
- ``tokens.py``   — Ch2: token estimation and counting.
- ``budget.py``   — Ch2: the ``Budget`` for a context window.
- ``core.py``     — Ch3: ``ContextItem`` and the ``Source`` protocol.
- ``pipeline.py`` — Ch3: ``ContextBuilder`` (retrieve -> assemble -> compress).
- ``template.py`` — Ch4: ``PromptTemplate`` — static vs dynamic context.
- ``retrieval/``  — Ch5-6: chunking, embeddings, vector index, agentic retrieval.
- ``memory/``     — Ch7-8: buffer, rolling summary, vector, graph memory.
- ``assembly.py`` — Ch9: the ``Assembler`` (rank, dedup, order, pack).
- ``compress.py`` — Ch10: extractive/abstractive compressors, compress-to-budget.
- ``session.py``  — Ch12: the ``Session`` — long-horizon multi-turn control.
- ``cache.py``    — Ch14: prompt caching (cache_control) + local memo cache.
- ``cost.py``     — Ch14: token cost accounting, per-request budget, latency.
"""

__all__ = [
    "naive",
    "tokens",
    "budget",
    "core",
    "pipeline",
    "template",
    "assembly",
    "compress",
    "session",
    "cache",
    "cost",
]
