"""ctxkit — a context engine you build one chapter at a time.

State after Chapter 9:
- ``naive.py``    — Ch1 baseline: stuff everything into one prompt.
- ``tokens.py``   — Ch2: token estimation and counting.
- ``budget.py``   — Ch2: the ``Budget`` for a context window.
- ``core.py``     — Ch3: ``ContextItem`` and the ``Source`` protocol.
- ``pipeline.py`` — Ch3: ``ContextBuilder`` (retrieve -> assemble -> compress).
- ``template.py`` — Ch4: ``PromptTemplate`` — static instructions vs dynamic context.
- ``retrieval/``  — Ch5-6: chunking, embeddings, vector index, agentic retrieval.
- ``memory/``     — Ch7-8: buffer, rolling summary, vector, and graph memory.
- ``assembly.py`` — Ch9: ``Assembler`` — rank, dedup, pack under budget, order.
"""

__all__ = [
    "naive",
    "tokens",
    "budget",
    "core",
    "pipeline",
    "template",
    "retrieval",
    "memory",
    "assembly",
]
