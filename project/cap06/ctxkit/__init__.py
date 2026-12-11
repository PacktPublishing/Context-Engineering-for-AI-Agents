"""ctxkit — a context engine you build one chapter at a time.

State after Chapter 6:
- ``naive.py``    — Ch1 baseline: stuff everything into one prompt.
- ``tokens.py``   — Ch2: token estimation and counting.
- ``budget.py``   — Ch2: the ``Budget`` for a context window.
- ``core.py``     — Ch3: ``ContextItem`` and the ``Source`` protocol.
- ``pipeline.py`` — Ch3: ``ContextBuilder`` (retrieve -> assemble -> compress).
- ``template.py`` — Ch4: ``PromptTemplate`` — static instructions vs dynamic context.
- ``retrieval/``  — Ch5: chunking, ``Embedder``, ``VectorIndex``, ``VectorSource``.
- ``retrieval/agentic.py`` — Ch6: ``QueryPlanner`` and ``AgenticRetriever``.
"""

__all__ = ["naive", "tokens", "budget", "core", "pipeline", "template", "retrieval"]
