"""ctxkit — a context engine you build one chapter at a time.

State after Chapter 3:
- ``naive.py``    — Ch1 baseline: stuff everything into one prompt.
- ``tokens.py``   — Ch2: token estimation and counting.
- ``budget.py``   — Ch2: the ``Budget`` for a context window.
- ``core.py``     — Ch3: ``ContextItem``, the ``Source`` protocol, ``ListSource``.
- ``pipeline.py`` — Ch3: ``ContextBuilder`` (retrieve -> assemble -> compress).
"""

__all__ = ["naive", "tokens", "budget", "core", "pipeline"]
