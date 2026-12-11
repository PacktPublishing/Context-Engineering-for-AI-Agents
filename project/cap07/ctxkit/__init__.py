"""ctxkit — a context engine you build one chapter at a time.

State after Chapter 7:
- ``naive.py``    — Ch1 baseline: stuff everything into one prompt.
- ``tokens.py``   — Ch2: token estimation and counting.
- ``budget.py``   — Ch2: the ``Budget`` for a context window.
- ``core.py``     — Ch3: ``ContextItem`` and the ``Source`` protocol.
- ``pipeline.py`` — Ch3: ``ContextBuilder`` (retrieve -> assemble -> compress).
- ``template.py`` — Ch4: ``PromptTemplate`` — static instructions vs dynamic context.
- ``memory/``     — Ch7: ``Memory`` protocol, ``MemorySource``, ``ConversationBuffer``.
"""

__all__ = ["naive", "tokens", "budget", "core", "pipeline", "template", "memory"]
