"""ctxkit.memory — memory as a context source.

State after Chapter 7:
- ``base.py``   — the ``Memory`` protocol (``add``/``recall``) and the
                  ``MemorySource`` adapter that plugs memory into the builder.
- ``buffer.py`` — ``ConversationBuffer``: short-term, budget-bounded working
                  memory with oldest-first eviction.

Chapter 8 adds durable backends here: ``summary.py`` (rolling summary),
``vector.py`` (vector-backed long-term memory), ``graph.py`` (entity memory).
"""

from .base import Memory, MemorySource
from .buffer import ConversationBuffer, Turn

__all__ = ["Memory", "MemorySource", "ConversationBuffer", "Turn"]
