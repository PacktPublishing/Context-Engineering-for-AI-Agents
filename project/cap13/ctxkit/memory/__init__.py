"""Memory backends for ctxkit.

Chapter 7 defined the ``Memory`` Protocol and the short-term
``ConversationBuffer``. Chapter 8 adds three long-term / episodic backends —
all implementing the same Protocol, all convertible into a pipeline ``Source``
via ``MemorySource``:

- ``RollingSummaryMemory`` — compresses old turns into a running summary.
- ``VectorMemory``          — durable semantic recall over stored facts.
- ``GraphMemory``           — entity/relation store, recall by neighborhood.
"""

from __future__ import annotations

from .base import Memory, MemorySource
from .buffer import ConversationBuffer
from .graph import GraphMemory, Triple
from .summary import RollingSummaryMemory
from .vector import VectorMemory

__all__ = [
    "Memory",
    "MemorySource",
    "ConversationBuffer",
    "RollingSummaryMemory",
    "VectorMemory",
    "GraphMemory",
    "Triple",
]
