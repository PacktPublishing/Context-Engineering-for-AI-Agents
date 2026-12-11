"""Chapter 7: the ``Memory`` Protocol — the contract every backend honors.

Memory is just two verbs. ``add`` records something the agent should be able
to use later; ``recall`` returns the items most relevant to a query, already
shaped as ``ContextItem`` so they drop straight into the Chapter 3 pipeline.

Keeping the surface this small is the whole point: a rolling summary, a vector
store, and a knowledge graph look completely different inside, yet a caller
(and the ``ContextBuilder``) treats them identically.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..core import ContextItem


@runtime_checkable
class Memory(Protocol):
    """Long-term or short-term store of prior information."""

    def add(self, text: str, **metadata: Any) -> None:
        """Record ``text`` (plus optional metadata) for later recall."""
        ...

    def recall(self, query: str, k: int = 5) -> list[ContextItem]:
        """Return up to ``k`` items most relevant to ``query``."""
        ...


class MemorySource:
    """Adapt any ``Memory`` into a pipeline ``Source``.

    This is the bridge that lets a memory feed the ``ContextBuilder``: the
    builder calls ``fetch(query)``, we call ``recall(query, k)``. One line, and
    every backend in this chapter becomes a first-class context source.
    """

    def __init__(self, memory: Memory, k: int = 5) -> None:
        self.memory = memory
        self.k = k

    def fetch(self, query: str) -> list[ContextItem]:
        return self.memory.recall(query, k=self.k)
