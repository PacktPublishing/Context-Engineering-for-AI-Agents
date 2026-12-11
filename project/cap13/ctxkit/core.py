"""Chapter 3: the two core abstractions every later chapter builds on.

``ContextItem`` is a single, self-describing piece of candidate context.
``Source`` is anything that can produce items for a query — a vector index,
a memory store, a tool result. Everything downstream speaks these two types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .tokens import count_tokens


@dataclass
class ContextItem:
    """One candidate piece of context, with everything the pipeline needs to
    rank, budget, and format it later."""

    text: str
    source: str
    score: float = 0.0
    tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def ensure_tokens(self) -> ContextItem:
        """Fill ``tokens`` from ``text`` if it was not set at creation."""
        if self.tokens <= 0:
            self.tokens = count_tokens(self.text)
        return self


@runtime_checkable
class Source(Protocol):
    """Anything that yields context for a query. Chapters 5-8 implement real
    sources (vector search, memory); for now any object with ``fetch`` works."""

    def fetch(self, query: str) -> list[ContextItem]: ...


class ListSource:
    """A trivial in-memory source, handy for demos and tests. It returns its
    fixed items regardless of the query (real sources use the query to search)."""

    def __init__(self, name: str, texts: list[str]) -> None:
        self.name = name
        self._items = [ContextItem(text=t, source=name).ensure_tokens() for t in texts]

    def fetch(self, query: str) -> list[ContextItem]:
        return list(self._items)
