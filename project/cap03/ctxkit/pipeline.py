"""Chapter 3: the ``ContextBuilder`` — a fixed pipeline for turning raw
sources into a budgeted list of context items.

The stages never change: retrieve -> assemble -> compress. Chapter 3 wires
them with honest stubs; Chapters 5-10 replace each stub with a real
implementation. Because the shape is stable, the rest of ctxkit — including
Chapter 4's template — can depend on ``build()`` today and inherit the
upgrades for free.
"""

from __future__ import annotations

from .budget import Budget
from .core import ContextItem, Source


class ContextBuilder:
    """Assembles context for a query from one or more sources, under a budget."""

    def __init__(self, sources: list[Source], budget: Budget) -> None:
        self.sources = sources
        self.budget = budget

    def retrieve(self, query: str) -> list[ContextItem]:
        """Stage 1 — gather candidates from every source."""
        items: list[ContextItem] = []
        for source in self.sources:
            for item in source.fetch(query):
                items.append(item.ensure_tokens())
        return items

    def assemble(self, items: list[ContextItem]) -> list[ContextItem]:
        """Stage 2 — order by score, then greedily pack under the budget.

        Chapter 9 makes this smart (recency, dedup, positional ordering).
        For now: highest score first, drop what does not fit.
        """
        ranked = sorted(items, key=lambda it: it.score, reverse=True)
        packed: list[ContextItem] = []
        used = 0
        for item in ranked:
            if used + item.tokens <= self.budget.remaining():
                packed.append(item)
                used += item.tokens
        return packed

    def compress(self, items: list[ContextItem]) -> list[ContextItem]:
        """Stage 3 — shrink items that survived assembly.

        Chapter 10 does real extractive/abstractive compression. The stub is
        an honest pass-through so the pipeline runs end to end today.
        """
        return items

    def build(self, query: str) -> list[ContextItem]:
        """Run the full pipeline and return budgeted, ready-to-render items."""
        items = self.retrieve(query)
        items = self.assemble(items)
        items = self.compress(items)
        return items
