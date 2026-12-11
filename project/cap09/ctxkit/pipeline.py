"""Chapter 3: the ``ContextBuilder`` — a fixed pipeline for turning raw
sources into a budgeted list of context items.

The stages never change: retrieve -> assemble -> compress. Chapter 3 wired them
with honest stubs. **Chapter 9 upgrades ``assemble``**: instead of a naive
score sort, it delegates to the ``Assembler`` (recency, dedup, positional
ordering, budget-aware packing). ``compress`` is still a pass-through until
Chapter 10. Because the ``build()`` shape never changed, everything built on top
of it inherits the smarter assembly for free.
"""

from __future__ import annotations

from .assembly import Assembler
from .budget import Budget
from .core import ContextItem, Source


class ContextBuilder:
    """Assembles context for a query from one or more sources, under a budget."""

    def __init__(
        self,
        sources: list[Source],
        budget: Budget,
        assembler: Assembler | None = None,
    ) -> None:
        self.sources = sources
        self.budget = budget
        # Chapter 9: assembly is now a real, swappable component.
        self.assembler = assembler or Assembler(budget)

    def retrieve(self, query: str) -> list[ContextItem]:
        """Stage 1 — gather candidates from every source."""
        items: list[ContextItem] = []
        for source in self.sources:
            for item in source.fetch(query):
                items.append(item.ensure_tokens())
        return items

    def assemble(self, items: list[ContextItem]) -> list[ContextItem]:
        """Stage 2 — rank, dedup, order, and pack under the budget (Chapter 9)."""
        return self.assembler.assemble(items)

    def compress(self, items: list[ContextItem]) -> list[ContextItem]:
        """Stage 3 — pass-through until Chapter 10 makes it real."""
        return items

    def build(self, query: str) -> list[ContextItem]:
        """Run the full pipeline and return budgeted, ready-to-render items."""
        items = self.retrieve(query)
        items = self.assemble(items)
        items = self.compress(items)
        return items
