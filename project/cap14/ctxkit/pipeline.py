"""Chapter 3: the ``ContextBuilder`` — a fixed pipeline for turning raw
sources into a budgeted list of context items.

The stages never change: retrieve -> assemble -> compress. Chapter 3 wired them
with honest stubs; Chapters 9 and 10 make each real:

- **Chapter 9** — ``assemble`` delegates to the ``Assembler`` (recency, dedup,
  positional ordering, budget-aware packing).
- **Chapter 10** — ``compress`` delegates to ``compress_to_budget`` as the final
  safety net: if anything still overruns the budget, it is shrunk (extractive,
  or abstractive when a ``client`` is supplied) instead of dropped.

Because the ``build()`` shape never changed, every caller inherits the upgrades
for free.
"""

from __future__ import annotations

from typing import Any

from .assembly import Assembler
from .budget import Budget
from .compress import compress_to_budget
from .core import ContextItem, Source


class ContextBuilder:
    """Assembles context for a query from one or more sources, under a budget."""

    def __init__(
        self,
        sources: list[Source],
        budget: Budget,
        assembler: Assembler | None = None,
        client: Any | None = None,
    ) -> None:
        self.sources = sources
        self.budget = budget
        # Chapter 9: real assembly.  Chapter 10: optional client for LLM
        # (abstractive) compression; offline it degrades to extractive.
        self.assembler = assembler or Assembler(budget)
        self.client = client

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
        """Stage 3 — shrink whatever still overruns the budget (Chapter 10)."""
        return compress_to_budget(items, self.budget, client=self.client)

    def build(self, query: str) -> list[ContextItem]:
        """Run the full pipeline and return budgeted, ready-to-render items."""
        items = self.retrieve(query)
        items = self.assemble(items)
        items = self.compress(items)
        return items
