"""Chapter 9: the ``Assembler`` — turn a bag of candidates into an ordered,
deduplicated, budget-fitting context block.

This is a SPEC-CONSISTENT copy carried into Chapter 12 so the session code
runs standalone. Chapter 9 is where you build it for real; the shape is:
rank by score (recency breaks ties) -> dedup -> pack under ``Budget`` ->
order so the strongest items sit near the instruction AND near the question
(the two positions the model attends to most — the "lost in the middle" fix).
"""

from __future__ import annotations

from dataclasses import dataclass

from .budget import Budget
from .core import ContextItem


@dataclass
class Assembler:
    """Order and pack ``ContextItem``s to fit a token budget."""

    budget: Budget

    def _dedup(self, items: list[ContextItem]) -> list[ContextItem]:
        """Drop exact-text repeats, keeping the highest-scoring copy."""
        best: dict[str, ContextItem] = {}
        for it in items:
            key = it.text.strip()
            if key not in best or it.score > best[key].score:
                best[key] = it
        return list(best.values())

    def _rank(self, items: list[ContextItem]) -> list[ContextItem]:
        """Highest score first; more recent turns win ties.

        ``metadata['recency']`` (or ``'turn'``) is an integer that grows with
        time. Absent it, recency is 0 and score alone decides.
        """
        def recency(it: ContextItem) -> int:
            meta = it.metadata
            return int(meta.get("recency", meta.get("turn", 0)))

        return sorted(items, key=lambda it: (it.score, recency(it)), reverse=True)

    def _pack(self, ranked: list[ContextItem]) -> list[ContextItem]:
        """Greedily keep items while they fit under the remaining budget."""
        packed: list[ContextItem] = []
        used = 0
        limit = self.budget.remaining()
        for it in ranked:
            if used + it.tokens <= limit:
                packed.append(it)
                used += it.tokens
        return packed

    @staticmethod
    def _order(packed: list[ContextItem]) -> list[ContextItem]:
        """Fold the ranked list so the best items land at both ends.

        Rank 1 goes last (closest to the question), rank 2 goes first, and the
        rest alternate inward. Weak items end up buried in the middle, where
        long-context models pay the least attention.
        """
        head: list[ContextItem] = []
        tail: list[ContextItem] = []
        for i, it in enumerate(packed):  # packed is already best-first
            (tail if i % 2 == 0 else head).append(it)
        return head + list(reversed(tail))

    def assemble(self, items: list[ContextItem]) -> list[ContextItem]:
        """Full pass: dedup -> rank -> pack under budget -> position order."""
        deduped = self._dedup([it.ensure_tokens() for it in items])
        ranked = self._rank(deduped)
        packed = self._pack(ranked)
        return self._order(packed)


if __name__ == "__main__":
    budget = Budget(total=120, reserved_for_output=0)
    raw = [
        ContextItem("least relevant note", "notes", score=0.2),
        ContextItem("most relevant fact", "facts", score=0.9),
        ContextItem("most relevant fact", "facts", score=0.9),  # dup
        ContextItem("moderately useful detail", "notes", score=0.5),
    ]
    for it in Assembler(budget).assemble(raw):
        print(f"{it.score:>3} {it.source:<6} {it.text}")
