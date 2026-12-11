"""Chapter 8: lightweight entity / knowledge-graph memory.

Summaries blur specifics; vector search finds isolated facts but not how they
connect. When the useful answer is a *chain* — "who owns the service that
depends on the database that just failed?" — you want a graph. ``GraphMemory``
extracts (subject, relation, object) triples as you add text, then recalls by
walking the neighborhood of the entities in the query.

Extraction here is a deterministic offline heuristic (capitalized entities +
the words between them) so the class runs with no network. In production you
swap ``_extract`` for an LLM call — same triples, far better recall on messy
prose. This is exactly the pattern behind graph-RAG systems.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from ..core import ContextItem

_ENTITY = re.compile(r"[A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*")
_STOP = {"the", "a", "an", "also", "when", "what", "this", "that", "it", "and", "to", "of"}


@dataclass
class Triple:
    subject: str
    relation: str
    object: str
    text: str = ""  # the sentence it came from, kept for provenance

    def sentence(self) -> str:
        return f"{self.subject} {self.relation} {self.object}."


@dataclass
class GraphMemory:
    """An entity/relation store with neighborhood recall."""

    triples: list[Triple] = field(default_factory=list)
    # lowercased entity -> indices of triples it participates in
    _adj: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))

    def add(self, text: str, **metadata: Any) -> None:
        for triple in self._extract(text):
            idx = len(self.triples)
            self.triples.append(triple)
            self._adj[triple.subject.lower()].add(idx)
            self._adj[triple.object.lower()].add(idx)

    # --- extraction -------------------------------------------------------
    @staticmethod
    def _entities(sentence: str) -> list[str]:
        out: list[str] = []
        for m in _ENTITY.finditer(sentence):
            term = m.group().strip()
            if term.lower() not in _STOP:
                out.append(term)
        return out

    @staticmethod
    def _clean_relation(raw: str) -> str:
        words = [w for w in raw.lower().split()]
        while words and words[0] in _STOP:
            words.pop(0)
        while words and words[-1] in _STOP:
            words.pop()
        return " ".join(words) or "related to"

    def _extract(self, text: str) -> list[Triple]:
        triples: list[Triple] = []
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
            if not sentence:
                continue
            spans = list(_ENTITY.finditer(sentence))
            spans = [s for s in spans if s.group().strip().lower() not in _STOP]
            for a, b in zip(spans, spans[1:]):
                relation = self._clean_relation(sentence[a.end():b.start()])
                triples.append(
                    Triple(
                        subject=a.group().strip(),
                        relation=relation,
                        object=b.group().strip(),
                        text=sentence.strip(),
                    )
                )
        return triples

    # --- recall -----------------------------------------------------------
    def recall(self, query: str, k: int = 5, hops: int = 1) -> list[ContextItem]:
        """Return triples in the neighborhood of the query's entities.

        Seeds are entities from the query that we already know about. We then
        expand outward up to ``hops`` edges, scoring closer triples higher.
        """
        seeds = [e.lower() for e in self._entities(query) if e.lower() in self._adj]
        if not seeds:
            return []

        visited: set[str] = set(seeds)
        frontier: set[str] = set(seeds)
        chosen: list[tuple[int, int]] = []  # (distance, triple_idx)
        seen_idx: set[int] = set()

        for distance in range(hops + 1):
            next_frontier: set[str] = set()
            for entity in frontier:
                for idx in self._adj.get(entity, set()):
                    if idx not in seen_idx:
                        seen_idx.add(idx)
                        chosen.append((distance, idx))
                    t = self.triples[idx]
                    for endpoint in (t.subject.lower(), t.object.lower()):
                        if endpoint not in visited:
                            visited.add(endpoint)
                            next_frontier.add(endpoint)
            frontier = next_frontier
            if not frontier:
                break

        chosen.sort(key=lambda pair: pair[0])  # closest hops first
        items: list[ContextItem] = []
        for distance, idx in chosen[:k]:
            t = self.triples[idx]
            items.append(
                ContextItem(
                    text=t.sentence(),
                    source="memory:graph",
                    score=round(1.0 / (1 + distance), 4),
                    metadata={"hops": distance, "relation": t.relation},
                ).ensure_tokens()
            )
        return items


if __name__ == "__main__":
    g = GraphMemory()
    g.add("Ada owns the Billing service.")
    g.add("Billing depends on Postgres.")
    g.add("Postgres runs on Aurora.")
    print("triples:")
    for t in g.triples:
        print(" ", t.sentence())
    print("\nrecall 'who is affected if Postgres fails?' (2 hops):")
    for it in g.recall("Postgres", k=5, hops=2):
        print(f"  [{it.metadata['hops']} hop] {it.text}")
