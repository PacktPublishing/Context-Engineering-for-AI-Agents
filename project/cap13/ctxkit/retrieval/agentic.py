"""Chapter 6: agentic retrieval.

Chapter 5 gave you single-shot retrieval: one query in, top-k passages out.
That fails the moment a question has several parts, or when the answer to part
one is the key you need to look up part two. This module makes retrieval a
*loop* an agent drives:

    plan -> search -> observe -> refine -> stop

``QueryPlanner`` rewrites/decomposes the user question into focused
sub-queries (LLM-backed with ``claude-sonnet-5``; deterministic offline stub by
default). ``AgenticRetriever`` runs the loop: it treats the Chapter 5
``Embedder`` + ``VectorIndex`` pair as a search *tool*, observes what came back,
refines via pseudo-relevance feedback to chase multi-hop answers, and stops on
coverage, budget, or a hop limit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..budget import Budget
from ..core import ContextItem
from .embeddings import Embedder
from .vector_index import VectorIndex

PLANNER_MODEL = "claude-sonnet-5"


# --------------------------------------------------------------------------- #
# Query planning
# --------------------------------------------------------------------------- #
@dataclass
class QueryPlan:
    """The output of planning: the original question and the sub-queries a
    retriever should chase to answer it."""

    original: str
    sub_queries: list[str]


class QueryPlanner:
    """Rewrites a user question into one or more retrievable sub-queries.

    With no ``client`` it uses a deterministic heuristic so the book runs
    offline. Pass an Anthropic client to let ``claude-sonnet-5`` do the
    decomposition — the return shape is identical, so nothing downstream cares.
    """

    def __init__(self, client: Any | None = None, model: str = PLANNER_MODEL) -> None:
        self.client = client
        self.model = model

    def plan(self, question: str) -> QueryPlan:
        if self.client is not None:
            try:
                return self._plan_llm(question)
            except Exception:
                # Planning must never be the thing that takes retrieval down.
                pass
        return QueryPlan(question, self._plan_offline(question))

    # -- offline deterministic planner --------------------------------------
    def _plan_offline(self, question: str) -> list[str]:
        """Decompose a compound question with two cheap, robust rules:

        1. Pull a shared *subject* off the front ("For order #A-7742, ...") so
           every sub-query keeps the thing the question is about.
        2. Split the remainder on coordinating conjunctions ("and", ";").
        """
        q = question.strip()
        subject = ""
        m = re.match(r"(?:for|regarding|about|on)\s+(.+?),\s*(.+)", q, re.IGNORECASE)
        if m:
            subject, rest = m.group(1).strip(), m.group(2).strip()
        else:
            rest = q

        pieces = re.split(r"\s+and\s+|;\s*|,\s+and\s+", rest, flags=re.IGNORECASE)
        subs: list[str] = []
        for piece in pieces:
            piece = piece.strip(" ?.")
            if not piece:
                continue
            sub = f"{subject} {piece}".strip() if subject else piece
            if sub not in subs:
                subs.append(sub)
        return subs or [q]

    # -- LLM planner --------------------------------------------------------
    def _plan_llm(self, question: str) -> QueryPlan:
        system = (
            "You decompose a user's question into a minimal set of standalone "
            "search queries for a vector database. Rules: keep the shared "
            "subject in every query; one distinct information need per query; "
            "no filler words. Reply ONLY with a JSON array of strings."
        )
        resp = self.client.messages.create(  # type: ignore[union-attr]
            model=self.model,
            max_tokens=512,
            system=system,
            messages=[{"role": "user", "content": question}],
        )
        raw = resp.content[0].text.strip()
        subs = json.loads(raw)
        subs = [str(s).strip() for s in subs if str(s).strip()]
        return QueryPlan(question, subs or [question])


# --------------------------------------------------------------------------- #
# Agentic retrieval loop
# --------------------------------------------------------------------------- #
@dataclass
class HopTrace:
    """One turn of the loop, for observability."""

    query: str
    hop: int
    scores: list[float]
    gained: int


@dataclass
class AgenticRetriever:
    """Iterative, tool-driven retrieval over a ``VectorIndex``.

    The index is exposed to the loop as a single tool — ``search(query)`` — the
    same shape you would register with the Claude Messages API tool-use loop.
    Here we drive it in Python so the mechanics are visible and the demo runs
    offline; the control flow is identical either way.
    """

    index: VectorIndex
    embedder: Embedder
    planner: QueryPlanner = field(default_factory=QueryPlanner)
    k: int = 4
    max_hops: int = 3
    max_searches: int = 12
    score_floor: float = 0.10
    budget: Budget | None = None
    trace: list[HopTrace] = field(default_factory=list)

    # The tool the loop drives. It embeds the query, searches the Chapter 5
    # index, and adapts the (score, record) hits to ContextItems so the rest of
    # ctxkit treats a hop like any other retrieval hit.
    def search(self, query: str) -> list[ContextItem]:
        query_vector = self.embedder.embed([query])[0]
        hits = self.index.search(query_vector, self.k)
        return [
            ContextItem(
                text=record.text,
                source="kb",
                score=score,
                metadata=dict(record.metadata),
            ).ensure_tokens()
            for score, record in hits
        ]

    def retrieve(self, question: str) -> list[ContextItem]:
        self.trace = []
        plan = self.planner.plan(question)
        # Frontier of (query, hop_depth). Seeded with the planned sub-queries.
        frontier: list[tuple[str, int]] = [(q, 0) for q in plan.sub_queries]
        collected: dict[str, ContextItem] = {}
        used_tokens = 0
        searches = 0

        while frontier and searches < self.max_searches:
            query, hop = frontier.pop(0)
            hits = self.search(query)
            searches += 1

            best: ContextItem | None = hits[0] if hits else None
            gained = 0
            for hit in hits:
                if hit.score < self.score_floor or hit.text in collected:
                    continue
                # Budget awareness: stop before we overflow the window.
                if self.budget is not None and used_tokens + hit.tokens > self.budget.remaining():
                    self.trace.append(HopTrace(query, hop, [round(h.score, 3) for h in hits], gained))
                    return list(collected.values())
                collected[hit.text] = hit
                used_tokens += hit.tokens
                gained += 1

            self.trace.append(HopTrace(query, hop, [round(h.score, 3) for h in hits], gained))

            # Refine (multi-hop): only chase a follow-up when this query
            # actually taught us something new, and we are under the hop limit.
            # Pseudo-relevance feedback: fold the best passage into the next
            # query so entities we just discovered steer the next search.
            if gained and best is not None and hop < self.max_hops:
                refined = f"{query} {best.text}"
                frontier.append((refined, hop + 1))

        return list(collected.values())


# --------------------------------------------------------------------------- #
# Demo: agentic beats single-shot on a multi-part, multi-hop question
# --------------------------------------------------------------------------- #
def _corpus() -> list[str]:
    return [
        "Order #A-7742 was placed by Dana Okonkwo on the Gold membership plan.",
        "Order #A-7742 shipped on 2026-02-03 from the Lisbon warehouse.",
        "The Gold plan grants a 45-day refund window and free returns.",
        "The Silver plan grants a 14-day refund window.",
        "The Bronze plan has no refund window; all sales are final.",
        "The Lisbon warehouse handles all European Union orders.",
        "The Denver warehouse handles North American orders.",
        "Free returns require an active Gold or Platinum membership.",
        "Refund windows are counted from the ship date, not the order date.",
        "Loyalty points expire 12 months after the last purchase.",
    ]


def _has(items: list[Any], needle: str) -> bool:
    return any(needle.lower() in it.text.lower() for it in items)


def demo() -> None:
    embedder = Embedder()
    index = VectorIndex()
    for text in _corpus():
        index.add(text, embedder.embed([text])[0])

    question = (
        "For order #A-7742, how long is the refund window "
        "and which warehouse shipped it?"
    )
    print(f"Question: {question}\n")

    # ---- BEFORE: single-shot retrieval (Chapter 5) ----
    single = [record for _, record in index.search(embedder.embed([question])[0], k=3)]
    print("=== SINGLE-SHOT (one query, top-3) ===")
    for record in single:
        print(f"  {record.text}")
    print(f"  found Gold 45-day refund? {_has(single, '45-day')}")
    print(f"  found Lisbon warehouse?   {_has(single, 'Lisbon')}\n")

    # ---- AFTER: agentic retrieval (Chapter 6) ----
    retriever = AgenticRetriever(
        index=index, embedder=embedder, k=3, max_hops=2, score_floor=0.25,
        budget=Budget(total=2_000, reserved_for_output=256),
    )
    items = retriever.retrieve(question)

    print("=== AGENTIC (plan -> search -> observe -> refine) ===")
    plan = retriever.planner.plan(question)
    print("  sub-queries:")
    for sq in plan.sub_queries:
        print(f"    - {sq}")
    print("  trace:")
    for t in retriever.trace:
        print(f"    hop{t.hop} +{t.gained} scores={t.scores}  <- {t.query[:48]}")
    print("  collected:")
    for it in items:
        print(f"    {it.score:.3f}  {it.text}")
    print(f"  found Gold 45-day refund? {_has(items, '45-day')}")
    print(f"  found Lisbon warehouse?   {_has(items, 'Lisbon')}")


if __name__ == "__main__":
    demo()
