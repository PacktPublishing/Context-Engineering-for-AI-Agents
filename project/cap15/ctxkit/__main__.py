"""Chapter 15: ``python -m ctxkit`` — the whole engine, driven once, offline.

This is the capstone demo. It ingests a few documents, opens a session with a
pinned fact, runs a short multi-turn conversation through the ``ContextEngine``,
and prints the engineered context plus the cost/cache stats for every turn.

No API key, no network: the local ``Embedder``, extractive compression, and the
offline summary stub carry the whole thing. Pass a real client into
``ContextEngine`` and every step upgrades in place.

Run it::

    cd project/cap15
    python3 -m ctxkit
"""

from __future__ import annotations

from .budget import Budget
from .engine import ContextEngine
from .session import Session
from .tools import ToolCatalog, ToolDef

# A tiny invented knowledge base (generic, no real company involved).
DOCUMENTS: list[tuple[str, str]] = [
    (
        "runbook",
        "The Meridian ETL job runs nightly at 02:00 UTC. It reads from a "
        "read-only Postgres replica and writes to the analytics warehouse. "
        "Alerts page the on-call engineer; they never go to email. Retries use "
        "exponential backoff, capped at five attempts.",
    ),
    (
        "policy",
        "Refunds are issued within a 30-day window after purchase. To request a "
        "refund, a customer opens a ticket with their order number. Refunds are "
        "processed within five business days of approval.",
    ),
    (
        "onboarding",
        "New engineers get warehouse read access on day one and write access "
        "after the security training. Production deploys require a reviewed pull "
        "request and a green pipeline. The staging cluster mirrors production.",
    ),
]


def build_engine() -> ContextEngine:
    """Wire an engine: a document store, a small tool catalog, a tight budget."""
    tools = ToolCatalog(
        [
            ToolDef(
                "search_runbook",
                "Search operational runbooks for a service.",
                {"query": {"type": "string", "description": "What to look up."}},
                ["query"],
            ),
            ToolDef(
                "open_ticket",
                "Open a support ticket for a customer request.",
                {"order_id": {"type": "string", "description": "Order the ticket is about."}},
                ["order_id"],
            ),
            ToolDef(
                "page_oncall",
                "Page the on-call engineer for an incident.",
                {"reason": {"type": "string", "description": "Why to page."}},
                ["reason"],
            ),
        ]
    )
    # A deliberately small window so budgeting, assembly, and compression all bite.
    engine = ContextEngine(
        budget=Budget(total=900, reserved_for_output=200),
        tools=tools,
        top_k=3,
        max_tools=2,
    )
    for source, text in DOCUMENTS:
        n = engine.ingest(text, source=source)
        print(f"ingested {source:<11} -> {n} chunk(s)")
    return engine


def main() -> None:
    engine = build_engine()

    # One long-lived conversation. The session keeps recent turns verbatim,
    # folds older ones into a rolling summary, and never drops the pinned fact.
    session = Session(Budget(total=400, reserved_for_output=0), keep_recent=4)
    session.pin("The user is Priya, an SRE on the data platform team.")

    turns = [
        "When does the Meridian ETL job run and where do its alerts go?",
        "If it fails at 02:00, who gets notified and how many retries happen?",
        "A customer wants a refund on order A-7742 — what is the window?",
        "Remind me: who am I and what does the ETL read from?",
    ]

    print("\n" + "=" * 70)
    for i, question in enumerate(turns, start=1):
        session.add_user(question)
        result = engine.build_context(question, session=session)

        print(f"\n--- turn {i} ---")
        print(f"Q: {question}")
        print("engineered context:")
        print(result.context)
        print(f"stats: {result.stats()}")

        # A stand-in for the model's reply so the session has both sides of the
        # turn to summarize. Offline, we don't actually call Claude here.
        session.add_assistant(f"(answered turn {i} from the assembled context)")

    # Ask the same question twice against the unchanged session to show the
    # client-side memo cache short-circuit: build once, serve the repeat.
    print("\n--- memo cache: same query + same session, built twice ---")
    followup = "What does the ETL read from?"
    cold = engine.build_context(followup, session=session)
    warm = engine.build_context(followup, session=session)
    print(f"first build : {cold.stats()}")
    print(f"second build: {warm.stats()}")

    print("\n" + "=" * 70)
    print(f"engine run: {engine.stats()}")


if __name__ == "__main__":
    main()
