"""Chapter 12: the ``Session`` — one conversation that outlives its window.

A single request is easy to budget. A conversation that runs for 30, 100, or
1,000 turns is not: raw history grows without bound, and the moment it exceeds
the window every request either overflows or silently drops the turns it needs.

``Session`` is the controller that keeps a long, multi-turn conversation inside
a fixed ``Budget``, turn after turn, without amnesia. It does three things:

1. **Records** every turn into a ``RollingSummaryMemory`` (Chapter 8), which
   keeps recent turns verbatim and folds older ones into a running summary.
2. **Pins** sticky facts that must never be evicted or summarized away.
3. **Assembles** the working context each turn with the Chapter 9
   ``Assembler`` and, as a safety net, the Chapter 10 compressors — so the
   request is always ordered, deduplicated, and under budget.

The design is a strict priority ladder: pinned facts first, then the rolling
summary (capped so it can't crowd out the live turns), then the most recent
verbatim turns. When something has to go, it is the oldest live turn — and it
is already inside the summary, so that is *eviction*, not forgetting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .assembly import Assembler
from .budget import Budget
from .compress import compress_item, compress_to_budget
from .core import ContextItem
from .memory.summary import RollingSummaryMemory


@dataclass
class Session:
    """Stateful controller for a long-horizon conversation under a budget.

    keep_recent:       turns kept verbatim before folding into the summary.
    summary_fraction:  max share of the working budget the summary may take.
    """

    budget: Budget
    keep_recent: int = 6
    summary_fraction: float = 0.4
    client: object | None = None
    pinned: list[ContextItem] = field(default_factory=list)
    turn_count: int = 0
    memory: RollingSummaryMemory = field(init=False)

    def __post_init__(self) -> None:
        self.memory = RollingSummaryMemory(
            keep_recent=self.keep_recent, client=self.client
        )

    # ---- recording turns -------------------------------------------------

    def add_user(self, text: str) -> None:
        """Append a user turn to the history."""
        self._record("user", text)

    def add_assistant(self, text: str) -> None:
        """Append an assistant turn to the history."""
        self._record("assistant", text)

    def _record(self, role: str, text: str) -> None:
        self.turn_count += 1
        # The rolling memory handles eviction: old turns fold into the summary.
        self.memory.add(text, role=role)

    # ---- pinned / sticky facts ------------------------------------------

    def pin(self, text: str, *, source: str = "pinned", **metadata: object) -> ContextItem:
        """Register a sticky fact that must survive every future turn.

        Pins are for the handful of things a long conversation cannot afford to
        lose: the user's name, the target environment, a hard constraint agreed
        20 turns ago. They bypass ranking and are placed first, closest to the
        instruction, on every request.
        """
        item = ContextItem(
            text=text,
            source=source,
            score=1.0,
            metadata={"pinned": True, **metadata},
        ).ensure_tokens()
        self.pinned.append(item)
        return item

    # ---- assembling the working context ---------------------------------

    def build_context(self, query: str) -> list[ContextItem]:
        """Return the budgeted context for the next reply to ``query``.

        Priority ladder, top to bottom:
          1. pinned facts     — never dropped, never compressed (until forced);
          2. rolling summary  — kept, but capped at ``summary_fraction``;
          3. recent turns     — newest ranks highest; the oldest is cut first.
        """
        remaining = self.budget.remaining()

        # Tier 1 — pinned/sticky facts.
        pinned = [it.ensure_tokens() for it in self.pinned]
        remaining -= sum(it.tokens for it in pinned)
        if remaining <= 0:
            # Pathological: pins alone exceed the window. Compress them as a
            # last resort so the request still fits — but keep every one.
            return compress_to_budget(pinned, self.budget, client=self.client)

        working = Budget(total=remaining, reserved_for_output=0)
        recalled = self.memory.recall(query, k=self.keep_recent)
        summary = next((it for it in recalled if it.metadata.get("kind") == "summary"), None)
        recent = [it for it in recalled if it.metadata.get("kind") != "summary"]

        candidates: list[ContextItem] = []

        # Tier 2 — rolling summary of everything already evicted. Capped so it
        # can never grow to crowd out the live conversation (drift guardrail).
        if summary is not None:
            cap = max(1, int(working.remaining() * self.summary_fraction))
            summary = compress_item(summary, cap, client=self.client)
            summary.score = 0.95  # just below live turns
            summary.metadata = {**summary.metadata, "recency": 0}
            candidates.append(summary)

        # Tier 3 — recent verbatim turns. Newest gets the highest recency, so
        # if the budget forces a cut the Assembler drops the OLDEST live turn —
        # which is already captured in the summary above.
        for pos, it in enumerate(recent):
            it.score = 1.0
            it.metadata = {**it.metadata, "recency": pos + 1}
            candidates.append(it)

        packed = Assembler(working).assemble(candidates)
        return pinned + packed

    # ---- convenience -----------------------------------------------------

    def context_tokens(self, items: list[ContextItem]) -> int:
        """Total input tokens for an assembled context."""
        return sum(it.tokens for it in items)


def _demo() -> None:
    """A 30-turn conversation that stays under budget and never forgets.

    Runs fully offline (RollingSummaryMemory's extractive stub, extractive
    compression). Prove three things per turn: the context fits the budget, the
    pinned fact is present, and the summary is carrying evicted history.
    """
    budget = Budget(total=320, reserved_for_output=80)  # 240 tokens for input
    session = Session(budget, keep_recent=6)

    # One sticky fact stated at turn 0 and needed at turn 30.
    session.pin("The user is Dana; all deploys target the eu-central region.")

    topics = [
        "set up the nightly ETL job", "pick a warehouse", "define alert routing",
        "agree on the 02:00 UTC schedule", "wire up the Postgres replica",
        "decide retry policy", "add a dead-letter queue", "budget the compute",
    ]
    over_budget = 0
    for i in range(1, 31):
        topic = topics[i % len(topics)]
        session.add_user(f"Turn {i}: can you help me {topic}?")
        session.add_assistant(f"Turn {i}: done — {topic} is configured for eu-central.")
        ctx = session.build_context(query=topic)
        used = session.context_tokens(ctx)
        if used > budget.remaining():
            over_budget += 1
        if i in (1, 10, 20, 30):
            has_pin = any(it.metadata.get("pinned") for it in ctx)
            has_summary = any(it.metadata.get("kind") == "summary" for it in ctx)
            print(
                f"turn {i:>2}: {used:>3}/{budget.remaining()} tokens | "
                f"items={len(ctx)} | pinned={'yes' if has_pin else 'NO'} | "
                f"summary={'yes' if has_summary else 'no'}"
            )

    print(f"\nover-budget turns: {over_budget} / 30")
    final = session.build_context(query="which region are we deploying to?")
    pin_present = any("eu-central" in it.text for it in final)
    print(f"pinned fact still recallable at turn 30: {pin_present}")
    print(f"rolling summary length (chars): {len(session.memory.summary)}")


if __name__ == "__main__":
    _demo()
