"""Chapter 8: rolling-summary memory.

A conversation buffer forgets the moment turns fall out of the window. A
rolling summary keeps the *gist* forever: recent turns stay verbatim, and once
they age out they are folded into a running natural-language summary that
travels with every request. You trade fidelity for a bounded, ever-current
digest of the whole history.

Compression uses ``claude-haiku-4-5-20251001`` (cheap, fast — the right tool
for summarization). With no client, a deterministic extractive stub keeps the
class runnable offline.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from ..core import ContextItem

SUMMARY_MODEL = "claude-haiku-4-5-20251001"

_SUMMARY_PROMPT = (
    "You maintain a running summary of a conversation so an assistant can "
    "recall it later. Merge the PRIOR SUMMARY with the NEW TURNS into a single "
    "concise summary. Preserve durable facts, decisions, names, and open "
    "threads; drop small talk. Return only the summary.\n\n"
    "PRIOR SUMMARY:\n{prior}\n\nNEW TURNS:\n{turns}"
)


@dataclass
class _Turn:
    role: str
    text: str


class RollingSummaryMemory:
    """Recent turns verbatim + a compressed summary of everything older."""

    def __init__(
        self,
        keep_recent: int = 6,
        model: str = SUMMARY_MODEL,
        client: Any | None = None,
    ) -> None:
        self.keep_recent = keep_recent
        self.model = model
        self.client = client
        self.summary: str = ""
        self._recent: deque[_Turn] = deque()

    def add(self, text: str, *, role: str = "user", **metadata: Any) -> None:
        self._recent.append(_Turn(role=role, text=text))
        if len(self._recent) > self.keep_recent:
            self._fold()

    def _fold(self) -> None:
        """Move the oldest turns out of the window and into the summary."""
        overflow: list[_Turn] = []
        while len(self._recent) > self.keep_recent:
            overflow.append(self._recent.popleft())
        self.summary = self._summarize(self.summary, overflow)

    def _summarize(self, prior: str, turns: list[_Turn]) -> str:
        rendered = "\n".join(f"{t.role}: {t.text}" for t in turns)
        if self.client is not None:
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=400,
                    messages=[{
                        "role": "user",
                        "content": _SUMMARY_PROMPT.format(prior=prior or "(none)", turns=rendered),
                    }],
                )
                return resp.content[0].text.strip()
            except Exception:
                pass  # fall through to the offline stub
        return self._offline_summary(prior, turns)

    @staticmethod
    def _offline_summary(prior: str, turns: list[_Turn]) -> str:
        """Deterministic fallback: keep the first sentence of each folded turn.

        Not as fluent as the model, but it proves the mechanism and never
        needs the network. Real quality comes from the Haiku call above.
        """
        points: list[str] = []
        if prior:
            points.append(prior)
        for t in turns:
            first = re.split(r"(?<=[.!?])\s", t.text.strip(), maxsplit=1)[0]
            points.append(f"- {t.role} said: {first}")
        return "\n".join(points)

    def recall(self, query: str, k: int = 5) -> list[ContextItem]:
        """Return the running summary plus the most recent verbatim turns."""
        items: list[ContextItem] = []
        if self.summary:
            items.append(
                ContextItem(
                    text=f"Conversation so far:\n{self.summary}",
                    source="memory:summary",
                    score=0.9,
                    metadata={"kind": "summary"},
                ).ensure_tokens()
            )
        for t in list(self._recent)[-k:]:
            items.append(
                ContextItem(
                    text=f"{t.role}: {t.text}",
                    source="memory:summary",
                    score=1.0,
                    metadata={"kind": "recent", "role": t.role},
                ).ensure_tokens()
            )
        return items


if __name__ == "__main__":
    mem = RollingSummaryMemory(keep_recent=2)  # offline stub
    for line in [
        "Hi, I'm onboarding a new data pipeline for the billing team.",
        "The source is a Postgres replica; target is the warehouse.",
        "We agreed to run it nightly at 02:00 UTC.",
        "Also, alerts should page the on-call, not email.",
    ]:
        mem.add(line, role="user")
    print("SUMMARY:\n", mem.summary, "\n")
    for it in mem.recall("what did we decide about alerts?"):
        print(f"[{it.metadata['kind']}] {it.text}")
