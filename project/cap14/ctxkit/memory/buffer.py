"""Chapter 7: ``ConversationBuffer`` — short-term, verbatim memory.

The simplest memory there is: keep the last N turns exactly as they happened.
No compression, no search — just a sliding window. It is the baseline the
Chapter 8 backends improve on when the conversation outgrows the window.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from ..core import ContextItem


@dataclass
class Turn:
    role: str
    text: str


class ConversationBuffer:
    """Retain the most recent ``max_turns`` turns verbatim."""

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max_turns
        self._turns: deque[Turn] = deque(maxlen=max_turns)

    def add(self, text: str, *, role: str = "user", **metadata: Any) -> None:
        self._turns.append(Turn(role=role, text=text))

    def recall(self, query: str, k: int = 5) -> list[ContextItem]:
        """Return the ``k`` most recent turns (recency, not relevance)."""
        recent = list(self._turns)[-k:]
        return [
            ContextItem(
                text=f"{t.role}: {t.text}",
                source="memory:buffer",
                score=1.0,
                metadata={"role": t.role},
            ).ensure_tokens()
            for t in recent
        ]
