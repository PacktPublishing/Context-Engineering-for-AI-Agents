"""Token budgeting for ctxkit.

A context window is a fixed number of tokens shared between *input* (system
prompt, retrieved context, conversation, the user's turn) and *output* (the
model's reply). If you spend the whole window on input, the model has no room
to answer. `Budget` makes that trade-off explicit and enforceable.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tokens import count_tokens, estimate_tokens


@dataclass
class Budget:
    """A token budget for one request.

    `total` is the model's context window. `reserved_for_output` is carved
    out up front for the model's reply — it is *not* available to input.
    `used` tracks input tokens already committed.
    """

    total: int
    reserved_for_output: int = 1024
    used: int = 0

    def __post_init__(self) -> None:
        if self.reserved_for_output > self.total:
            raise ValueError("reserved_for_output must be smaller than total")

    def remaining(self) -> int:
        """Input tokens still available after the output reservation."""
        return self.total - self.reserved_for_output - self.used

    def fits(self, item: str, *, exact: bool = False) -> bool:
        """True if `item` still fits in the remaining input budget.

        By default uses the fast local estimate; pass `exact=True` to count
        tokens with the API (accurate, but may hit the network)."""
        cost = count_tokens(item) if exact else estimate_tokens(item)
        return cost <= self.remaining()

    def add(self, item: str, *, exact: bool = False) -> bool:
        """Try to commit `item` to the budget. Returns True and charges the
        tokens if it fits; returns False and changes nothing if it does not."""
        cost = count_tokens(item) if exact else estimate_tokens(item)
        if cost > self.remaining():
            return False
        self.used += cost
        return True


def demo() -> None:
    # A small window on purpose, so the ceiling is easy to hit.
    budget = Budget(total=2_000, reserved_for_output=500)
    print(f"Window: {budget.total} | reserved for output: {budget.reserved_for_output}")
    print(f"Input tokens available: {budget.remaining()}\n")

    chunks = [
        ("policy summary", "word " * 300),
        ("customer note", "word " * 400),
        ("full transcript", "word " * 2000),  # too big — should be rejected
        ("short FAQ", "word " * 100),
    ]
    for name, text in chunks:
        if budget.add(text):
            print(f"  added   {name:<16} remaining={budget.remaining()}")
        else:
            print(f"  DROPPED {name:<16} (needs {estimate_tokens(text)}, "
                  f"have {budget.remaining()})")


if __name__ == "__main__":
    demo()
