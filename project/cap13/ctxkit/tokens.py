"""Chapter 2: measuring context in tokens, not characters.

Everything in a context window is priced and bounded in tokens. We keep a
local ``estimate_tokens`` so examples run offline, and a ``count_tokens`` that
prefers the real Anthropic count when a client is available.
"""

from __future__ import annotations

from typing import Any

# Balanced default for the book. Swap per your workload.
DEFAULT_MODEL = "claude-sonnet-5"


def estimate_tokens(text: str) -> int:
    """Rough offline estimate: ~4 characters per token for English text.

    This is deliberately crude. It is close enough to reason about budgets
    without a network round-trip, and it never returns 0 for non-empty text.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def count_tokens(text: str, model: str = DEFAULT_MODEL, client: Any | None = None) -> int:
    """Count tokens for ``text``. Prefers the API's exact count when a client
    is passed; otherwise falls back to ``estimate_tokens`` so code still runs.

    With the real SDK you would call::

        client.messages.count_tokens(
            model=model,
            messages=[{"role": "user", "content": text}],
        ).input_tokens
    """
    if client is not None:
        try:
            result = client.messages.count_tokens(
                model=model,
                messages=[{"role": "user", "content": text}],
            )
            return int(result.input_tokens)
        except Exception:
            # Network/SDK problems must never break context assembly.
            pass
    return estimate_tokens(text)


if __name__ == "__main__":
    sample = "Context engineering is what happens after prompt engineering stops scaling."
    print(f"chars={len(sample)} est_tokens={estimate_tokens(sample)}")
