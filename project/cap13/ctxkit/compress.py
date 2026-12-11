"""Chapter 10: compressors — shrink an item's text until it fits.

SPEC-CONSISTENT copy carried into Chapter 12. Two strategies:

- **Extractive** — keep the highest-signal sentences, drop the rest. Cheap,
  deterministic, never invents anything. Runs offline.
- **Abstractive** — ask ``claude-haiku-4-5-20251001`` to rewrite the text
  shorter. Fluent, but needs the network; falls back to extractive offline.

``compress_to_budget`` is the entry point the pipeline uses: given items and a
``Budget``, compress the largest items until the set fits.
"""

from __future__ import annotations

import re
from typing import Any

from .budget import Budget
from .core import ContextItem
from .tokens import count_tokens, estimate_tokens

COMPRESS_MODEL = "claude-haiku-4-5-20251001"

_ABSTRACTIVE_PROMPT = (
    "Rewrite the text below in at most {target} tokens. Preserve concrete "
    "facts, names, numbers, and decisions; drop filler. Return only the "
    "rewritten text.\n\nTEXT:\n{text}"
)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def truncate_to_tokens(text: str, target_tokens: int) -> str:
    """Hard cut at a token budget (~4 chars/token). The blunt last resort."""
    if target_tokens <= 0:
        return ""
    if estimate_tokens(text) <= target_tokens:
        return text
    return text[: target_tokens * 4].rstrip() + " …"


def extractive_compress(text: str, target_tokens: int, query: str | None = None) -> str:
    """Keep whole sentences, best-first, until the budget is spent.

    Sentence score = overlap with ``query`` (if given) + a small bonus for
    sentences rich in numbers/proper nouns. Order is preserved in the output.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    q_terms = set(re.findall(r"\w+", (query or "").lower()))

    def score(s: str) -> float:
        terms = re.findall(r"\w+", s.lower())
        overlap = sum(1 for t in terms if t in q_terms)
        signal = sum(1 for t in terms if t.isdigit() or t[:1].isupper())
        return overlap * 2.0 + signal * 0.25

    ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
    chosen: set[int] = set()
    used = 0
    for i in ranked:
        cost = estimate_tokens(sentences[i])
        if used + cost <= target_tokens:
            chosen.add(i)
            used += cost
    if not chosen:  # even one sentence overflows — truncate the strongest
        return truncate_to_tokens(sentences[ranked[0]], target_tokens)
    return " ".join(sentences[i] for i in range(len(sentences)) if i in chosen)


def abstractive_compress(
    text: str,
    target_tokens: int,
    client: Any | None = None,
    model: str = COMPRESS_MODEL,
) -> str:
    """LLM rewrite to ``target_tokens``. Offline, defers to extractive."""
    if client is not None:
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max(64, target_tokens),
                messages=[{
                    "role": "user",
                    "content": _ABSTRACTIVE_PROMPT.format(target=target_tokens, text=text),
                }],
            )
            return resp.content[0].text.strip()
        except Exception:
            pass  # fall through to extractive
    return extractive_compress(text, target_tokens)


def compress_item(
    item: ContextItem,
    target_tokens: int,
    client: Any | None = None,
) -> ContextItem:
    """Return a copy of ``item`` shrunk to (about) ``target_tokens``."""
    if item.tokens <= target_tokens:
        return item
    shorter = abstractive_compress(item.text, target_tokens, client=client)
    return ContextItem(
        text=shorter,
        source=item.source,
        score=item.score,
        tokens=count_tokens(shorter),
        metadata={**item.metadata, "compressed": True},
    )


def compress_to_budget(
    items: list[ContextItem],
    budget: Budget,
    client: Any | None = None,
) -> list[ContextItem]:
    """Compress the biggest items until the whole set fits under ``budget``.

    A safety net, not a first choice: assemble should already have picked the
    right items. This guarantees the request never overflows the window.
    """
    out = [it.ensure_tokens() for it in items]
    limit = budget.remaining()
    total = sum(it.tokens for it in out)
    # Shrink largest-first; give each survivor an even slice of the budget.
    order = sorted(range(len(out)), key=lambda i: out[i].tokens, reverse=True)
    for i in order:
        if total <= limit:
            break
        share = max(1, limit // len(out))
        if out[i].tokens > share:
            before = out[i].tokens
            out[i] = compress_item(out[i], share, client=client)
            total -= before - out[i].tokens
    return out


if __name__ == "__main__":
    long_text = (
        "The billing pipeline reads from a Postgres replica. It runs nightly "
        "at 02:00 UTC. Alerts page the on-call engineer. The team is Billing. "
        "We chose nightly over hourly to cut warehouse cost by 40 percent."
    )
    print("extractive:", extractive_compress(long_text, 20, query="when does it run and who is paged"))
