"""Chapter 14: caching context — prompt caching and a local memo cache.

Two different caches solve two different problems, and it is worth keeping them
straight:

- **Prompt caching** is server-side. You mark a stable *prefix* of the request
  (the system instructions, a fixed tool block) with ``cache_control`` and the
  provider stores the prefill for it. The next call that repeats that exact
  prefix reuses the stored state: a fraction of the cost and most of the latency
  gone. Only the volatile tail — this turn's retrieved context and question — is
  billed fresh. Chapter 4 already built the precondition: a STATIC system prompt
  that does not change turn to turn.

- **A memo cache** is client-side. If you build the *same* context for the same
  query twice, there is no reason to run retrieval, assembly, and compression
  again — hash the inputs, store the result, return it on a repeat. This saves
  your compute, not the model's bill.

Both run offline. ``cacheable_system`` produces the Messages-API shape; the
memo ``MemoCache`` is a plain dict with hit/miss bookkeeping.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

# The marker the Claude Messages API reads to cache a prefix. Attach it to the
# LAST content block you want included in the cached prefix; everything up to and
# including it is stored and reused.
CACHE_CONTROL_EPHEMERAL: dict[str, str] = {"type": "ephemeral"}


def cacheable_system(text: str) -> list[dict[str, Any]]:
    """Render a system prompt as a single cacheable text block.

    Returns the ``system=[...]`` block-list form (not the bare string), because
    ``cache_control`` attaches to a block, not to a plain string. Because the
    static instructions are identical every turn, this prefix is a cache HIT on
    every call after the first — the cheapest tokens in the whole request.
    """
    return [{"type": "text", "text": text, "cache_control": dict(CACHE_CONTROL_EPHEMERAL)}]


def stable_key(payload: Any) -> str:
    """A deterministic content hash for any JSON-serializable payload."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


K = TypeVar("K")
V = TypeVar("V")


@dataclass
class MemoCache(Generic[V]):
    """A tiny content-addressed memo cache with hit/miss stats.

    Keys are hashes of the inputs that fully determine the output (query +
    assembled context, say). Not an LRU — swap ``store`` for one when you need
    eviction; the contract stays the same."""

    store: dict[str, V] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, key: str) -> V | None:
        if key in self.store:
            self.hits += 1
            return self.store[key]
        self.misses += 1
        return None

    def set(self, key: str, value: V) -> V:
        self.store[key] = value
        return value

    def get_or_compute(self, key: str, compute: Callable[[], V]) -> tuple[V, bool]:
        """Return ``(value, was_hit)``. Computes and stores only on a miss."""
        if key in self.store:
            self.hits += 1
            return self.store[key], True
        self.misses += 1
        value = compute()
        self.store[key] = value
        return value, False

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def summary(self) -> str:
        return f"memo: {self.hits} hits / {self.misses} misses ({self.hit_rate() * 100:.0f}%)"


class PrefixCache:
    """Track which stable prefixes the provider has already seen this run.

    A prompt-cache entry is COLD the first time a prefix appears (you pay to
    write it) and WARM every time after (you pay the read discount). This models
    that transition locally so cost accounting can price a request correctly
    without a network round-trip."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def warm(self, prefix_text: str) -> bool:
        """Return True if this prefix was seen before (a cache HIT), then record
        it as seen for next time."""
        key = stable_key(prefix_text)
        hit = key in self._seen
        self._seen.add(key)
        return hit


def _demo() -> None:
    system = "You are a precise assistant. Answer only from the given context."
    print("system block:", cacheable_system(system)[0]["cache_control"])

    cache: MemoCache[str] = MemoCache()
    calls = {"n": 0}

    def build() -> str:
        calls["n"] += 1
        return "assembled-context"

    key = stable_key({"query": "when does the job run", "ctx": ["02:00 UTC"]})
    for _ in range(3):
        cache.get_or_compute(key, build)
    print(cache.summary(), f"| build() ran {calls['n']}x")

    prefixes = PrefixCache()
    print("first call warm? ", prefixes.warm(system))
    print("second call warm?", prefixes.warm(system))


if __name__ == "__main__":
    _demo()
