"""Chapter 14: what a request actually costs, in dollars and milliseconds.

Context is the biggest lever you have on cost and latency, because context is
what sets the input-token bill on every single call. This module gives you the
accounting to see that bill before you send it:

- a per-model pricing table (input/output, plus the cache read/write discounts);
- ``price_request`` — turn a token count into a ``CostBreakdown``;
- ``RequestBudget`` — a hard ceiling in dollars for one request;
- ``Ledger`` — accumulate cost across a run so you can watch it add up;
- latency notes — retrieval vs generation, and why parallel sources win.

Every number below is ILLUSTRATIVE and configurable. Do not treat the prices as
current — pass your own ``ModelPricing`` for real figures. The point is the
*shape* of the math, which does not change when the rates do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Pricing table
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelPricing:
    """Prices for one model, in US dollars per MILLION tokens.

    cache_write_multiplier: writing a prompt-cache entry costs a little more
                            than fresh input (you pay to store the prefix).
    cache_read_multiplier:  reading a cached prefix costs a fraction of fresh
                            input — this is the discount the whole chapter chases.
    """

    input_per_mtok: float
    output_per_mtok: float
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.10


# Illustrative only. Replace with the current rate card for your provider.
PRICING: dict[str, ModelPricing] = {
    "claude-opus-4-8": ModelPricing(input_per_mtok=15.0, output_per_mtok=75.0),
    "claude-sonnet-5": ModelPricing(input_per_mtok=3.0, output_per_mtok=15.0),
    "claude-haiku-4-5-20251001": ModelPricing(input_per_mtok=0.80, output_per_mtok=4.0),
}


# --------------------------------------------------------------------------- #
# Cost accounting
# --------------------------------------------------------------------------- #


@dataclass
class CostBreakdown:
    """The itemized cost of one request. ``total`` is the sum you actually pay."""

    model: str
    input_tokens: int          # fresh input billed at full rate
    output_tokens: int
    cache_read_tokens: int = 0  # cached prefix reused this call
    cache_write_tokens: int = 0  # prefix written into the cache this call
    input_cost: float = 0.0
    output_cost: float = 0.0
    cache_read_cost: float = 0.0
    cache_write_cost: float = 0.0

    def total(self) -> float:
        return (
            self.input_cost
            + self.output_cost
            + self.cache_read_cost
            + self.cache_write_cost
        )

    def billed_input_tokens(self) -> int:
        """All input tokens that hit the wire, cached or not."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


def price_request(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    pricing: dict[str, ModelPricing] | None = None,
) -> CostBreakdown:
    """Price one request. Splits input into three streams — fresh, cache-read,
    and cache-write — because each is billed at a different rate.

    ``input_tokens`` is the VOLATILE tail you pay full price for every call.
    ``cache_read_tokens`` is the stable prefix you reuse at a deep discount.
    ``cache_write_tokens`` is that prefix the one time you pay to store it.
    """
    table = pricing or PRICING
    if model not in table:
        raise KeyError(f"no pricing for {model!r}; pass a pricing table")
    p = table[model]
    base_in = p.input_per_mtok / 1_000_000
    base_out = p.output_per_mtok / 1_000_000
    return CostBreakdown(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        input_cost=input_tokens * base_in,
        output_cost=output_tokens * base_out,
        cache_read_cost=cache_read_tokens * base_in * p.cache_read_multiplier,
        cache_write_cost=cache_write_tokens * base_in * p.cache_write_multiplier,
    )


# --------------------------------------------------------------------------- #
# Budgets and ledgers
# --------------------------------------------------------------------------- #


class BudgetExceeded(RuntimeError):
    """Raised when a request would cost more than its ``RequestBudget`` allows."""


@dataclass
class RequestBudget:
    """A hard ceiling, in dollars, for a single request. Sibling to the token
    ``Budget`` from Chapter 2: that one bounds the window, this one bounds the
    bill. Check it BEFORE you call the model, not after."""

    max_usd: float

    def allows(self, breakdown: CostBreakdown) -> bool:
        return breakdown.total() <= self.max_usd

    def check(self, breakdown: CostBreakdown) -> CostBreakdown:
        if not self.allows(breakdown):
            raise BudgetExceeded(
                f"request costs ${breakdown.total():.4f}, "
                f"over budget ${self.max_usd:.4f}"
            )
        return breakdown


@dataclass
class Ledger:
    """Running total across many requests. Hand it every ``CostBreakdown`` and
    it tells you what a session, a job, or a day actually spent."""

    entries: list[CostBreakdown] = field(default_factory=list)

    def add(self, breakdown: CostBreakdown) -> CostBreakdown:
        self.entries.append(breakdown)
        return breakdown

    def total(self) -> float:
        return sum(e.total() for e in self.entries)

    def total_input_tokens(self) -> int:
        return sum(e.billed_input_tokens() for e in self.entries)

    def summary(self) -> str:
        return (
            f"{len(self.entries)} requests | "
            f"{self.total_input_tokens():,} input tokens | "
            f"${self.total():.4f}"
        )


# --------------------------------------------------------------------------- #
# Latency notes
# --------------------------------------------------------------------------- #


@dataclass
class LatencyBreakdown:
    """A rough split of where a turn's wall-clock time goes. Numbers are
    illustrative; measure your own. The lesson is the *structure*: retrieval and
    generation are separable, and each shrinks with a different technique."""

    retrieval_ms: float
    prefill_ms: float
    decode_ms: float

    def total_ms(self) -> float:
        return self.retrieval_ms + self.prefill_ms + self.decode_ms


def retrieval_latency_ms(source_latencies_ms: list[float], parallel: bool = True) -> float:
    """Time to gather context from several sources. Fire them in parallel and
    you wait for the SLOWEST; fire them sequentially and you wait for the SUM.
    Parallelizing sources is the cheapest latency win in the whole pipeline."""
    if not source_latencies_ms:
        return 0.0
    return max(source_latencies_ms) if parallel else sum(source_latencies_ms)


def prefill_ms(
    fresh_input_tokens: int,
    cached_input_tokens: int = 0,
    fresh_ms_per_ktok: float = 8.0,
    cached_ms_per_ktok: float = 0.8,
) -> float:
    """Time to process the input before the first output token. A cached prefix
    skips most of this work, so cached tokens are ~10x faster to prefill than
    fresh ones — caching cuts latency, not just cost."""
    return (
        fresh_input_tokens / 1000 * fresh_ms_per_ktok
        + cached_input_tokens / 1000 * cached_ms_per_ktok
    )


def estimate_latency(
    source_latencies_ms: list[float],
    fresh_input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    parallel_retrieval: bool = True,
    decode_ms_per_tok: float = 5.0,
) -> LatencyBreakdown:
    """Fold retrieval, prefill, and decode into one estimate for a turn."""
    return LatencyBreakdown(
        retrieval_ms=retrieval_latency_ms(source_latencies_ms, parallel_retrieval),
        prefill_ms=prefill_ms(fresh_input_tokens, cached_input_tokens),
        decode_ms=output_tokens * decode_ms_per_tok,
    )


def _demo() -> None:
    print("=== per-request cost (illustrative rates) ===")
    b = price_request("claude-sonnet-5", input_tokens=8_000, output_tokens=500)
    print(f"8k in / 0.5k out on sonnet-5: ${b.total():.4f}")
    RequestBudget(max_usd=0.10).check(b)  # passes

    print("\n=== the same prefix, cached vs not ===")
    prefix, suffix, out = 6_000, 400, 500
    cold = price_request("claude-sonnet-5", input_tokens=prefix + suffix, output_tokens=out)
    warm = price_request(
        "claude-sonnet-5",
        input_tokens=suffix,
        output_tokens=out,
        cache_read_tokens=prefix,
    )
    print(f"no cache : ${cold.total():.4f}")
    print(f"cache hit: ${warm.total():.4f}  ({(1 - warm.total() / cold.total()) * 100:.0f}% cheaper)")

    print("\n=== latency: parallel vs sequential retrieval ===")
    sources = [120.0, 90.0, 200.0]  # three sources, ms each
    par = estimate_latency(sources, fresh_input_tokens=6_400, output_tokens=out, parallel_retrieval=True)
    seq = estimate_latency(sources, fresh_input_tokens=6_400, output_tokens=out, parallel_retrieval=False)
    print(f"parallel  : retrieval={par.retrieval_ms:.0f}ms  total={par.total_ms():.0f}ms")
    print(f"sequential: retrieval={seq.retrieval_ms:.0f}ms  total={seq.total_ms():.0f}ms")


if __name__ == "__main__":
    _demo()
