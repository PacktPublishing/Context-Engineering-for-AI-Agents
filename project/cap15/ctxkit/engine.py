"""Chapter 15: the ``ContextEngine`` — every piece of ctxkit behind one call.

Fourteen chapters, one abstraction at a time: tokens and budgets, the
``ContextItem`` and the pipeline, retrieval, memory, assembly, compression,
tool context, sessions, evals, caching, cost. Each was built and tested on its
own. This is where they stop being a pile of parts and become an engine.

The whole surface is one method::

    engine.build_context(query, session=...) -> BuildResult

Behind it, in order, the engine:

1. **Recalls** the live conversation from a ``Session`` (Ch 12) — pinned facts,
   the rolling summary, and the most recent turns, already under the session
   budget.
2. **Retrieves** from a durable knowledge store (``VectorMemory``, Ch 8, fed by
   ``chunk_text``, Ch 5) the passages nearest the query.
3. **Selects** the handful of relevant tool definitions (Ch 11) and prices them
   as the context they are.
4. **Assembles** retrieval + tools under the remaining budget (Ch 9) and, as a
   safety net, **compresses** the result to guarantee it fits (Ch 10).
5. **Renders** the request through the Chapter 4 ``PromptTemplate`` — static
   system prompt, dynamic ``<context>`` block, the user's turn.
6. **Prices** the request (Ch 14): a memo cache short-circuits repeat builds, a
   prefix cache models the prompt-cache discount, a ledger accumulates the bill.

Every component is pluggable and every default runs OFFLINE. Pass a real
Anthropic ``client`` and the same code upgrades to LLM compression, LLM
summaries, and the exact token count — nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .assembly import Assembler
from .budget import Budget
from .cache import MemoCache, PrefixCache, stable_key
from .compress import compress_to_budget
from .core import ContextItem
from .cost import CostBreakdown, Ledger, price_request
from .memory.vector import VectorMemory
from .retrieval import chunk_text
from .session import Session
from .template import PromptTemplate
from .tokens import count_tokens
from .tools import ToolCatalog

DEFAULT_MODEL = "claude-sonnet-5"

DEFAULT_SYSTEM = (
    "You are a precise assistant. Answer only from the context you are given. "
    "If the context does not contain the answer, say so plainly instead of "
    "guessing. Cite the source label of any fact you rely on."
)


@dataclass
class BuildResult:
    """Everything one ``build_context`` call produces.

    ``request`` is the ready-to-send Messages-API payload (``system`` +
    ``messages``); pass it straight to ``client.messages.create``. The rest is
    the accounting a context engine owes you: what went in, how big it was, what
    it costs, and whether a cache saved you the work.
    """

    query: str
    items: list[ContextItem]
    context: str                 # the rendered <context> block, for inspection
    request: dict[str, Any]      # {"system": ..., "messages": [...]}
    input_tokens: int            # system + user, everything on the wire
    cost: CostBreakdown
    memo_hit: bool = False       # served from the client-side build cache
    prefix_cached: bool = False  # the static system prefix was a prompt-cache hit

    def stats(self) -> str:
        return (
            f"items={len(self.items)} input_tokens={self.input_tokens} "
            f"cost=${self.cost.total():.5f} "
            f"memo_hit={self.memo_hit} prefix_cached={self.prefix_cached}"
        )


class ContextEngine:
    """Wire retrieval + memory + assembly + compression + tools + caching + cost
    into a single ``build_context`` call.

    Sane defaults, every one offline. Swap any component at construction:

        engine = ContextEngine(
            budget=Budget(total=8_000, reserved_for_output=1_024),
            knowledge=VectorMemory(embedder=my_embedder),  # real provider
            tools=my_catalog,
            client=Anthropic(),                            # real LLM ops
        )
    """

    def __init__(
        self,
        *,
        budget: Budget | None = None,
        system: str = DEFAULT_SYSTEM,
        knowledge: VectorMemory | None = None,
        tools: ToolCatalog | None = None,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        top_k: int = 5,
        max_tools: int = 3,
        tool_score: float = 0.6,
    ) -> None:
        # The window we spend, and the reply we hold back room for.
        self.budget = budget or Budget(total=8_000, reserved_for_output=1_024)
        # Durable, semantic document store — the retrieval half of the engine.
        self.knowledge = knowledge if knowledge is not None else VectorMemory()
        # Optional tool block; None means a pure retrieval/memory engine.
        self.tools = tools
        # Static instructions vs dynamic context — the Chapter 4 split.
        self.template = PromptTemplate(system_instructions=system)
        self.client = client
        self.model = model
        self.top_k = top_k
        self.max_tools = max_tools
        self.tool_score = tool_score

        # Cost & caching machinery from Chapter 14.
        self.memo: MemoCache[BuildResult] = MemoCache()
        self.prefix_cache = PrefixCache()
        self.ledger = Ledger()

    # -- ingestion ---------------------------------------------------------

    def ingest(self, text: str, *, source: str = "doc", max_tokens: int = 80, **meta: Any) -> int:
        """Chunk a document and add every chunk to the knowledge store.

        Returns the number of chunks written. Reuses Chapter 5's ``chunk_text``
        (sentence packing with overlap) so a fact on a boundary lands intact in
        at least one retrievable unit.
        """
        chunks = chunk_text(text, max_tokens=max_tokens)
        for i, chunk in enumerate(chunks):
            self.knowledge.add(chunk, source=source, chunk=i, **meta)
        return len(chunks)

    # -- the one call ------------------------------------------------------

    def build_context(self, query: str, session: Session | None = None) -> BuildResult:
        """Assemble, budget, render, and price the context for ``query``.

        Priority ladder, highest first: the session's memory (pinned facts, the
        rolling summary, recent turns) is placed as-is; retrieval and tools then
        compete for whatever budget is left, and compression guarantees the
        whole thing fits. Repeat builds for an unchanged query + conversation
        are served from the memo cache.
        """
        memory_items = session.build_context(query) if session is not None else []
        tool_items = self._tool_items(query)
        knowledge_items = self.knowledge.recall(query, k=self.top_k)

        # Memo key: the same query, memory state, and tool set must rebuild the
        # same context — so hash exactly those. Change any of them, cache miss.
        key = stable_key(
            {
                "q": query,
                "mem": [it.text for it in memory_items],
                "know": [it.text for it in knowledge_items],
                "tools": [it.metadata.get("tool") for it in tool_items],
            }
        )
        cached = self.memo.get(key)
        if cached is not None:
            return replace(cached, memo_hit=True)

        # Memory is placed first and keeps its tokens; retrieval + tools split
        # what remains, then compression is the safety net that can't overflow.
        used_by_memory = sum(it.tokens for it in memory_items)
        remaining = max(0, self.budget.remaining() - used_by_memory)
        working = Budget(total=remaining, reserved_for_output=0)
        assembled = Assembler(working).assemble(knowledge_items + tool_items)
        items = compress_to_budget(memory_items + assembled, self.budget, client=self.client)

        request = self.template.render(items, query)
        context = self.template.format_context(items)
        input_tokens, cost, prefix_hit = self._account(request)

        result = BuildResult(
            query=query,
            items=items,
            context=context,
            request=request,
            input_tokens=input_tokens,
            cost=cost,
            memo_hit=False,
            prefix_cached=prefix_hit,
        )
        return self.memo.set(key, result)

    def build(self, query: str) -> list[ContextItem]:
        """Return just the assembled items, so the engine plugs straight into
        the Chapter 13 eval harness (which calls ``builder.build(query)``)."""
        return self.build_context(query).items

    # -- internals ---------------------------------------------------------

    def _tool_items(self, query: str) -> list[ContextItem]:
        """Trim, select, and price the relevant tools as context items."""
        if self.tools is None or not self.tools.tools:
            return []
        selected = self.tools.trimmed().select(query, max_tools=self.max_tools)
        items: list[ContextItem] = []
        for tool in selected.tools:
            item = tool.as_context_item()
            item.score = self.tool_score  # rank above generic passages, below pins
            items.append(item)
        return items

    def _account(self, request: dict[str, Any]) -> tuple[int, CostBreakdown, bool]:
        """Price the request and record it in the ledger.

        The STATIC system prompt is the stable prefix: a prompt-cache hit on
        every turn after the first (read discount), a write the first time. The
        volatile ``<context>`` + question is billed fresh every turn.
        """
        system = request["system"]
        user = request["messages"][0]["content"]
        system_tokens = count_tokens(system, model=self.model, client=self.client)
        user_tokens = count_tokens(user, model=self.model, client=self.client)
        reserved = self.budget.reserved_for_output

        if self.prefix_cache.warm(system):  # warm -> read discount on the prefix
            cost = price_request(
                self.model, input_tokens=user_tokens, output_tokens=reserved,
                cache_read_tokens=system_tokens,
            )
            prefix_hit = True
        else:  # cold -> pay once to write the prefix into the cache
            cost = price_request(
                self.model, input_tokens=user_tokens, output_tokens=reserved,
                cache_write_tokens=system_tokens,
            )
            prefix_hit = False

        self.ledger.add(cost)
        return system_tokens + user_tokens, cost, prefix_hit

    # -- observability -----------------------------------------------------

    def stats(self) -> str:
        """One line summarizing the run: ledger spend + memo cache hit rate."""
        return f"{self.ledger.summary()} | {self.memo.summary()}"
