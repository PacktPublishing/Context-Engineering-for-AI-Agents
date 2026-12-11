"""Chapter 11: tool definitions and structured data ARE context.

Every tool you hand the model is prepended to the request as a JSON schema —
name, description, and parameter definitions — and it is charged to the same
token budget as your retrieved documents and memory. A bloated schema or a
catalog of forty tools does not just cost money; it degrades the model's
ability to pick the right tool at all.

This module treats tool definitions as first-class ``ContextItem``s:
- ``ToolDef``      — a lean, structured tool definition.
- ``ToolCatalog``  — a set of tools that knows its own token cost and can trim.
- ``trim_schema``  — strip the bloat (titles, defaults, examples) API-side.
- ``render_block`` / ``render_documents`` / ``render_results`` — emit
  XML-tagged context blocks that models parse far more reliably than prose.

Everything runs offline: token costs use the Chapter 2 ``count_tokens``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .core import ContextItem
from .tokens import count_tokens

# JSON schema keys that carry no signal for tool SELECTION. They matter for
# validation and docs, but every one of them is tokens the model must read
# before it can choose a tool. We strip them when trimming a catalog to fit.
_BLOAT_KEYS = frozenset(
    {"title", "default", "examples", "$schema", "$id", "additionalProperties", "$comment"}
)


@dataclass
class ToolDef:
    """One tool the model may call, as structured context.

    ``parameters`` is a JSON-schema ``properties`` object: each key is an
    argument name mapping to a small schema (``type``, ``description``, and
    optionally ``enum``). ``required`` lists the mandatory arguments. We keep
    the surface deliberately small — a tool definition is a context item, and
    context items earn their tokens.
    """

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    required: list[str] = field(default_factory=list)

    def to_api(self) -> dict[str, Any]:
        """Render into the exact shape the Claude Messages API ``tools=[...]``
        parameter expects: ``{"name", "description", "input_schema"}``."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": self.parameters,
                "required": list(self.required),
            },
        }

    def tokens(self, **kw: Any) -> int:
        """Token cost of this tool once serialized into the request.

        The API serializes tool defs to JSON before counting, so we estimate
        against the compact JSON form — the closest offline proxy to what the
        model actually reads."""
        blob = json.dumps(self.to_api(), separators=(",", ":"), ensure_ascii=False)
        return count_tokens(blob, **kw)

    def as_context_item(self) -> ContextItem:
        """A tool definition is context. Expose it as a ``ContextItem`` so it
        competes for budget alongside documents and memory in the Chapter 9
        assembler — not in a privileged lane of its own."""
        return ContextItem(
            text=json.dumps(self.to_api(), ensure_ascii=False),
            source="tool",
            tokens=self.tokens(),
            metadata={"tool": self.name},
        )


def trim_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively drop selection-irrelevant keys (titles, defaults, examples).

    Auto-generated schemas — Pydantic, FastAPI, most MCP servers — are padded
    with metadata that helps validators and humans but only distracts a model
    choosing a tool. Trimming is lossless for selection and can cut a schema's
    token cost by a third or more."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _BLOAT_KEYS:
            continue
        if isinstance(value, dict):
            out[key] = trim_schema(value)
        elif isinstance(value, list):
            out[key] = [trim_schema(v) if isinstance(v, dict) else v for v in value]
        else:
            out[key] = value
    return out


@dataclass
class ToolCatalog:
    """A set of tools that knows what it costs and can trim itself to fit.

    The catalog is the tool-side mirror of the ``ContextBuilder``: it takes a
    pile of candidate tools and hands back the lean subset that belongs in the
    request. Fewer, sharper tools beat an exhaustive menu every time."""

    tools: list[ToolDef] = field(default_factory=list)

    def add(self, tool: ToolDef) -> ToolCatalog:
        self.tools.append(tool)
        return self

    def total_tokens(self, **kw: Any) -> int:
        """What the whole tool block costs before a single message is added."""
        return sum(t.tokens(**kw) for t in self.tools)

    def to_api(self) -> list[dict[str, Any]]:
        """The value you pass straight to ``client.messages.create(tools=...)``."""
        return [t.to_api() for t in self.tools]

    def trimmed(self) -> ToolCatalog:
        """Return a copy with every tool's parameter schema de-bloated."""
        return ToolCatalog(
            tools=[
                ToolDef(
                    name=t.name,
                    description=t.description,
                    parameters=trim_schema(t.parameters),
                    required=t.required,
                )
                for t in self.tools
            ]
        )

    def select(self, query: str, max_tools: int = 5) -> ToolCatalog:
        """Naive relevance gate: keep the tools whose name/description overlap
        the query, capped at ``max_tools``.

        This is deliberately dumb — a keyword score, not an LLM router. The
        point is the *shape*: never ship every tool you own. In production you
        swap this body for an embedding match or a small planner (the same move
        Chapter 6 made for retrieval), but the contract stays identical."""
        terms = {w for w in _tokenize(query) if len(w) > 2}
        scored: list[tuple[int, ToolDef]] = []
        for tool in self.tools:
            haystack = _tokenize(f"{tool.name} {tool.description}")
            overlap = sum(1 for t in terms if t in haystack)
            scored.append((overlap, tool))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        kept = [tool for score, tool in scored[:max_tools] if score > 0]
        return ToolCatalog(tools=kept or self.tools[:max_tools])


def _tokenize(text: str) -> set[str]:
    return {w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split()}


# ---------------------------------------------------------------------------
# Structured (XML-tagged) context blocks.
#
# Models trained on tool use parse tagged blocks far more reliably than prose
# run-ons. Wrapping retrieved material in <document> / <results> tags gives the
# model an unambiguous boundary between "data I was handed" and "the task" —
# the same instinct behind the <context> tags Chapter 4 baked into the
# template, applied to structured payloads.
# ---------------------------------------------------------------------------

def render_block(tag: str, content: str, **attrs: Any) -> str:
    """Wrap ``content`` in an XML-style ``<tag ...>`` block.

    Attributes render as ``key="value"`` — use them for the metadata a model
    can cite (source, id, score) without you dumping raw JSON into the prompt.
    """
    attr_str = "".join(f' {k}="{v}"' for k, v in attrs.items())
    return f"<{tag}{attr_str}>\n{content}\n</{tag}>"


def render_documents(items: list[ContextItem]) -> str:
    """Render retrieved items as a ``<documents>`` block of ``<document>``s.

    Each document is indexed and labelled with its source so the model can
    reference "document 2" or attribute a claim — cheap grounding that prose
    concatenation throws away."""
    if not items:
        return render_block("documents", "  (none)")
    docs = [
        render_block("document", f"  {item.text}", index=i, source=item.source or "unknown")
        for i, item in enumerate(items, start=1)
    ]
    return render_block("documents", "\n".join(docs))


def render_results(rows: list[dict[str, Any]]) -> str:
    """Render tool/query output as a ``<results>`` block, one ``<row>`` each.

    Structured results — SQL rows, API payloads — belong in tagged rows, not a
    pretty-printed table the model has to reverse-engineer."""
    if not rows:
        return render_block("results", "  (empty)")
    body = "\n".join(
        render_block("row", "  " + ", ".join(f"{k}={v}" for k, v in row.items()), index=i)
        for i, row in enumerate(rows, start=1)
    )
    return render_block("results", body)


# ---------------------------------------------------------------------------
# Demo: the token cost of tools, and lean vs bloated side by side.
# ---------------------------------------------------------------------------

def _bloated_get_orders() -> ToolDef:
    """A realistic auto-generated tool def: verbose prose, redundant schema
    metadata, and a kitchen-sink parameter list."""
    return ToolDef(
        name="get_orders",
        description=(
            "This tool allows you to retrieve a list of orders from the order "
            "management system. You can use it to look up orders by customer, "
            "by status, or by date range. Please note that this tool returns "
            "at most 100 orders per call and you should paginate if you need "
            "more. Always double-check the customer id before calling."
        ),
        parameters={
            "customer_id": {
                "type": "string",
                "title": "Customer Id",
                "description": "The unique identifier of the customer whose orders you want to fetch.",
                "examples": ["cust_123", "cust_456"],
            },
            "status": {
                "type": "string",
                "title": "Status",
                "description": "Filter by order status.",
                "enum": ["open", "shipped", "delivered", "cancelled"],
                "default": "open",
            },
            "limit": {
                "type": "integer",
                "title": "Limit",
                "description": "Maximum number of orders to return (1-100).",
                "default": 20,
                "examples": [10, 20, 50],
            },
            "additionalProperties": False,
        },
        required=["customer_id"],
    )


def _lean_get_orders() -> ToolDef:
    """The same capability, trimmed to what the model needs to choose and call
    it correctly."""
    return ToolDef(
        name="get_orders",
        description="List a customer's orders, optionally filtered by status.",
        parameters={
            "customer_id": {"type": "string", "description": "Customer to fetch orders for."},
            "status": {
                "type": "string",
                "description": "Order status filter.",
                "enum": ["open", "shipped", "delivered", "cancelled"],
            },
            "limit": {"type": "integer", "description": "Max orders to return (1-100)."},
        },
        required=["customer_id"],
    )


def demo() -> None:
    bloated = _bloated_get_orders()
    auto_trimmed = ToolDef(
        name=bloated.name,
        description=bloated.description,
        parameters=trim_schema(bloated.parameters),
        required=bloated.required,
    )
    lean = _lean_get_orders()

    print("=== One tool definition, three ways (token cost) ===")
    print(f"bloated (as generated)     {bloated.tokens():>4} tokens")
    print(f"trim_schema() applied      {auto_trimmed.tokens():>4} tokens")
    print(f"lean (hand-written)        {lean.tokens():>4} tokens")
    saved = bloated.tokens() - lean.tokens()
    pct = round(100 * saved / bloated.tokens())
    print(f"-> lean saves {saved} tokens ({pct}%) on ONE tool, before any message.\n")

    print("=== A catalog pays that cost per tool, every request ===")
    catalog = ToolCatalog([
        _bloated_get_orders(),
        ToolDef("cancel_order", "Cancel an order by id.",
                {"order_id": {"type": "string", "description": "Order to cancel."}}, ["order_id"]),
        ToolDef("refund_order", "Issue a refund for an order.",
                {"order_id": {"type": "string", "description": "Order to refund."},
                 "amount": {"type": "number", "description": "Refund amount."}}, ["order_id"]),
        ToolDef("search_kb", "Search the help-center knowledge base.",
                {"query": {"type": "string", "description": "Search query."}}, ["query"]),
        ToolDef("escalate", "Escalate the case to a human agent.",
                {"reason": {"type": "string", "description": "Why to escalate."}}, ["reason"]),
    ])
    print(f"full catalog ({len(catalog.tools)} tools)   {catalog.total_tokens():>4} tokens")
    print(f"after trimmed()          {catalog.trimmed().total_tokens():>4} tokens")

    picked = catalog.trimmed().select("customer wants a refund on their order", max_tools=2)
    names = ", ".join(t.name for t in picked.tools)
    print(f"after select(query, 2)   {picked.total_tokens():>4} tokens  -> [{names}]\n")

    print("=== Structured blocks the model parses reliably ===")
    docs = [
        ContextItem(text="Refunds are processed within 5 business days.", source="policy"),
        ContextItem(text="Order #A-7742 shipped on 2026-02-03.", source="orders"),
    ]
    print(render_documents(docs))
    print(render_results([{"order_id": "A-7742", "status": "shipped", "total": 42.0}]))


if __name__ == "__main__":
    demo()
