"""Chapter 4: separate STATIC instructions from DYNAMIC context.

Prompt engineering crafts the static part — who the assistant is, how it
should behave, what format to answer in. That part is written once and
changes rarely. Context engineering manages the dynamic part — the retrieved
facts, memory, and tool output that differ on every single turn.

``PromptTemplate`` holds the static instructions and knows how to fold the
dynamic context (produced by Chapter 3's ``ContextBuilder``) plus the user's
message into a request the Claude Messages API can execute.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .core import ContextItem
from .pipeline import ContextBuilder
from .tokens import DEFAULT_MODEL

# We fence the retrieved context in explicit tags. The model can then tell
# "material I was given for this turn" apart from "instructions" and "the
# user's question" — which sharply reduces prompt-injection and hallucination.
CONTEXT_OPEN = "<context>"
CONTEXT_CLOSE = "</context>"


@dataclass
class PromptTemplate:
    """Renders (system instructions + dynamic context + user turn) into the
    keyword arguments for ``client.messages.create``.

    ``system_instructions`` is STATIC. It does not mention any specific fact,
    document, or user — those arrive through ``render`` on each turn. Keeping
    it stable is also what makes prompt caching (Chapter 14) pay off.
    """

    system_instructions: str
    context_intro: str = (
        "Answer using only the context between the tags below. "
        "If the context does not contain the answer, say you don't know."
    )

    def format_context(self, items: list[ContextItem]) -> str:
        """Turn ranked items into a labelled, ordered block."""
        if not items:
            return "  (no context retrieved for this turn)"
        blocks: list[str] = []
        for rank, item in enumerate(items, start=1):
            label = item.source or "source"
            blocks.append(
                f'  <item rank="{rank}" source="{label}">\n'
                f"  {item.text}\n"
                f"  </item>"
            )
        return "\n".join(blocks)

    def render(self, items: list[ContextItem], user_turn: str) -> dict[str, Any]:
        """Produce ``{"system": ..., "messages": [...]}`` for the Messages API.

        Static instructions go in ``system``. Dynamic context is attached to
        the user turn, right above the question, so it is close to what the
        model must answer — never baked into the system prompt.
        """
        context_block = (
            f"{self.context_intro}\n"
            f"{CONTEXT_OPEN}\n{self.format_context(items)}\n{CONTEXT_CLOSE}"
        )
        user_content = f"{context_block}\n\nQuestion: {user_turn}"
        return {
            "system": self.system_instructions,
            "messages": [{"role": "user", "content": user_content}],
        }


def build_request(
    builder: ContextBuilder,
    template: PromptTemplate,
    user_turn: str,
) -> dict[str, Any]:
    """The whole point of the chapter, in one function: dynamic context flows
    through the builder, static instructions live in the template, and the two
    meet only at render time. No facts are hardcoded into any prompt string."""
    items = builder.build(user_turn)
    return template.render(items, user_turn)


def call_model(request: dict[str, Any], model: str = DEFAULT_MODEL, max_tokens: int = 1024) -> Any:
    """Send a rendered request to Claude. Imported lazily so the rest of the
    module runs offline."""
    from anthropic import Anthropic  # requires ANTHROPIC_API_KEY

    client = Anthropic()
    return client.messages.create(model=model, max_tokens=max_tokens, **request)


def demo() -> None:
    """Offline before/after: brittle mega-prompt vs instructions + engineered
    context. Prints the rendered request instead of calling the network."""
    from .budget import Budget
    from .core import ContextItem, ListSource

    # ---- BEFORE: one brittle string, static and dynamic fused together ----
    facts = "Order #A-7742 shipped 2026-02-03. Refund window is 30 days."
    mega_prompt = (
        "You are a support assistant for Northwind Tools. Be concise and "
        "polite. Always cite the order number. Here is what you know:\n"
        f"{facts}\n"
        "Now answer the customer: When will my refund window close?"
    )
    print("=== BEFORE: mega-prompt (instructions + data + question fused) ===")
    print(mega_prompt)
    print("Change any fact and you edit the prompt. Nothing is reusable.\n")

    # ---- AFTER: static template + dynamic context routed via the builder ----
    template = PromptTemplate(
        system_instructions=(
            "You are a support assistant for Northwind Tools. Be concise and "
            "polite. Always cite the order number when one is available."
        )
    )
    builder = ContextBuilder(
        sources=[
            ListSource(
                "orders",
                [
                    "Order #A-7742 shipped on 2026-02-03.",
                    "The refund window is 30 days from the ship date.",
                ],
            )
        ],
        budget=Budget(total=200_000, reserved_for_output=1_024),
    )
    request = build_request(builder, template, "When will my refund window close?")

    print("=== AFTER: engineered context ===")
    print("system:", request["system"])
    print("messages[0].content:\n" + request["messages"][0]["content"])
    print("\nSame instructions serve every customer; only <context> changes.")
    # To actually run it:  print(call_model(request).content[0].text)


if __name__ == "__main__":
    demo()
