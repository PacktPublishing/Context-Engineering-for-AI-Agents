"""Naive context handling: stuff everything into the prompt and hope.

This is the baseline for the whole book. It works on toy inputs and breaks
on realistic ones. Run it directly to watch it break:

    python -m ctxkit.naive

Everything here runs OFFLINE. If the `anthropic` SDK and an API key are
present we call a real model; otherwise we fall back to a deterministic
stub so the demo always runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Claude Sonnet 5 ships a large window, but "large" is not "infinite" — and
# every token you send is paid for and attended over. We use a deliberately
# small budget here so the failure is visible on a laptop, not a data center.
DEFAULT_MODEL = "claude-sonnet-5"
CONTEXT_WINDOW = 8_000  # tokens we allow ourselves for this demo


def estimate_tokens(text: str) -> int:
    """Rough offline token count (~4 characters per token).

    The real number comes from the tokenizer via
    `client.messages.count_tokens(...)`. This local estimate is good enough
    to reason about budgets without a network round-trip, and it is what we
    formalize into `tokens.py` in Chapter 2.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


@dataclass
class Document:
    """One retrievable chunk of knowledge."""

    doc_id: str
    text: str

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class NaivePrompt:
    """The result of stuffing everything into one string."""

    text: str
    total_tokens: int
    doc_count: int
    overflow: bool
    dropped_docs: list[str] = field(default_factory=list)


def build_naive_prompt(
    question: str,
    knowledge_base: list[Document],
    context_window: int = CONTEXT_WINDOW,
    reserved_for_output: int = 1_000,
) -> NaivePrompt:
    """Concatenate the ENTIRE knowledge base ahead of the question.

    No relevance ranking, no ordering, no compression. This is the "more
    context is better" instinct taken to its logical, broken conclusion.
    If the blob exceeds the window we do the only thing a naive system can:
    blindly truncate whatever did not fit.
    """
    budget = context_window - reserved_for_output
    header = "You are a helpful assistant. Answer using the context below.\n\n"
    footer = f"\n\nQuestion: {question}\nAnswer:"
    running = estimate_tokens(header) + estimate_tokens(footer)

    kept: list[Document] = []
    dropped: list[str] = []
    for doc in knowledge_base:
        if running + doc.tokens > budget:
            dropped.append(doc.doc_id)
            continue
        kept.append(doc)
        running += doc.tokens

    body = "\n\n".join(f"[{d.doc_id}]\n{d.text}" for d in kept)
    text = header + body + footer
    return NaivePrompt(
        text=text,
        total_tokens=estimate_tokens(text),
        doc_count=len(kept),
        overflow=bool(dropped),
        dropped_docs=dropped,
    )


def ask(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Send the prompt to Claude, or a deterministic stub if offline.

    The stub deliberately mimics the failure mode of a real model buried
    under noise: it answers from whatever context is most prominent, not
    from what is most relevant.
    """
    try:
        import os

        import anthropic  # type: ignore

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("no API key")
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text
    except Exception:
        return _stub_answer(prompt)


def _stub_answer(prompt: str) -> str:
    """Offline stand-in: grab the FIRST fact it trips over, ignore the rest.

    This is 'lost in the middle' in miniature — the buried relevant line is
    not the one that surfaces.
    """
    for line in prompt.splitlines():
        line = line.strip()
        if line.lower().startswith("fact:"):
            return line[len("fact:") :].strip()
    return "I don't have enough clear context to answer."


def _demo_knowledge_base() -> list[Document]:
    """One relevant document hidden among many plausible distractors."""
    noise = [
        Document(
            f"policy-{i:02d}",
            "Fact: Standard support requests are answered within two "
            "business days under the general service agreement.",
        )
        for i in range(40)
    ]
    # The one line that actually answers the question, buried in the middle.
    answer = Document(
        "policy-priority",
        "Fact: Priority-tier customers receive a response within four hours, "
        "twenty-four hours a day.",
    )
    noise.insert(20, answer)
    return noise


def main() -> None:
    question = "How fast do priority-tier customers get a response?"
    kb = _demo_knowledge_base()

    prompt = build_naive_prompt(question, kb)
    print(f"Documents in knowledge base : {len(kb)}")
    print(f"Documents that fit          : {prompt.doc_count}")
    print(f"Prompt size (est. tokens)   : {prompt.total_tokens}")
    print(f"Overflowed the window       : {prompt.overflow}")
    if prompt.overflow:
        print(f"Silently dropped documents  : {len(prompt.dropped_docs)}")
    print("-" * 56)
    print(f"Q: {question}")
    print(f"A: {ask(prompt.text)}")
    print("-" * 56)
    print(
        "The correct answer was 'within four hours'. Naive stuffing either\n"
        "buried it under 40 near-identical distractors or dropped it on\n"
        "overflow. More context did not help — the RIGHT context would have."
    )


if __name__ == "__main__":
    main()
