"""Chapter 13: evaluating CONTEXT quality — not model quality.

Every other file in ctxkit *produces* context. This one *judges* it. The
distinction matters: a benchmark like MMLU scores the model. Here we score the
thing you control — the retrieved-and-assembled context that gets handed to the
model. Three questions, three metrics:

- **Context relevance** — is the assembled context on-topic for the query, or
  padded with items that have nothing to do with it?
- **Retrieval recall & precision** — did we get the items the answer needs
  (recall), and how much noise did we drag in with them (precision)?
- **Groundedness / faithfulness** — is a candidate answer actually supported by
  the context we assembled, or is the model free-associating?

Everything runs offline via the Chapter 5 ``Embedder`` (hashing bag-of-words),
so the whole harness works with no network and no API key. Pass a real
``client`` and the same functions upgrade to an LLM judge. The general eval
discipline — building labeled sets, avoiding leakage, reading aggregates
honestly — is the subject of the sibling book *AI Evals in Practice*; this
chapter applies it to context specifically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .core import ContextItem
from .pipeline import ContextBuilder
from .retrieval.embeddings import Embedder

# Judging/planning tasks use the balanced model per the ctxkit stack.
JUDGE_MODEL = "claude-sonnet-5"

# An item counts as "retrieved" only if it carries an id we can match to gold.
ID_KEY = "id"


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine of two vectors. The Embedder already L2-normalizes, so this is a
    dot product in practice, but we stay explicit and safe against zero norms."""
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _sentences(text: str) -> list[str]:
    """Split an answer into claim-sized units for groundedness checks."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# --------------------------------------------------------------------------- #
# Metric 1: context relevance — is the assembled context on-topic?
# --------------------------------------------------------------------------- #
def context_relevance(
    query: str,
    items: list[ContextItem],
    embedder: Embedder | None = None,
    client: Any | None = None,
    model: str = JUDGE_MODEL,
) -> float:
    """Mean on-topicness of ``items`` for ``query``, in ``[0, 1]``.

    Offline: average cosine similarity between the query and each item (negative
    similarities clamped to 0). With a ``client``, an LLM judge rates each item
    on-topic or not and we return the fraction that pass — a stricter, more
    semantic read. The judge falls back to the embedding heuristic on any error.
    """
    if not items:
        return 0.0
    if client is not None:
        judged = _judge_relevance(query, items, client, model)
        if judged is not None:
            return judged
    embedder = embedder or Embedder()
    qv = embedder.embed([query])[0]
    vecs = embedder.embed([it.text for it in items])
    sims = [max(0.0, _cosine(qv, v)) for v in vecs]
    return sum(sims) / len(sims)


def _judge_relevance(
    query: str, items: list[ContextItem], client: Any, model: str
) -> float | None:
    """Ask the model which items are on-topic; return the pass fraction or None."""
    numbered = "\n".join(f"[{i}] {it.text}" for i, it in enumerate(items))
    prompt = (
        "You are judging whether each context snippet is ON-TOPIC for a query. "
        "Reply with one line per snippet: its index, a colon, then YES or NO.\n\n"
        f"QUERY: {query}\n\nSNIPPETS:\n{numbered}"
    )
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text
        yes = len(re.findall(r":\s*yes", text, flags=re.IGNORECASE))
        return yes / len(items)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Metric 2: retrieval recall & precision — did we get the right items?
# --------------------------------------------------------------------------- #
def retrieval_metrics(
    retrieved_ids: set[str], relevant_ids: set[str]
) -> tuple[float, float, float]:
    """Return ``(precision, recall, f1)`` against a gold set of relevant ids.

    - precision = fraction of retrieved items that were relevant (noise penalty).
    - recall    = fraction of relevant items we actually retrieved (miss penalty).
    - f1        = harmonic mean, the single number for ranking configurations.

    Edge cases follow the usual convention: retrieving nothing gives precision 1
    (no wrong items) but recall 0; an empty gold set gives recall 1.
    """
    hits = retrieved_ids & relevant_ids
    precision = len(hits) / len(retrieved_ids) if retrieved_ids else 1.0
    recall = len(hits) / len(relevant_ids) if relevant_ids else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


# --------------------------------------------------------------------------- #
# Metric 3: groundedness / faithfulness — is the answer supported?
# --------------------------------------------------------------------------- #
def groundedness(
    answer: str,
    items: list[ContextItem],
    embedder: Embedder | None = None,
    client: Any | None = None,
    threshold: float = 0.35,
    model: str = JUDGE_MODEL,
) -> float:
    """Fraction of the answer's sentences supported by the assembled context.

    Offline: a sentence is "supported" if its best cosine similarity to any
    context item clears ``threshold``. This is a lexical proxy for entailment —
    crude, but it reliably catches the failure that matters: an answer asserting
    facts that appear nowhere in the context. With a ``client``, a stricter
    entailment judge replaces the heuristic (and falls back to it on error).
    """
    claims = _sentences(answer)
    if not claims:
        return 1.0
    if not items:
        return 0.0
    if client is not None:
        judged = _judge_groundedness(claims, items, client, model)
        if judged is not None:
            return judged
    embedder = embedder or Embedder()
    ctx_vecs = embedder.embed([it.text for it in items])
    claim_vecs = embedder.embed(claims)
    supported = 0
    for cv in claim_vecs:
        best = max((_cosine(cv, ev) for ev in ctx_vecs), default=0.0)
        if best >= threshold:
            supported += 1
    return supported / len(claims)


def _judge_groundedness(
    claims: list[str], items: list[ContextItem], client: Any, model: str
) -> float | None:
    """Ask the model which claims are entailed by the context; return the rate."""
    context = "\n".join(f"- {it.text}" for it in items)
    numbered = "\n".join(f"[{i}] {c}" for i, c in enumerate(claims))
    prompt = (
        "Given only the CONTEXT, decide whether each CLAIM is fully supported. "
        "Do not use outside knowledge. Reply one line per claim: index, colon, "
        "YES or NO.\n\n"
        f"CONTEXT:\n{context}\n\nCLAIMS:\n{numbered}"
    )
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text
        yes = len(re.findall(r":\s*yes", text, flags=re.IGNORECASE))
        return yes / len(claims)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# The eval harness: score a ContextBuilder over a labeled dataset.
# --------------------------------------------------------------------------- #
@dataclass
class EvalCase:
    """One labeled example. ``relevant_ids`` is the gold set of item ids that
    a good retrieval should surface for ``query``; ``answer`` is an optional
    candidate response to check for groundedness against the built context."""

    query: str
    relevant_ids: set[str]
    answer: str | None = None


@dataclass
class CaseResult:
    query: str
    relevance: float
    precision: float
    recall: float
    f1: float
    groundedness: float | None
    retrieved: set[str]


@dataclass
class EvalReport:
    """Aggregated metrics over a dataset, plus per-case detail for debugging."""

    n: int
    relevance: float
    precision: float
    recall: float
    f1: float
    groundedness: float | None
    cases: list[CaseResult] = field(default_factory=list)

    def show(self, name: str = "report") -> str:
        g = "n/a" if self.groundedness is None else f"{self.groundedness:.2f}"
        return (
            f"{name:<16} n={self.n} | relevance={self.relevance:.2f} "
            f"precision={self.precision:.2f} recall={self.recall:.2f} "
            f"f1={self.f1:.2f} groundedness={g}"
        )


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def evaluate(
    builder: ContextBuilder,
    dataset: list[EvalCase],
    embedder: Embedder | None = None,
    client: Any | None = None,
) -> EvalReport:
    """Run ``builder`` over every case and aggregate the three context metrics.

    The builder is treated as a black box: we call ``build(query)``, read the
    ids off the returned items, and score. That means this harness works on the
    Chapter 3 ``ContextBuilder`` *and* on anything with the same ``build``
    signature — a Session's ``build_context``, a full engine, a competitor.
    """
    embedder = embedder or Embedder()
    results: list[CaseResult] = []
    for case in dataset:
        items = builder.build(case.query)
        retrieved = {
            str(it.metadata[ID_KEY]) for it in items if it.metadata.get(ID_KEY)
        }
        precision, recall, f1 = retrieval_metrics(retrieved, case.relevant_ids)
        relevance = context_relevance(case.query, items, embedder, client=client)
        grd = (
            groundedness(case.answer, items, embedder, client=client)
            if case.answer is not None
            else None
        )
        results.append(
            CaseResult(case.query, relevance, precision, recall, f1, grd, retrieved)
        )

    grounded_scores = [r.groundedness for r in results if r.groundedness is not None]
    return EvalReport(
        n=len(results),
        relevance=_mean([r.relevance for r in results]),
        precision=_mean([r.precision for r in results]),
        recall=_mean([r.recall for r in results]),
        f1=_mean([r.f1 for r in results]),
        groundedness=_mean(grounded_scores) if grounded_scores else None,
        cases=results,
    )


def compare(
    labeled: list[EvalCase],
    a: tuple[str, ContextBuilder],
    b: tuple[str, ContextBuilder],
    key: str = "f1",
    embedder: Embedder | None = None,
    client: Any | None = None,
) -> tuple[EvalReport, EvalReport, str]:
    """Evaluate two configurations on the same dataset and name the winner.

    ``key`` is the field of ``EvalReport`` to rank on (default ``f1``). Ties go
    to the first config — pick a decisive key for your workload.
    """
    embedder = embedder or Embedder()
    name_a, builder_a = a
    name_b, builder_b = b
    report_a = evaluate(builder_a, labeled, embedder, client)
    report_b = evaluate(builder_b, labeled, embedder, client)
    winner = name_a if getattr(report_a, key) >= getattr(report_b, key) else name_b
    return report_a, report_b, winner


# --------------------------------------------------------------------------- #
# Demo: build a labeled corpus, compare two settings, pick the winner. Offline.
# --------------------------------------------------------------------------- #
class _ScoredCorpus:
    """A tiny Source that scores every item by query similarity via Embedder.

    Stands in for the real VectorSource (Chapter 5) so this file runs standalone.
    Each item carries an ``id`` in metadata so the harness can match retrieval
    against the gold set.
    """

    def __init__(self, items: list[ContextItem], embedder: Embedder) -> None:
        self._items = items
        self._embedder = embedder

    def fetch(self, query: str) -> list[ContextItem]:
        qv = self._embedder.embed([query])[0]
        vecs = self._embedder.embed([it.text for it in self._items])
        out: list[ContextItem] = []
        for it, v in zip(self._items, vecs):
            out.append(
                ContextItem(
                    text=it.text,
                    source=it.source,
                    score=max(0.0, _cosine(qv, v)),
                    metadata=dict(it.metadata),
                ).ensure_tokens()
            )
        return out


def _demo() -> None:
    from .budget import Budget

    embedder = Embedder()

    def item(id_: str, text: str) -> ContextItem:
        return ContextItem(text=text, source="kb", metadata={ID_KEY: id_})

    corpus = [
        item("r1", "Refunds are issued within a 30-day window after purchase."),
        item("r2", "To request a refund, open a ticket with your order number."),
        item("r3", "Shipping to remote regions can add three business days."),
        item("n1", "The office kitchen restocks oat milk every Monday morning."),
        item("n2", "Our quarterly all-hands is scheduled for the last Friday."),
        item("n3", "The staging cluster runs the nightly database backup job."),
    ]
    source = _ScoredCorpus(corpus, embedder)

    dataset = [
        EvalCase(
            query="how long do I have to get a refund and how do I ask for one",
            relevant_ids={"r1", "r2"},
            answer=(
                "You have a 30-day window to request a refund. "
                "Open a ticket with your order number to start it."
            ),
        ),
    ]

    # Two configurations of the SAME pipeline, differing only in budget.
    tight = ContextBuilder([source], Budget(total=40, reserved_for_output=0))
    stuffed = ContextBuilder([source], Budget(total=400, reserved_for_output=0))

    report_a, report_b, winner = compare(
        dataset, ("tight", tight), ("stuff-everything", stuffed), key="f1"
    )
    print(report_a.show("tight"))
    print(report_b.show("stuff-everything"))
    print(f"\nwinner on f1: {winner}")


if __name__ == "__main__":
    _demo()
