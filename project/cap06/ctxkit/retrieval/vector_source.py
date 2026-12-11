"""Chapter 5: ``VectorSource`` — retrieval as a first-class ``Source``.

Chapter 3 defined ``Source``: anything with ``fetch(query) -> list[ContextItem]``.
Here we build a real one on the Chapter 5 primitives — ``chunk_text``,
``Embedder``, ``VectorIndex``. ``VectorSource`` embeds the query, searches the
index, and turns the cosine hits into ``ContextItem``s (score included), so it
drops straight into a ``ContextBuilder`` next to any other source. Nothing
upstream had to know retrieval was coming — that is the payoff of the stable
contract.
"""

from __future__ import annotations

from ..core import ContextItem
from .chunker import chunk_text
from .embeddings import Embedder
from .vector_index import VectorIndex


class VectorSource:
    """A ``Source`` backed by a ``VectorIndex`` and an ``Embedder``.

    On ``fetch`` it embeds the query, retrieves the top ``k`` records, and
    returns them as ``ContextItem``s. The cosine score becomes the item's
    ``score``, which is exactly what the builder's ``assemble`` stage ranks on.
    """

    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        name: str = "vector",
        k: int = 5,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.name = name
        self.k = k

    def fetch(self, query: str) -> list[ContextItem]:
        query_vector = self.embedder.embed([query])[0]
        hits = self.index.search(query_vector, k=self.k)
        return [
            ContextItem(
                text=record.text,
                source=self.name,
                score=score,
                metadata=dict(record.metadata),
            ).ensure_tokens()
            for score, record in hits
        ]


def vector_source_from_documents(
    documents: list[str],
    *,
    embedder: Embedder | None = None,
    name: str = "kb",
    k: int = 3,
    max_tokens: int = 80,
) -> VectorSource:
    """End-to-end factory: documents -> chunk -> embed -> index -> Source.

    Offline by default (the hashing ``Embedder``). Pass ``embedder=Embedder(
    provider=VoyageClient())`` to swap in a real provider — nothing else changes.
    """
    embedder = embedder or Embedder()
    index = VectorIndex()
    for doc_id, document in enumerate(documents):
        chunks = chunk_text(document, max_tokens=max_tokens)
        vectors = embedder.embed(chunks)
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            index.add(chunk, vector, {"doc": doc_id, "chunk": i})
    return VectorSource(index, embedder, name=name, k=k)


def demo() -> None:
    """A small knowledge base becomes a ``Source``, plugs into Chapter 3's
    builder under Chapter 2's budget, and answers a query with the most
    relevant chunks — no network required."""
    from ..budget import Budget
    from ..pipeline import ContextBuilder

    documents = [
        "Refunds are processed within five business days once approved. "
        "The refund window is 30 days from the ship date. After that the sale "
        "is final and no refund can be issued.",
        "Digital downloads are non-refundable once the file has been accessed. "
        "Exchanges follow the same 30-day window but require original packaging.",
        "Our loyalty program awards one point per dollar spent. Points expire "
        "twelve months after they are earned.",
    ]

    source = vector_source_from_documents(documents, name="policy", k=3)
    builder = ContextBuilder(
        sources=[source],
        budget=Budget(total=200_000, reserved_for_output=1_024),
    )

    query = "How long do I have to request a refund?"
    result = builder.build(query)
    items = result.items if hasattr(result, "items") else result

    print(f"query: {query}\n")
    print(f"retrieved {len(items)} items (ranked by cosine score):")
    for rank, item in enumerate(items, start=1):
        print(f"  {rank}. score={item.score:.3f} tokens={item.tokens}  {item.text[:70]}...")


if __name__ == "__main__":
    demo()
