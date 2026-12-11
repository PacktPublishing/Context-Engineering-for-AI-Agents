# ctxkit

A small, dependency-free **context engine** you build one chapter at a time in
*Context Engineering for AI Agents*. By Chapter 15 it is a complete, working
system: retrieval, memory, assembly, compression, tool context, sessions,
evaluation, caching, and cost accounting — all behind one call.

Everything runs **offline** (a local hashing embedder, extractive compression,
an offline summary stub, a ~4-chars/token estimator). Pass a real Anthropic
`client` and the same code upgrades in place to LLM summaries, LLM compression,
LLM-judge evals, and exact token counts. Standard library only.

## Run the capstone

```bash
cd project/cap15
python3 -m ctxkit
```

It ingests a few documents, runs a short multi-turn session through the
`ContextEngine`, and prints the engineered context plus per-turn cost/cache
stats — no API key required.

## Quick use

```python
from ctxkit import ContextEngine
from ctxkit.budget import Budget
from ctxkit.session import Session

engine = ContextEngine(budget=Budget(total=8_000, reserved_for_output=1_024))
engine.ingest("Refunds are issued within a 30-day window.", source="policy")

session = Session(Budget(total=2_000, reserved_for_output=0))
session.pin("The user is Priya, an SRE.")
session.add_user("What is the refund window?")

result = engine.build_context("What is the refund window?", session=session)
print(result.context)   # the rendered <context> block
print(result.stats())   # items, input tokens, cost, cache hits
# result.request -> pass straight to client.messages.create(**result.request)
```

## Module map

| Module         | Chapter | What it adds |
|----------------|---------|--------------|
| `naive.py`     | 1  | The "stuff everything in the prompt" baseline, and why it breaks. |
| `tokens.py`    | 2  | `estimate_tokens` / `count_tokens`. |
| `budget.py`    | 2  | `Budget` — window split between input and reserved output. |
| `core.py`      | 3  | `ContextItem` and the `Source` protocol. |
| `pipeline.py`  | 3  | `ContextBuilder` — retrieve → assemble → compress. |
| `template.py`  | 4  | `PromptTemplate` — static instructions vs dynamic context. |
| `retrieval/`   | 5–6 | `chunk_text`, `Embedder`, `VectorIndex`. |
| `memory/`      | 7–8 | `ConversationBuffer`, `RollingSummaryMemory`, `VectorMemory`, `GraphMemory`. |
| `assembly.py`  | 9  | `Assembler` — rank, dedup, order (best at both ends), pack under budget. |
| `compress.py`  | 10 | Extractive/abstractive compressors, `compress_to_budget`. |
| `tools.py`     | 11 | `ToolDef` / `ToolCatalog` — tool definitions as budgeted context. |
| `session.py`   | 12 | `Session` — long-horizon multi-turn state under a budget. |
| `evals.py`     | 13 | Context-quality metrics + an eval harness. |
| `cache.py`     | 14 | Prompt caching + a client-side `MemoCache`. |
| `cost.py`      | 14 | Token-cost accounting, `RequestBudget`, `Ledger`, latency notes. |
| `engine.py`    | 15 | **`ContextEngine`** — every piece behind `build_context`. |
| `__main__.py`  | 15 | The offline capstone demo. |

## The one call

```
engine.build_context(query, session=...) -> BuildResult
```

`BuildResult` carries the assembled `items`, the rendered `context` string, a
ready-to-send Messages-API `request`, and the accounting: `input_tokens`,
`cost`, `memo_hit`, `prefix_cached`. The engine also plugs into the Chapter 13
eval harness directly — `evaluate(engine, dataset)` works because `engine.build`
returns the item list.
