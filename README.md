# mem_gods

> **Push-based memory for LLM agents.** SQLite is the truth, a 128-byte hypervector
> index is the rerank, and nothing waits for a tool call.

[![CI](https://github.com/sensesVoid/mem_gods/actions/workflows/ci.yml/badge.svg)](https://github.com/sensesVoid/mem_gods/actions/workflows/ci.yml)
[![Release](https://github.com/sensesVoid/mem_gods/actions/workflows/release.yml/badge.svg)](https://github.com/sensesVoid/mem_gods/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/sensesVoid/mem_gods/releases)

---

## What is this?

Most "agent memory" systems bolt a vector database onto the side and hope the model
remembers to call `search_memory`. `mem_gods` does the opposite: it **pushes**
relevant memories into the prompt on every turn, so the model never has to ask.

Under the hood it's three small ideas:

1. **SQLite is the truth.** Facts, skills, agent state, and episodes live in one
   local SQLite file. No external service, no network, no daemon.
2. **A 128-byte hypervector sidecar** (`vectors.bin`) ranks facts by Hamming
   distance. It's a derived cache — rebuild it from the facts any time.
3. **Two tiers, by construction.** T0 is static working state rendered at session
   start; T1 is the per-turn push of current beliefs reranked by the index, plus
   skills whose trigger keys match the turn. Both assemble greedily under a token
   budget, so the packet is bounded by design.

No tool call required. No vector DB to run. No API keys.

## Status

| Area | Status |
|---|---|
| Python package (`mem_gods`) | Stable |
| Rust hook (`mem-gods-hook`) | Stable (byte-identical to Python on T0/T1) |
| Cross-platform release binaries | Shipping (Linux, macOS, Windows) |
| Needle (Stop-path extractor) | Built in (Cactus 4) |
| Hybrid 1M scale path | Planned (`docs/` — local only) |

**Current version:** `0.1.0`

## Who is this for?

- **You're building an LLM agent** and tired of the model forgetting things between
  turns.
- **You want memory that's local and inspectable** — it's just SQLite, open it
  with any DB browser.
- **You care about latency** — T0 renders in ~0 ms, T1 in milliseconds, with a
  bounded token budget.

If you've never wired up memory before, start with the [Quick start](#quick-start)
below. If you're a systems person, jump to [Architecture](#architecture).

## Quick start

### Install

```bash
pip install mem_gods
```

That's it — Needle (the Stop-path extractor) ships with the package now.

Want the Rust hook binary (faster, recommended for production)?

```bash
# Download from the latest release:
# https://github.com/sensesVoid/mem_gods/releases
```

Or build it yourself:

```bash
cargo build --release
```

### Use

```python
from mem_gods.recall import recall

hits = recall(conn, vectors, scope="my-project", query="what did we decide about auth?")
for h in hits:
    print(h.why, "->", h.text)
```

The hook runs on `Stop` events and writes durable facts automatically — no manual
`remember()` calls needed.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  Python: mem_gods  (extract, needle, recall, …)     │
│  └─ SQLite = truth  (facts, skills, state, episodes) │
│  └─ vectors.bin = 128-byte HDC sidecar (rerank)     │
└─────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────┐
│  Rust: mem-gods-hook  (Stop path, byte-identical)   │
│  └─ opens DB read-only, writes no delivery rows     │
└─────────────────────────────────────────────────────┘
```

- **Two axes:** `store_type` ∈ memory | agent | vault; `kind` ∈ fact | skill |
  task | episode | generic | doc.
- **Two-clock supersession:** `tx_to` (belief, reversible) vs `valid_to`
  (world, human only). Threshold θ = 0.75.
- **Scope** (git common dir) is the partition — count-based sharding was
  deliberately rejected.

## Versions

| Component | Version |
|---|---|
| `mem_gods` (Python) | 0.1.0 |
| `mem-gods-hook` (Rust) | 0.1.0 |
| Python | ≥ 3.10 |
| Rust toolchain (pinned) | 1.97.1 |

## Links

- **Repository:** https://github.com/sensesVoid/mem_gods
- **Releases:** https://github.com/sensesVoid/mem_gods/releases
- **CI:** https://github.com/sensesVoid/mem_gods/actions
- **Issues:** https://github.com/sensesVoid/mem_gods/issues

## License

[MIT](./LICENSE) — do whatever you want, just keep the notice.
