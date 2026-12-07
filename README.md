# mem_gods

<p align="center">
  <img src="https://raw.githubusercontent.com/sensesVoid/mem_gods/main/mem_gods.png" alt="mem_gods logo" width="160" />
</p>

> **Push-based memory for LLM agents.** SQLite is the truth, a 128-byte hypervector
> index is the rerank, and nothing waits for a tool call.

[![CI](https://github.com/sensesVoid/mem_gods/actions/workflows/ci.yml/badge.svg)](https://github.com/sensesVoid/mem_gods/actions/workflows/ci.yml)
[![Release](https://github.com/sensesVoid/mem_gods/actions/workflows/release.yml/badge.svg)](https://github.com/sensesVoid/mem_gods/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.2-blue.svg)](https://github.com/sensesVoid/mem_gods/releases)
[![PyPI](https://img.shields.io/pypi/v/mem_gods.svg)](https://pypi.org/project/mem_gods/)

---

## What is this?

Most "agent memory" systems bolt a vector database onto the side and hope the model
remembers to call `search_memory`. `mem_gods` does the opposite: it **pushes**
relevant memories into the prompt on every turn, so the model never has to ask.

Under the hood it's three small ideas:

1. **SQLite is the truth.** Facts, skills, agent state, and episodes live in one
   local SQLite file. No external service, no network, no daemon.
2. **A 128-byte hypervector** stored on each fact row (`fact.vec`) ranks facts
   by Hamming distance. It's derived state — backfilled automatically.
3. **Two tiers, by construction.** T0 is static working state rendered at session
   start; T1 is the per-turn push of current beliefs reranked by the index, plus
   skills whose trigger keys match the turn. Both assemble greedily under a token
   budget, so the packet is bounded by design.

No tool call required. No vector DB to run. No API keys.

## Status

| Area | Status |
|---|---|
| Rust hook (`mem-gods-hook`) | Stable — single build, SIMD |
| Cross-platform release binaries | Shipping (Linux, macOS, Windows) |
| Stop-path extractor (Needle / Cactus 4) | Built in |
| Large-scope read path | Shipped — O(live) row-vector scan, no ANN |

**Current version:** `1.0.2`

## Benchmarks

Measured on the live-only row-vector path (see `BENCHMARKS.md`).

![scan latency](assets/bench_scan.png)
![context rot](assets/bench_rot.png)

- 1M facts (40K live): scan ALL 2374.7 ms p50 vs scan LIVE 94.3 ms p50 (25.2x).
- Context rot: MRR 1.0 and top-1 100% across 0–2000 noise facts; stale leakage 0.0.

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

One command

```bash
pip install mem_gods && mem-gods install
```

`mem-gods install` writes the hook entries into `~/.claude/settings.json`
(keeping a backup, and preserving your other settings), and is safe to rerun.
That is the whole setup: no migration step, no per-project configuration, and
no command the model has to remember. The schema upgrades itself when a scope
is opened, and rows written by older versions heal in the background.

If memory is ever degraded (for example facts without a row vector), session
start says so on **stderr** — it never spends prompt tokens on diagnostics.

From a local build, the same single line:

```bash
maturin build && pip install target/wheels/*.whl && mem-gods install
```

Or grab a prebuilt wheel for your platform from the latest release:

- https://github.com/sensesVoid/mem_gods/releases

(Windows, macOS, Linux — x86_64 and aarch64.)

### Use

```python
from mem_gods.recall import recall

hits = recall(conn, scope="my-project", query="what did we decide about auth?")
for h in hits:
    print(h.why, "->", h.text)
```

The hook runs on `Stop` events and writes durable facts automatically — no manual
`remember()` calls needed.

### Skills

Skills are never catalogued into the prompt. A turn receives a skill body only
when the task asks for it: by id (`follow skill 12 for this`) or because the
skill's name or trigger keys appear as whole words in the prompt. At most one
triggered skill is sent per turn, capped at 200 tokens (400 for an explicit id),
and a long procedure is cut on a line boundary and marked `[truncated]` rather
than crowding out the facts.

When a skill does not reach the turn, the id query works from the shell:

```bash
mem-gods skill        # list ids and names
mem-gods skill 12     # print that skill's full body
```

### Documents

Markdown and plain-text files are ingested automatically at `SessionStart`, so
project notes and design docs arrive without a tool call. The hook walks the
scope root and `MEM_GODS_NOTES_DIR` (if set), skips build/cache directories, and
stops after one second; the next session continues from another file. To run a
full pass by hand, or just inspect the index:

```bash
mem-gods docs               # counts for docs, chunks, links, missing vectors
mem-gods docs --ingest      # walk now, then print the same counts
mem-gods docs --json        # one JSON object for scripts
mem-gods docs --watch       # re-ingest every 2s until Ctrl-C
mem-gods docs --watch --once # run a single ingest/report cycle and exit
```

Chunks are about 400 tokens. Recall narrows candidates with SQLite FTS5, reranks
them with the same 128-byte hypervector as facts, and follows `[[wikilinks]]`,
inline markdown links, and reference-style markdown links (including multiline
definitions) for up to two hops.
Document chunks always rank below beliefs and skills. The link graph is stored in SQLite (`doc_link`); visualisation belongs in
a separate tool, not in the memory path.

## Architecture

Single build: a Rust binary (`mem-gods-hook`) that opens the SQLite store
read-only and writes no `delivery` rows. Each fact's 128-byte hypervector lives
in `fact.vec`, and a partial index on `tx_to IS NULL` lets a turn rank only the
current beliefs — the read is O(live), not O(total), and stays flat as history
grows. Rows written by older versions heal themselves in the background.
No ANN index is used: measured exact live-only scans met the latency budget.

```
┌─────────────────────────────────────────────────────┐
│  mem-gods-hook (Rust, SIMD)                         │
│  └─ SQLite = truth  (facts, skills, docs, state)    │
│  └─ fact.vec/doc_chunk.vec = 128-byte HDC (rerank)  │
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
| `mem-gods-hook` (Rust) | 1.0.2 |
| Rust toolchain (pinned) | 1.97.1 |

## Links

- **Repository:** https://github.com/sensesVoid/mem_gods
- **Releases:** https://github.com/sensesVoid/mem_gods/releases
- **CI:** https://github.com/sensesVoid/mem_gods/actions
- **Issues:** https://github.com/sensesVoid/mem_gods/issues

## License

[MIT](./LICENSE) — do whatever you want, just keep the notice.
