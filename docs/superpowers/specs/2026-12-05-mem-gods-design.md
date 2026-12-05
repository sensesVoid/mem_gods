# mem_gods — Design

> **Date**: 2026-12-05
> **Status**: Draft for review
> **Lineage**: evolution of SQAC (v1.0 line) into an automatic memory system.
> **Supersedes**: nothing yet. `docs/superpowers/specs/2026-11-15-sqac-v1-design.md`
> remains the record for the cartridge-era system.

---

## 1. Intent

SQAC works when the model chooses to use it. It usually doesn't. The protocol
in `skills/sqac-memory` depends on the model self-monitoring ("at every task
boundary, call `mem_checkpoint`"), and that is the one thing models are
measurably bad at: the trigger condition is not observable from inside the
turn. Adding more instruction text does not fix it, and `docs/PROBLEMS.md`
already cites the mechanism that makes it worse — as context grows the
instruction migrates toward the middle of the window and loses influence.

mem_gods inverts the relationship. Memory is **pushed** at deterministic
points in the harness lifecycle, so correctness no longer depends on the
model's judgement. The model stops being a memory client and becomes a
consumer of context it did not have to ask for.

The second half of the intent is that memory must not quietly rot. Facts go
stale, the encoder changes underneath the index, the goal moves mid-session.
Each of those needs a mechanism, not a policy document.

**One sentence:** a local, deterministic memory layer that pushes the right
context every turn, keeps its own index cheap, and can say exactly what it
believes, since when, and why.

---

## 2. Goals

1. **Zero-cooperation delivery.** Memory reaches the model without a tool call
   on every turn, in every supported harness.
2. **Bounded per-turn cost.** p50 ≤ 8 ms, p99 ≤ 25 ms for the injection path,
   independent of total corpus size.
3. **Bounded resident footprint.** No full-text corpus resident in RAM. The
   current 100K-entry store costs 473.8 MB RSS; the target is a small constant
   plus the OS page cache.
4. **Correct forgetting.** Supersession, not deletion, for facts. Partition
   drop for aged episodes. Secrets never enter any index.
5. **Rebuildable derivation.** Text is the source of truth; every derived
   artifact (vectors, typed fields) can be regenerated in a batch job.
6. **Measurable.** Every delivered item is logged, so injection quality is a
   number and not an opinion.

## 3. Non-goals (v1)

- **Docs / document ingestion.** Deferred. At chunk level a few thousand
  documents exceed a million rows and would dominate partitioning. The schema
  reserves `kind='doc'`; nothing populates it.
- Multimodal memory (image, audio, video).
- Multi-user / team server. v1 is per-user-local.
- Approximate nearest neighbour indexes. Not needed at the target scale (§7).
- A new query language. See §5.6.
- Cloud sync of the new database. SQAC's cartridge sync is untouched.

## 4. Anti-goals

These are failures even if the system works:

- **Memory that only arrives when asked for.** That is the current bug.
- **Secrets in an index.** Ever. Not in vectors, not in prompts, not in the
  reader process.
- **A model deciding what to delete.** Write-path judgement must be
  recoverable; destructive decisions stay with deterministic policy.
- **Full-text resident in memory.** Reintroduces the 473 MB problem.
- **Rewriting the system prompt per turn.** Destroys provider prompt caching.
- **Silent wrongness.** A stale fact presented as current is worse than no
  fact.

---

## 5. Design

### 5.1 Corpus model — episodes are not memories

The single most important structural decision. The corpus splits by access
pattern, not by topic:

| Tier | Contents | Volume | Access |
|---|---|---|---|
| **Episode** | raw turns, tool results, pre-compaction dumps | 1M+ rows | rare; deep search only |
| **Fact** | distilled, typed, bi-temporal statements | 10–50K rows | every turn |

At a million *facts* the system would be unbuildable. At a million *episodes*
plus a 50K fact tier, the hot path never touches the million. Retention acts
on episodes; retrieval acts on facts.

This is the direct successor to `KIND_TURN` vs `KIND_FACT` in `store.py`, with
the roles made explicit and enforced by separate tables.

### 5.2 Storage layout

| Artifact | Contents | Mode |
|---|---|---|
| `memory.db` | SQLite: episodes, facts, skills, tasks, agent state, jobs, delivery log | WAL |
| `vectors.bin` | append-only 128-byte records (1024-bit hypervectors), addressed by fact id | mmap, read-only |
| `vault` | unchanged SQAC encrypted cartridge | keychain / Argon2id |

**Text is truth. Vectors are a rebuildable derived cache.** If `vectors.bin`
diverges from `memory.db`, re-embed and continue. This is what keeps a
two-artifact design from becoming the dual-write coherence trap: there is only
ever one writer of truth, and the derived artifact has no independent state.

One `memory.db` set per **scope** (a project or vault). Scope is resolved at
open time as the **git common dir** of the working directory, falling back to
`CLAUDE_PROJECT_DIR`, then to the directory itself. Not plain `cwd`: a session
that `cd`s into a subdirectory would otherwise fragment one project's memory
across a dozen scopes. Scope resolution is therefore a genuinely routable partition — unlike SQAC's auto-split,
which shards by count and still scans every shard (`rack.py` documents
"search speed stays constant"; measured, it does not, because `search()`
merges across all shards at O(n) total).

### 5.3 Process model

At 1M rows the dominant cost is not the query, it is interpreter startup. A
Python hook that imports the package costs 100 ms+ before doing any work.
Therefore:

| Process | Language | Clock | Job |
|---|---|---|---|
| `mem-gods-hook` | Rust | synchronous, ~1–3 ms start | read path: open DB, query, emit `additionalContext` |
| `mem-gods extract` | Python + Cactus | inside `Stop`, after the answer is delivered | write path: extract, embed, supersede |

- The hook is a compiled binary. No IPC, no socket, no daemon lifecycle, no
  stale-socket failure mode. It opens SQLite directly (WAL permits concurrent
  readers) and exits.
- There is **no daemon**. The `Stop` hook runs the extractor inline: it fires
  after the answer has been delivered, so a 100–300 ms model call there is not
  user latency. If the hook times out or the backlog is deep, work lands in the
  `job` table and drains on the next turn or via `mem-gods drain`. SQLite is
  the queue: no second protocol, no process lifecycle to fail silently.
- **The reader never calls a model. The writer never sits in a turn.**

**The reader does write, but only append-only.** `delivery` rows are inserted
by the hook (one WAL append per turn, no contention with readers). `utility` is
never updated on the read path — the extractor folds delivery rows into
`utility` when it next runs. Otherwise the read path would take a write lock on every
turn from every concurrent CLI, which is the concurrency problem this design
exists to avoid.

### 5.4 Harness hooks (the delivery mechanism)

| Event | Action | Why it cannot be forgotten |
|---|---|---|
| `SessionStart` | inject T0 core | runs before the first prompt |
| `UserPromptSubmit` | inject T1 hits | runs after Enter, before the model sees the prompt |
| `PreCompact` | enqueue full transcript as episode | fires *before* the harness destroys context |
| `Stop` | record turn episode, then extract inline (overflow → `job`) | runs when the model finishes, off the user's critical path |
| `PostToolUse` | enqueue tool result episode | runs on every tool result |

`PreCompact` is the highest-value single hook. Harness compaction silently
destroys mid-session context — the amnesia described in `docs/PROBLEMS.md`
§1 happening while the user is still working — and it is the only moment the
raw material is available before it is gone.

Implementation constraints verified against the Claude Code hooks reference:

- `additionalContext` must be nested in `hookSpecificOutput`; a top-level key
  is silently ignored.
- Exit `0` adds context, `2` blocks, `1` delivers **nothing**.
- 10,000 character cap per string; beyond that the harness writes a file and
  passes a path plus a 2,000-character preview.
- T0 at `SessionStart` and T1 at `UserPromptSubmit` both land after the stable
  prefix, so neither invalidates the provider prompt cache.

Other harnesses get adapter modules. Harnesses with no lifecycle hooks fall
back to a transport proxy; that is a later, separate piece of work and is
explicitly out of v1 scope.

### 5.5 Kinds — two axes, not one enum

SQAC conflates two different things and the new schema must not. Entry kinds
are a property of a **row**; agent and vault are properties of a **store**,
with different files, isolation domains and keying.

- **`store_type`** ∈ `memory` | `agent` | `vault`
- **`kind`** ∈ `fact` | `skill` | `task` | `episode` | `generic` | `doc` (reserved)

Kind determines **delivery**, which is what makes it useful:

| kind | vectorized | tier | lifecycle |
|---|---|---|---|
| `agent` | no | T0 always | singletons overwritten |
| `fact` | yes | T1 push | bi-temporal supersession |
| `skill` | yes (trigger keys) | T1 on trigger | versioned |
| `task` | no | T1 working state | done → archived |
| `episode` | recent window only | T2 search | time-partitioned, evictable |
| `doc` | reserved | T2 | content-addressed |
| vault | **never** | **never** | external, reference-only |

Encoder input, per kind: `fact` embeds `statement`; `skill` embeds
`trigger_keys` (the routing surface, per the thought-injection result where
triggers rather than procedure text drive correct retrieval); `episode` is not
embedded outside a recent window. One `enc_ver` covers all three, so a single
version bump invalidates exactly one rebuild.

Two behaviours are already validated in the existing system and carry over
unchanged: `agent` sections are singletons (`docs/AGENT.md`), which is exactly
the replace-not-accumulate rule T0 requires; and `skill` injection with a
confidence gate and pattern gate produced 95% on the operator family at 17
output tokens (`docs/RESEARCH-thought-injection.md` §4.4).

**Vault is a prohibition from day one, not a feature.** The indexer filters
`store_type='vault'` before embedding; the database stores `vault:NAME`
references plus a hash for the audit chain; `mem-gods-hook` never holds a vault
key. `docs/VAULT.md` already resolves references at exec time — that stays.
`sqac vault scan` moves from periodic audit to a write-time gate in the extractor:
the extractor tags PII/secrets and routes or refuses.

### 5.6 Schema

```sql
CREATE TABLE episode (
  id          INTEGER PRIMARY KEY,
  scope       TEXT    NOT NULL,
  session     TEXT    NOT NULL,
  created_at  INTEGER NOT NULL,          -- unix ms, also the rowid ordering
  role        TEXT,
  kind        TEXT,                      -- turn | tool | precompact
  raw         TEXT    NOT NULL,          -- immutable
  enc_ver     INTEGER NOT NULL,
  deleted_at  INTEGER
);
CREATE INDEX episode_time ON episode(scope, created_at);

CREATE TABLE fact (
  id          INTEGER PRIMARY KEY,
  episode_id  INTEGER REFERENCES episode(id),
  statement   TEXT    NOT NULL,          -- distilled, retrievable
  subject     TEXT,
  predicate   TEXT,
  object      TEXT,
  kind        TEXT    NOT NULL DEFAULT 'fact',
  salience    REAL,
  utility     REAL    NOT NULL DEFAULT 0,
  valid_from  INTEGER NOT NULL,          -- when it became true
  valid_to    INTEGER,                   -- NULL = still true
  tx_from     INTEGER NOT NULL,          -- when we started believing it
  tx_to       INTEGER,                   -- NULL = current belief
  contradicts INTEGER,                   -- fact id this one conflicts with
  superseded_by INTEGER,                 -- fact id that replaced this belief
  enc_ver     INTEGER NOT NULL
);
CREATE INDEX fact_current ON fact(valid_to, tx_to);
CREATE INDEX fact_entity  ON fact(subject, predicate);

CREATE TABLE skill (
  id               INTEGER PRIMARY KEY,
  name             TEXT NOT NULL,
  body             TEXT NOT NULL,        -- procedure only, no answer
  pattern          TEXT,                 -- 'operator' | 'procedure' | ...
  trigger_keys     TEXT NOT NULL,        -- JSON array; source of the hypervector
  confidence_floor REAL NOT NULL DEFAULT 0.60,
  version          INTEGER NOT NULL,
  retired_at       INTEGER
);

CREATE TABLE task (
  id         INTEGER PRIMARY KEY,
  scope      TEXT NOT NULL,
  title      TEXT NOT NULL,
  body       TEXT,
  status     TEXT NOT NULL DEFAULT 'open',   -- open | done | archived
  priority   INTEGER,
  updated_at INTEGER NOT NULL
);

CREATE TABLE agent_state (
  scope      TEXT NOT NULL,
  section    TEXT NOT NULL,              -- identity|instruction|preference|goal|decision|note
  key        TEXT NOT NULL DEFAULT '',
  body       TEXT,
  priority   INTEGER,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (scope, section, key)
);

CREATE TABLE tension (
  id         INTEGER PRIMARY KEY,
  scope      TEXT NOT NULL,
  fact_a     INTEGER NOT NULL,           -- existing belief
  fact_b     INTEGER NOT NULL,           -- candidate challenge
  confidence REAL NOT NULL,              -- extractor's contradiction score
  status     TEXT NOT NULL DEFAULT 'open',  -- open | merged | dismissed
  created_at INTEGER NOT NULL,
  resolved_at INTEGER
);

-- Current belief: exactly the rows no later observation has retired.
CREATE VIEW fact_current AS
  SELECT * FROM fact WHERE tx_to IS NULL;

CREATE TABLE job (
  id         INTEGER PRIMARY KEY,
  kind       TEXT NOT NULL,              -- extract | embed | supersede | reembed
  payload    TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  attempts   INTEGER NOT NULL DEFAULT 0,
  done_at    INTEGER
);

CREATE TABLE delivery (
  turn_id             INTEGER NOT NULL,
  tier                TEXT NOT NULL,     -- T0 | T1 | T2
  item_kind           TEXT NOT NULL,
  item_id             INTEGER NOT NULL,
  rank                INTEGER,
  tokens              INTEGER,
  utility_at_delivery REAL
);
```

`delivery` is both the audit trail and the tuning dataset. Without it the
injection policy cannot be evaluated.

### 5.7 Retrieval contract

The operator SQL genuinely lacks is a knapsack under a token budget. It ships
as one function, not as new syntax:

```
recall(scope, query, budget_tokens, tier) -> [ {kind, id, text, score, why} ]
```

Assembly, in order:

1. **T0** — read `agent_state`, render the packet. Fixed size, no ranking.
2. **T1** — `fact WHERE valid_to IS NULL AND tx_to IS NULL`
   (`fact_current` index) and `skill WHERE retired_at IS NULL`. Hamming rerank
   over `vectors.bin` for facts; exact trigger match for skills. Take top
   R = 2,000 candidates.
3. **Budget** — greedy by score, dedupe by content hash, stop at
   `budget_tokens`. Never exceed it; emit less rather than truncate mid-item.
   Default budget: **800 tokens** for T1, **200** for T0. Both are config, not
   constants; they are the largest single lever on both cost and cache value.
4. **T2** — only on explicit deep search; FTS5 over a time-filtered episode
   range plus Hamming over the recent window.

Every returned item carries `why` — the tier, the matching key, and the
validity window — so a reviewer can see what the model was told.

**Injected memory is data, not instruction.** The whole payload passes through
`injection.wrap_untrusted` / `sanitize_for_injection` (already implemented)
before it is emitted. A stored fact is user-authored text; without this a pasted
sentence in a transcript becomes a live instruction on the next turn. This is
not optional and it is not deferred — retrieval that skips the sanitiser is a
prompt-injection vector by construction.

### 5.8 Drift

| Drift | Mechanism |
|---|---|
| Facts go stale | two-clock supersession: `tx_to` closes on accepted contradiction (reversible), `valid_to` closes only on human correction |
| Encoder changes | `enc_ver` per row; re-embed lazily by version, batched via `mem-gods drain` |
| Model stops consulting memory | structural: hooks, not instructions |
| Goal moves mid-session | T0 core is **rewritten** at checkpoint, never appended |

The fourth is the one usually got wrong. An always-on core that accumulates
becomes noise within hours; it must be replaced wholesale.

### 5.8.1 Supersession rules

`valid_to` means the world stopped being that way. `tx_to` means we stopped
believing it. They are independent, and the distinction is what lets the system
be both automatic and non-destructive.

| Case | `tx_to` | `valid_to` |
|---|---|---|
| Inferred contradiction, confidence ≥ θ | close | leave open |
| Inferred contradiction, confidence < θ | touch nothing; write a `tension` row | leave open |
| User asserts a correction ("no, it's X") | close | close |
| User retracts ("forget that") | close | close, plus `deleted_at` |

Retrieval reads `fact_current` (`tx_to IS NULL`), so the model never sees two
competing current beliefs. History is not lost: "what did we believe in March"
and "what was true in March" are both answerable.

Why this satisfies §4: the model **proposes**, it never decides. An inference
moves our belief pointer, and every such move is one reversible `UPDATE`
(`tx_to = NULL` restores the belief). Only a human moves world-truth. No review
queue, no permanent model judgement.

Low-confidence contradictions land in `tension`, which the extractor re-evaluates
when later evidence arrives. It is a queue, but automatic and invisible.

Defaults: θ = 0.75; ties broken by `tx_from DESC` so the most recently accepted
belief wins without judgement entering the read path.

### 5.9 Needle 3's role

**Extractor on the write path. Gate on a precomputed signal. Never in the
reader.**

- Its schema-constrained decode is what makes the typed columns fillable —
  output is grammar-guaranteed to parse.
- Its refusal behaviour (empty list rather than a guess) is what makes
  "inject nothing" the safe default at the gate.
- Runs only on the write path — the `Stop` hook, or `mem-gods drain` for
  backlog. Never in the reader, never inside a turn. Apache-2.0, CPU-only,
  8–29 MB, so it adds no service dependency and no GPU requirement.

The extractor tags and scores; it does not silently discard. Retention is
decided by deterministic policy — supersession in §5.8.1, retention window in
§9 item 3 — operating on data the extractor produced.

### 5.10 Measured cost targets

| Path | p50 | p99 | Composition |
|---|---|---|---|
| T0 | 0 ms | 0 ms | static, rendered at `SessionStart` |
| T1 | 8 ms | 25 ms | 1–3 ms process+open, ~0.6 ms scan, 2–5 ms decode |
| T2 | 60 ms | 200 ms | FTS5 + Hamming over a time-bounded episode range |

Derivation, marked so it can be checked against measurement:

- 50K facts × 128 bytes = **6.4 MB** of vectors, L3-resident; a full brute-force
  Hamming pass is **~0.6 ms** at ~20 ns/compare. This is why no ANN index is
  needed: keep the vector tier under ~10 MB and brute force wins on both
  latency and complexity.
- 1M episodes × ~45 tokens × ~4 B ≈ **180 MB** of text, on disk only.
- A 100K-entry full scan is memory-bandwidth-bound at **~1.3–2 ms**. SQAC's
  measured 543 ms at that size is therefore ~250× interpreter overhead, not an
  algorithmic wall. Recorded here so the claim "O(n) is the problem" is not
  carried forward untested.

---

## 6. Migration from SQAC

This is a major version: the runtime store changes, so `SqacStore`'s role
changes and a subset of the 400 existing tests change meaning (they test the
index, not the store).

| Concern | Decision |
|---|---|
| Package name | `sqac` stays; `mem_gods` is the system name |
| MCP server name | **unchanged** — existing `~/.claude/mcp.json` keeps working |
| `.sqac` format | retained as **import/export**, not runtime format |
| Existing cartridges | `mem-gods import <file>.sqac` → rows in `memory.db` |
| Existing MCP tools | retained as the **T2** escape hatch, not the primary path |
| Vault | unchanged, same file, same keying |
| Version | 2.0 |

`sqac`'s auto-split with `__N` shards stays meaningful for export only, where
shard count controls file size.

---

## 7. Approaches considered

**A. SQLite is truth, HDC is a derived index.** *(chosen)*
Removes the O(n) resident scan, the 473 MB footprint, and gets ACID,
multi-process writes, mutable bi-temporal rows, and rebuildable derivation.
Costs the "single file, mmap, no dependencies" runtime story — the cartridge
becomes the export format.

**B. Cartridge stays primary, SQL sidecar index.**
Preserves the novelty and the existing hot path; incremental. Rejected because
it inherits the resident-text problem it was meant to solve, and introduces
permanent dual-write coherence between two stores that both claim to be truth.

**C. Drop HDC from the runtime; SQLite + FTS5 + embeddings.**
Smallest and fastest to build, and BM25 has beaten most memory products in
independent evaluations. Rejected as the product because it discards the
distinctive capability (compositional binding, portable cartridges) — but it is
kept as the **control arm**: if mem_gods cannot beat it on measurement, HDC has
not earned its place.

HDC's surviving roles under A: associative reranking over a bounded candidate
set, compositional role-filler queries, and the export format. It is a tier,
not a substrate.

---

## 8. Constraints

- Windows + Linux + macOS; Python 3.10–3.13; Rust crate stays `abi3`.
- SQLite from the standard library; no server process.
- Needle 3 CPU-only, Apache-2.0, run locally.
- Hook payload ≤ 10,000 characters per string.
- No GPU, no embedding API, no network on the read path.
- Build must stay under 100 ms for a 100K-episode import (current measured
  throughput after the bundle optimization: ~1,050 entries/sec).

---

## 9. Left to the builder

Decisions that do not change the shape but must be made during planning:

1. Rust hook ↔ Python extractor boundary: shared schema constants generated from
   one source, or duplicated with a test that asserts equality.
2. Whether T1 injects on every turn or only when the candidate score clears a
   floor — and what that floor is. Must be measured, not guessed.
3. Episode retention window and the partition drop cadence.
4. Whether `vectors.bin` is one file per scope or one per fact table.
5. Hook adapter shape for harnesses beyond Claude Code.
6. The `why` string format — it is shown to reviewers and should be stable.
7. How the extractor obtains turn text. Hooks expose a `transcript_path` (JSONL);
   the expected mechanism is an offset cursor per session that tails it, rather
   than re-reading it. Confirm before planning the write path.

### 9.1 Resolved during review

1. **Extractor lifecycle — no daemon.** Extraction runs synchronously inside the
   `Stop` hook, which fires after the answer is delivered, so model latency
   there is not user latency. Overflow and anything exceeding the hook timeout
   lands in `job` and drains on the next invocation or via `mem-gods drain`.
   No process to start, no lifecycle to fail silently. `mem-gods drain` also
   covers batch re-embedding after an `enc_ver` bump.
2. **Supersession authority — two clocks.** See §5.8.1. The model moves the
   belief pointer reversibly; only a human moves world-truth.

---

## 10. Naming

- **System / project**: mem_gods
- **Python package**: `sqac` (unchanged)
- **Format**: `.sqac` (unchanged)
- **CLI**: `mem-gods` with `sqac` retained as an alias entrypoint
- **MCP server name**: `sqac` (unchanged — renaming breaks installed configs)
