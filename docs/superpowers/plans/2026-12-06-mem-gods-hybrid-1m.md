# Hybrid Read Path for Million-Fact Scale — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `mem_gods` recall work at ≥1M facts per scope while staying inside the §5.10 per-turn budget (T1 p50 ≤ 8 ms, p99 ≤ 25 ms on Unix; Windows floor documented). The current flat 128-byte `vectors.bin` brute-force scan is O(n) over n facts and is the blocker past ~50K.

**Architecture:** A hybrid of two read paths, chosen per query:
- **Path A — structured pre-filter (exact, cheap):** when the query yields a non-empty set of candidate fact ids from SQLite (by `subject`/`predicate`/`kind`/time), scan only those vectors. Exact, conformance-safe, dependency-free. Wins when extraction populates entities and queries are entity-shaped.
- **Path B — ANN index (approximate, fast):** an HNSW index over all 1M×1024-bit vectors for unfiltered/free-text queries. O(log n), ~1–5 ms. Adds a dependency; breaks byte-identical conformance (acceptable at this scale — conformance must be redefined as "within recall@k tolerance").

`vectors.bin` remains the source of truth (rebuildable). The ANN index is a derived, rebuildable artifact keyed by `fact.id`, exactly like `vectors.bin`. Supersession (`tx_to`) is handled by post-filtering ANN results against `fact_current`, plus periodic rebuild.

**Tech Stack:** Rust (edition 2021), `rusqlite` 0.43 (bundled), `serde_json`, plus an ANN crate (`usearch` or `vicinity` — decision in Task 1) and Python parity via the same crate's Python bindings (or a pure-Python fallback for tests).

**Spec deviation:** §5.2/§5.10's "no ANN, ≤50K fact tier" is superseded by this plan for scopes exceeding the 50K budget. The 50K brute-force path is retained as the small-scope fast path (Path 0) so small repos keep the original behaviour and conformance.

---

## Global Constraints

- **Three paths, one dispatcher.** `t1()` picks Path 0 (≤50K facts, brute force, exact), Path A (entity filter non-empty, exact), or Path B (ANN, approximate). Path 0 preserves the existing conformance contract verbatim.
- **`vectors.bin` is still truth.** Both new paths read from it (Path A by id lookup, Path B builds its index from it). A missing/corrupt index degrades to Path 0, never to "no memory."
- **Rebuildability.** `enc_ver` bump invalidates `vectors.bin` AND the ANN index. One version field covers both.
- **Supersession.** `tx_to IS NULL` is applied as a post-filter on every path's candidate ids; the ANN index is never authoritative for liveness.
- **No silent quality loss.** ANN recall@10 must be measured and reported before shipping; if it falls below 0.95 on the golden corpus, raise `ef_search` or fall back to Path 0.
- **Windows floor documented.** Path B's index load + query still pays the ~21 ms process spawn on Windows; the 8 ms target is only claimed on Unix or with a daemon (see option-2 discussion). This plan does not build a daemon.
- No `Co-Authored-By` or tool attribution in commit messages.

---

## Phase 0 — Measurement (before any code)

### Task 0: Baseline the real workload
**Files:** modify `scripts/` (new `bench_hybrid.py`), no production code.

- [ ] **Step 1:** Capture a real query distribution from a 1M-fact-shaped scope: count how many queries yield ≥1 subject/predicate hit vs. free-text. This decides whether Path A ever fires.
- [ ] **Step 2:** Measure Path 0 (current) at 1M facts to quantify the gap (expect ~46 ms scan + 128 MB alloc).
- [ ] **Step 3:** Decide the ANN crate (Task 1 input) based on measured build time at 1M (vecdb reports ~2.5 h for HNSW build — may be unacceptable for incremental Stop writes).

**Exit criterion:** a written note in this plan's "Decision log" section with the measured numbers and the crate choice.

---

## Phase 1 — ANN index (Path B), Rust side

### Task 1: Choose and pin the ANN crate
**Files:** `mem-gods-hook/Cargo.toml`, `Cargo.lock`.

- [ ] **Step 1:** Evaluate `vicinity` (HNSW, pure Rust, Python bindings exist) vs. `usearch` (HNSW + SIMD, C++ core) vs. `hnsw_rs`. Criteria: (a) 1024-dim bit-vector distance (Hamming) support, (b) incremental `add`, (c) serialize/deserialize to disk, (d) build time at 1M, (e) pure-Rust build on Windows without MSVC toolchain surprises.
- [ ] **Step 2:** Pin the chosen crate + version in `Cargo.toml`; record the choice and rationale in the Decision log.
- [ ] **Step 3:** Commit.

### Task 2: `AnnIndex` wrapper
**Files:** create `mem-gods-hook/src/ann.rs`; modify `lib.rs`.

**Interfaces:**
- `pub struct AnnIndex { inner: … }`
- `pub fn load_or_build(scope_dir: &Path, vectors: &VectorStore) -> Self` — loads `<scope>/ann.bin` if present and `enc_ver` matches; else builds from `vectors.bin` and persists.
- `pub fn search(&self, query: &[u8; VECTOR_BYTES], k: usize, ef: usize) -> Vec<(i64, u32)>` — returns `(fact_id, hamming)` sorted by distance then id, approximate.
- `pub fn len(&self) -> usize`.

- [ ] **Step 1:** Write failing tests (empty index → empty; build from 3 records → exact top-1 on a tiny corpus; persist + reload round-trips).
- [ ] **Step 2:** Implement `load_or_build` with an `enc_ver` sidecar file (`ann.encver`) so a stale index is rebuilt, not trusted.
- [ ] **Step 3:** Implement `search` returning Hamming distances recomputed from `vectors.bin` for the returned ids (ANN gives candidate ids only; exact distance keeps ranking consistent with Path 0).
- [ ] **Step 4:** Run tests; commit.

### Task 3: Path selection in `t1()`
**Files:** modify `mem-gods-hook/src/recall.rs`.

- [ ] **Step 1:** Add `PATH` enum or threshold constants: `SMALL_SCOPE_MAX = 50_000` (facts), `ANN_MIN = 50_001`.
- [ ] **Step 2:** `t1()`:
  1. If `vectors.len() <= SMALL_SCOPE_MAX`: Path 0 (existing brute force) — byte-identical to today.
  2. Else if entity filter non-empty: Path A (Task 5).
  3. Else: Path B — `ann.search(query, RERANK_LIMIT, ef)` → recompute exact Hamming for returned ids → fetch statements for those with `tx_to IS NULL`.
- [ ] **Step 3:** On any ANN error (missing index, corrupt, build failure), log to stderr and fall back to Path 0. Never deliver nothing.
- [ ] **Step 4:** Run conformance (Path 0 unchanged → still green); commit.

### Task 4: ANN recall measurement
**Files:** modify `tests/mem/test_bsc_port.py`-style harness → new `tests/mem/test_ann_recall.py`.

- [ ] **Step 1:** Build a 10K-fact golden scope (reuses `bench`-style generator).
- [ ] **Step 2:** For 100 random queries, compare ANN top-10 vs. brute-force top-10; assert recall@10 ≥ 0.95.
- [ ] **Step 3:** Sweep `ef_search` (50, 100, 200, 400) and record the latency/recall curve in the Decision log. Pick the smallest `ef` that clears 0.95.
- [ ] **Step 4:** Commit the chosen `ef` as a constant.

---

## Phase 2 — Structured pre-filter (Path A)

### Task 5: Query-side entity extraction
**Files:** create `mem_gods/entities.py` (Python) and a Rust port `mem-gods-hook/src/entities.rs`.

- [ ] **Step 1:** Define the extraction rule: a query yields candidate `subject`/`predicate` values by (a) exact token match against the distinct `subject`/`predicate` values in `fact` for this scope, and (b) prefix match for tokens ≥ 4 chars. Return the set of matching fact ids via `SELECT id FROM fact WHERE tx_to IS NULL AND (subject IN (...) OR predicate IN (...))`.
- [ ] **Step 2:** Cache the distinct subject/predicate sets per scope (they change only on write); invalidate on `Stop`/drain.
- [ ] **Step 3:** Wire into `t1()` Path A: if candidate set non-empty, scan only those vectors (gather 128-byte slices by id from `vectors.bin`), rank, fetch statements.
- [ ] **Step 4:** Tests: empty candidate set → falls through to Path B; non-empty → only those ids considered; byte-identical to a Python `handle()` that uses the same rule.
- [ ] **Step 5:** Commit.

### Task 6: Pre-filter threshold
- [ ] **Step 1:** If the candidate set exceeds 10_000 ids, Path A's scan is no better than Path 0; in that case, fall through to Path B. Tune the threshold from the Task 0 distribution.
- [ ] **Step 2:** Commit.

---

## Phase 3 — Index maintenance & supersession

### Task 7: ANN rebuild on supersession / enc_ver bump
**Files:** modify `ann.rs`, `import_cartridge.py`, `hook.py` (write path).

- [ ] **Step 1:** When a `Stop` adds facts, append to `vectors.bin` (existing) and incrementally `add` to the ANN index. If incremental add is unsupported by the chosen crate, mark the index stale (`ann.encver` mismatch) so the next read rebuilds.
- [ ] **Step 2:** When `enc_ver` bumps, delete `ann.bin` + `ann.encver`; next read rebuilds from `vectors.bin`.
- [ ] **Step 3:** `mem-gods drain` rebuilds both artifacts from scratch (the "repair" path).
- [ ] **Step 4:** Tests: stale index → rebuild; incremental add → new fact searchable within one turn.
- [ ] **Step 5:** Commit.

### Task 8: Supersession post-filter
- [ ] **Step 1:** Every path's candidate ids are filtered by `tx_to IS NULL` before statement fetch. Verify with a test: a superseded fact with a perfect vector match is excluded from output.
- [ ] **Step 2:** Commit.

---

## Phase 4 — Conformance redefinition

### Task 9: Redefine the conformance gate
**Files:** modify `tests/mem/test_hook_conformance.py`.

- [ ] **Step 1:** Path 0 (≤50K) remains byte-identical → existing 4-event test unchanged.
- [ ] **Step 2:** For scopes >50K, replace exact equality with a recall@k tolerance test: ANN top-k must contain ≥95% of brute-force top-k for the golden queries.
- [ ] **Step 3:** Add a drift guard: if the ANN crate version or `ef` changes, the recall test must be re-run and the new number recorded.
- [ ] **Step 4:** Commit.

---

## Phase 5 — Python parity (optional, later)

### Task 10: Python `handle()` uses the same paths
- [ ] **Step 1:** Port Path A and Path B to `mem_gods/recall.py` using the same crate's Python bindings (or a pure-Python HNSW fallback for tests only).
- [ ] **Step 2:** Keep `mem_gods/hook.py` as the installed entrypoint until the Rust binary covers the write path (delivery rows).
- [ ] **Step 3:** Commit.

---

## Decision log

- **2026-12-06:** 50K brute-force cap superseded for ≥50K-fact scopes. Path 0 retained for small scopes to preserve conformance.
- **ANN crate:** TBD (Task 1).
- **`ef_search`:** TBD (Task 4).
- **Path A threshold:** TBD (Task 6).
- **Recall@10 floor:** 0.95 (Task 4). If unattainable, fall back to Path 0 and document.

## Known gaps after this plan

- **No daemon.** Windows spawn floor (~21 ms) remains; 8 ms target only on Unix. See the daemon discussion.
- **Python parity deferred** to Phase 5; until then `mem_gods/hook.py` is the installed entrypoint and the Rust binary is read-only.
- **ANN build cost at 1M** (vecdb: ~2.5 h) may be unacceptable for incremental Stop writes; Task 0/1 must resolve whether to build incrementally or batch via `drain`.
- **Approximate recall.** Path B is not byte-identical; the conformance gate is redefined as recall@k tolerance for large scopes.

## Self-review notes

- Path 0 is unchanged, so the existing 72-test suite stays green throughout Phases 1–4.
- `vectors.bin` remains the single source of truth; both new paths are derived and rebuildable.
- `tx_to IS NULL` is applied on every path; the ANN index is never authoritative for liveness.
- `enc_ver` covers both `vectors.bin` and the ANN index.
- The biggest risk is Path A's entity extraction quality (Task 5); if extraction is noisy, Path A rarely fires and we lean entirely on Path B. Task 0 measures this.
EOF
echo "written"