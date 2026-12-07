# Changelog

All notable changes to `mem_gods` are documented here.

## [1.0.2] - 2026-12-07

### Changed
- Refactored ingest into focused helpers; unified CLI report formatting.
- Rust read path shares a single word-character helper.
- Non-ASCII FTS token handling in Python and Rust.

### Fixed
- Test docstrings cleaned of planning references.

## [1.0.1] - 2026-12-07

### Added
- Extraction evaluation harness wired into CI as a required check.
- `--once` flag for `mem-gods docs --watch` (single ingest/report cycle).
- CHANGELOG.md.

### Fixed
- Non-ASCII FTS token handling in both Python and Rust read paths.

## [1.0.0] - 2026-12-07

### Added
- First-class document management: `doc`, `doc_chunk`, and `doc_link` tables
  with an FTS5 index, chunking (~400 tokens), 128-byte hypervector rerank, and
  one-to-two-hop link expansion.
- Automatic ingestion of Markdown and plain-text files at `SessionStart`,
  walking the scope root and `MEM_GODS_NOTES_DIR`, skipping build/cache
  directories and stopping after one second.
- `mem-gods docs` CLI: status, manual ingest (`--ingest`), watch
  (`--watch`, `--interval`), single cycle (`--once`), and JSON output
  (`--json`).
- Rust read-path parity for document chunks (FTS narrowing, vector rerank,
  linked-document expansion) in `mem-gods-hook`.
- Wikilink, inline markdown, and reference-style markdown links (including
  multiline definitions) are extracted and resolved.
- Link edges rebuild whenever changed or deleted documents are detected, and
  when a new target appears.
- Extraction evaluation harness (`scripts/eval_extraction.py`) with fixtures
  and expected facts, runnable with a fake or real extractor.
- Health reporting includes document counts and missing vectors.

### Changed
- `build_tool_schema()` is now a facts-only array; the local Needle model
  previously filled top-level fields and returned an empty `facts` array.
- Ingest paths are normalized and unreadable documents are dropped.
- Document chunks always rank below beliefs and skills in recall.

### Fixed
- Overlong unbroken words are split to respect the chunk cap (deferred minor
  remains for non-ASCII FTS tokens).

## [0.1.0] - 2026-12-05

### Added
- Initial release: push-based memory for LLM agents.
- SQLite truth store with 128-byte hypervector rerank.
- Two-tier recall (T0 static state, T1 per-turn push).
- Supersession with two-clock model and threshold 0.75.
- Stop-path extractor (Needle / Cactus 4).
- `mem-gods install`, `compact`, and skill commands.
- Cross-platform release binaries and PyPI publishing.
"""