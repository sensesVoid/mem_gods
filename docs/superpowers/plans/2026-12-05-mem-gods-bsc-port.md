# BSC Encoder Rust Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `mem-gods-hook` a bit-exact Rust port of `sqac.BSCEncoder.encode_bits` so the hook can rank T1 hits itself and Task 12's conformance suite has something to compare against.

**Architecture:** One module, `mem-gods-hook/src/bsc.rs`, holding four pure stages — atom, framing, grams, bundle — plus `encode_bits` composing them. Fidelity is proved in two directions: a committed golden-vector file that Python regenerates from the installed `sqac` and Rust must reproduce byte-for-byte, and a parity test that pipes the same corpus through a tiny `bsc_hex` binary and diffs the hex. The port adds no retrieval logic, no SQL, and no JSON.

**Tech Stack:** Rust (edition 2021), `sha2` 0.10 for the one primitive that must match `hashlib`, `serde_json` as a dev-dependency only, `cargo test` and `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-05-mem-gods-design.md` — with the parent plan `docs/superpowers/plans/2026-12-05-mem-gods.md`, Task 12, which is the consumer.

## Global Constraints

- `DIMS = 1024`, `SEED = "sqac-v1"`, `NGRAM = 3`, `VECTOR_BYTES = 128` — copied from `mem_gods/vectors.py`. Not configurable in this port.
- The encoder is the ABI: any change to its output requires bumping `mem_gods/vectors.py:ENC_VER` and one full `VectorStore.rebuild`. A port that is *almost* right is worse than no port, because it silently mis-ranks instead of failing.
- Windows + Linux + macOS. No `unsafe`, no platform-specific code.
- The `abi3` constraint in the spec applies to the Python-extractor boundary. This crate is a binary, so **do not add PyO3**.
- The hook never holds a vault key and the encoder never sees `store_type` (spec §5.5).
- Release binary dependencies: `sha2` only. `serde_json` is `[dev-dependencies]`.
- Fidelity contract: identical to `sqac.BSCEncoder` on text drawn from Unicode 15.0 and earlier. CPython 3.12 ships Unicode 15.0; a current rustc ships newer tables and lowercases 55 code points Python leaves alone. Those 55 are out of scope by decision, not by oversight — see Task 3.
- No `Co-Authored-By` or tool attribution in commit messages.

## Review Focus

The port is judged by inputs nobody types on purpose. Each line below is pinned by a test in the task named.

1. **Bytes vs characters.** `"héllo"` is 5 chars and 6 bytes; `"😀 dog"` is 5 chars and 8 bytes. Python slices grams by code point. A byte slice either panics on a char boundary or silently yields different grams — a wrong vector, not an error. → Task 4.
2. **Python's `strip()` is not `str::trim()`.** Python strips `U+001C`–`U+001F`; Rust's `trim()` does not (verified: `char::is_whitespace('\u{1c}') == false`). Those four characters arrive in text copied out of some editors and terminals. → Task 3.
3. **Unicode version skew in lowercasing.** Rust's tables are newer than CPython 3.12's, so 55 code points lowercase in Rust and not in Python. The port accepts this and pins the size of the skew so a toolchain upgrade cannot widen it silently. → Task 3.
4. **Repeated trigrams.** Bundling is a multiset vote: `"the the"` contributes `the` twice. Deduplicating grams first is a natural "optimisation" that changes the vote. → Task 4.
5. **Blank input versus input with no letters.** `""` and `"   "` encode to 128 zero bytes; `"!?;:"` must not. Zero is not "no answer" — a downstream scan must still rank it, and Task 12's binary must not treat it as a wildcard. → Task 5.

---

### Task 1: Golden corpus and the Python drift guard

**Files:**
- Create: `scripts/gen_bsc_goldens.py`
- Create: `mem-gods-hook/tests/goldens/bsc.json` (generated once, committed)
- Test: `tests/mem/test_bsc_port.py`

**Interfaces:**
- Consumes: `sqac.BSCEncoder(dims=1024, seed="sqac-v1", ngram=3).encode_bits(text) -> bytes` from the installed package.
- Produces: `bsc.json` with shape `{"dims": 1024, "seed": "sqac-v1", "ngram": 3, "cases": [{"text": str, "hex": str}]}` — 13 cases in the order listed below. Tasks 5 reads this file; the Python test re-reads it forever.

This task exists so the Rust port has an oracle that does not require Python at test time, and so an `sqac` upgrade that changes the encoder fails a test instead of quietly invalidating `vectors.bin`.

- [ ] **Step 1: Write the failing test**

```python
# tests/mem/test_bsc_port.py
import json
import os
import pathlib
import shutil
import subprocess

import pytest
from sqac import BSCEncoder

ROOT = pathlib.Path(__file__).parents[2]
GOLDENS = ROOT / "mem-gods-hook" / "tests" / "goldens" / "bsc.json"

PINNED = [
    "",                     # blank: all-zero vector
    "   ",                  # blank with padding
    "a",                    # shortest non-blank
    "ab",                   # shorter than one trigram
    "\u001c a \u001c",      # C0 separators Python strips and Rust does not
    "the the",              # repeated trigram: multiset vote
    "a a a a a",            # repeated trigram, dominating
    "héllo",                # chars != bytes
    "\U0001F600 dog",       # astral plane
    "ΑΣ",                   # final sigma
    "Alice prefers Rust",   # realistic fact
    "!?;:",                 # no letters at all
    "x" * 200,              # multi-block, many grams
]


def _load():
    return json.loads(GOLDENS.read_text(encoding="utf-8"))


def test_golden_file_covers_the_pinned_edge_cases():
    assert [case["text"] for case in _load()["cases"]] == PINNED


def test_installed_encoder_still_matches_committed_goldens():
    data = _load()
    enc = BSCEncoder(dims=data["dims"], seed=data["seed"], ngram=data["ngram"])
    for case in data["cases"]:
        assert enc.encode_bits(case["text"]).hex() == case["hex"], repr(case["text"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/mem/test_bsc_port.py -v`
Expected: FAIL — `FileNotFoundError` for `bsc.json`.

- [ ] **Step 3: Write the generator and produce the corpus**

```python
# scripts/gen_bsc_goldens.py
"""Regenerate the BSC golden vectors from the installed sqac encoder.

Run only when the encoder changes on purpose; bump mem_gods.vectors.ENC_VER
in the same commit, because every stored vector is now stale.
"""

import json
import pathlib

from sqac import BSCEncoder

CASES = [
    "", "   ", "a", "ab", "\u001c a \u001c", "the the", "a a a a a",
    "héllo", "\U0001F600 dog", "ΑΣ", "Alice prefers Rust", "!?;:", "x" * 200,
]
OUT = pathlib.Path("mem-gods-hook/tests/goldens/bsc.json")
DIMS, SEED, NGRAM = 1024, "sqac-v1", 3


def main() -> None:
    enc = BSCEncoder(dims=DIMS, seed=SEED, ngram=NGRAM)
    payload = {
        "dims": DIMS,
        "seed": SEED,
        "ngram": NGRAM,
        "cases": [{"text": c, "hex": enc.encode_bits(c).hex()} for c in CASES],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```

Run: `python scripts/gen_bsc_goldens.py`

`CASES` must stay identical to `PINNED` in the test — same strings, same order. `json.dumps` escapes the C0 separators, so the file stays plain ASCII on disk apart from the non-ASCII case bodies.

The corpus deliberately contains no character from the 55-code-point skew in Task 3. A case that did would make the Rust conformance test fail for a reason the port has already decided to accept, which would blur the signal from the cases that do matter.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/mem/test_bsc_port.py -v`
Expected: PASS (2 tests). Each `hex` is 256 characters.

- [ ] **Step 5: Commit**

```bash
git add scripts/gen_bsc_goldens.py mem-gods-hook/tests/goldens/bsc.json tests/mem/test_bsc_port.py
git commit -m "test(mem): pin BSC encoder output as a committed golden corpus"
```

---

### Task 2: Crate skeleton and the atom function

**Files:**
- Create: `Cargo.toml` (workspace root)
- Create: `mem-gods-hook/Cargo.toml`
- Create: `mem-gods-hook/src/lib.rs`
- Create: `mem-gods-hook/src/bsc.rs`
- Test: `mem-gods-hook/src/bsc.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `BscEncoder::new(seed: &str, ngram: usize) -> BscEncoder`, `BscEncoder::atom(&mut self, token: &str) -> [u8; VECTOR_BYTES]`, and the constants `DIMS`, `VECTOR_BYTES`, `SEED`, `NGRAM`. Tasks 3–5 add methods to the same struct.

The workspace root exists so Task 12's own verification command, `cargo build --release -p mem-gods-hook`, works from the repository root verbatim.

- [ ] **Step 1: Write the failing test**

At the bottom of a new `mem-gods-hook/src/bsc.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn atom_concatenates_sha256_over_seed_token_counter() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        let got = enc.atom("abc");

        let mut want = Vec::new();
        let mut counter = 0u32;
        while want.len() < VECTOR_BYTES {
            want.extend_from_slice(
                &Sha256::digest(format!("{SEED}:abc:{counter}").as_bytes()));
            counter += 1;
        }
        want.truncate(VECTOR_BYTES);

        assert_eq!(&got[..], &want[..]);
    }

    #[test]
    fn atom_is_stable_across_calls() {
        let mut enc = BscEncoder::new(SEED, NGRAM);
        assert_eq!(enc.atom("abc"), enc.atom("abc"));
    }
}
```

The format string `"{SEED}:abc:{counter}"` is the whole contract: no separators beyond the colons, counter from 0, UTF-8 bytes of that string. At 1024 dims that is exactly four digests, 128 bytes, no truncation — the `truncate` only matters if the dimension ever changes.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p mem-gods-hook atom`
Expected: FAIL — no `Cargo.toml` / `BscEncoder` not found.

- [ ] **Step 3: Create the crate**

`Cargo.toml` at the repository root:

```toml
[workspace]
members = ["mem-gods-hook"]
resolver = "2"
```

`mem-gods-hook/Cargo.toml`:

```toml
[package]
name = "mem-gods-hook"
version = "0.1.0"
edition = "2021"

[dependencies]
sha2 = "0.10"

[dev-dependencies]
serde_json = "1"
```

`mem-gods-hook/src/lib.rs`:

```rust
pub mod bsc;
```

In `bsc.rs`, above the tests:

```rust
pub const DIMS: usize = 1024;
pub const VECTOR_BYTES: usize = DIMS / 8;
pub const SEED: &str = "sqac-v1";
pub const NGRAM: usize = 3;

pub struct BscEncoder {
    seed: String,
    ngram: usize,
    atoms: std::collections::HashMap<String, [u8; VECTOR_BYTES]>,
}

impl BscEncoder {
    pub fn new(seed: &str, ngram: usize) -> Self { /* store, empty cache */ }

    /// Deterministic pseudo-random hypervector for one atom.
    pub fn atom(&mut self, token: &str) -> [u8; VECTOR_BYTES] { /* see below */ }
}
```

`atom` returns the cached value when present; otherwise hash `format!("{seed}:{token}:{counter}")` for `counter = 0, 1, …`, appending each 32-byte digest until `VECTOR_BYTES` is reached, truncate, cache, return. `atom` takes `&mut self` because of the cache; the hook is single-threaded, so no interior mutability is needed.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p mem-gods-hook atom`
Expected: PASS (2 tests). `Cargo.lock` is created; commit it.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml Cargo.lock mem-gods-hook/Cargo.toml mem-gods-hook/src/lib.rs mem-gods-hook/src/bsc.rs
git commit -m "feat(mem): Rust BSC atom hypervectors from seeded SHA-256"
```

---

### Task 3: Text framing that matches Python's `strip`

**Files:**
- Modify: `mem-gods-hook/src/bsc.rs`

**Interfaces:**
- Consumes: `VECTOR_BYTES` and `BscEncoder` from Task 2.
- Produces: `pub(crate) fn frame(text: &str) -> String` — the padded, lowercased string every later stage measures.

Python frames with `f"  {text.strip().lower()}  "`. Two measured facts shape this task:

- **Trimming differs by exactly four characters.** Python's `strip()` trims `U+001C`–`U+001F`; `char::is_whitespace` excludes them. No other whitespace code point differs (checked across all 29 Python whitespace characters).
- **Lowercasing agrees, and then some.** `to_lowercase` reproduces Python's `str.lower` on all 1433 code points Python maps — including the conditional Final_Sigma rule, which Rust does implement (`"ΑΣ".to_lowercase() == "ας"`, `"ΑΣΟΣ" == "ασος"`) — and additionally lowercases 55 code points that CPython 3.12 leaves alone, because rustc's Unicode tables are newer (Unicode 16.0 against CPython 3.12's 15.0). Examples: `U+1C89`, `U+A7CB`, `U+A7CE`.

That last point is a decision, not a bug to chase: a table generated from one Python version cannot be right for the four versions in the support range, and no such table is worth its maintenance. The port uses `to_lowercase`, accepts that a prompt containing one of those 55 characters encodes slightly differently, and pins the count so the skew cannot grow unnoticed. Only Python writes `vectors.bin`, so the cost is mild degradation on that one prompt, never a corrupt store.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn frame_pads_and_lowercases() {
    assert_eq!(frame("  Hi  "), "  hi  ");
}

#[test]
fn frame_strips_the_four_c0_separators_python_strips() {
    // Python: "\u{1c} a \u{1c}".strip() == "a". Rust's trim() alone leaves them.
    assert_eq!(frame("\u{1c} a \u{1c}"), "  a  ");
    assert_eq!(frame("\u{1d}\u{1e}\u{1f}x"), "  x  ");
}

#[test]
fn frame_keeps_interior_whitespace() {
    assert_eq!(frame("a\tb"), "  a\tb  ");
}

#[test]
fn lowercase_skew_beyond_python_312_is_a_known_55_code_points() {
    // CPython 3.12 (Unicode 15.0) lowercases 1433 code points. This toolchain
    // maps more, because its tables are newer. If this number moves, re-derive
    // the skew before landing the upgrade: it is the only place the port and
    // sqac can disagree.
    let mapped = (0u32..0x110000)
        .filter_map(char::from_u32)
        .filter(|c| {
            let low: String = c.to_lowercase().collect();
            low != c.to_string()
        })
        .count();
    assert_eq!(mapped, 1488);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p mem-gods-hook frame`
Expected: FAIL — `frame` not found.

- [ ] **Step 3: Implement `frame`**

```rust
/// Python's `str.strip()` trims Unicode White_Space *plus* the four C0
/// separator/terminator characters, which `char::is_whitespace` excludes.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(crate) fn frame(text: &str) -> String {
    let core = text.trim_matches(is_py_space).to_lowercase();
    format!("  {core}  ")
}
```

Order matters only in that `strip` precedes `lower`, as in Python. The two-space padding on both ends is what lets the first and last characters of a word participate in a trigram.

Do not add a generated lowercase table. The 1488/1433 gap is a function of the Python version, and the project supports 3.10–3.13; a table pinned to one of them would be wrong under the others, which is worse than a documented 55-code-point gap. The test above is the guard: it fails on a toolchain upgrade, which is the moment to re-derive.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p mem-gods-hook frame`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add mem-gods-hook/src/bsc.rs
git commit -m "feat(mem): frame text for BSC with Python-compatible strip"
```

---

### Task 4: Character grams and the majority bundle

**Files:**
- Modify: `mem-gods-hook/src/bsc.rs`

**Interfaces:**
- Consumes: `frame` (Task 3), `BscEncoder::atom` (Task 2).
- Produces: `pub(crate) fn grams(text: &str) -> Vec<String>`, `pub(crate) fn bundle(vecs: &[[u8; VECTOR_BYTES]]) -> [u8; VECTOR_BYTES]`, and `BscEncoder::bundle_grams(&mut self, grams: &[String]) -> [u8; VECTOR_BYTES]` for Task 5 to call.

`bundle` is a free function so it can be tested on hand-written vectors; it is deliberately not a method, because it reads no state.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn grams_count_is_chars_minus_ngram_plus_one() {
    assert_eq!(grams("  abc  ").len(), 5);
    assert_eq!(grams("  ab  ").len(), 4);
}

#[test]
fn grams_slice_by_char_not_byte() {
    assert_eq!(grams("héllo"), vec!["hél", "éll", "llo"]);
    assert_eq!(grams("\u{1F600}ab"), vec!["\u{1F600}ab"]);
}

#[test]
fn grams_preserve_duplicates() {
    // "  the the  " — the trigram "the" occurs twice and must be bundled twice.
    let g = grams("  the the  ");
    assert_eq!(g.iter().filter(|s| *s == "the").count(), 2);
}

#[test]
fn bundle_is_majority_vote_with_ties_unset() {
    let on = [0xFFu8; VECTOR_BYTES];
    let off = [0x00u8; VECTOR_BYTES];

    assert_eq!(bundle(&[]), off);
    assert_eq!(bundle(&[on]), on);
    assert_eq!(bundle(&[on, off]), off);        // 1 of 2 is not a majority
    assert_eq!(bundle(&[on, on, off]), on);     // 2 of 3 is
    assert_eq!(bundle(&[on, off, off]), off);
}

#[test]
fn bundle_counts_duplicate_vectors_separately() {
    let on = [0xFFu8; VECTOR_BYTES];
    let off = [0x00u8; VECTOR_BYTES];
    assert_eq!(bundle(&[on, on, off]), on);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p mem-gods-hook bsc::tests::grams bsc::tests::bundle`
Expected: FAIL — `grams` / `bundle` not found.

- [ ] **Step 3: Implement `grams` and `bundle`**

`grams` collects `text.chars()` into a `Vec<char>` — **never** `&text[i..i + n]` — then for `i in 0..count` joins `chars[i..i + self.ngram]` into a `String`, with `count = chars.len().saturating_sub(ngram - 1).max(1)`. The `max(1)` mirrors Python's `max(len - ngram + 1, 1)`; after framing a non-blank string is at least five characters, so it is unreachable, but it must not become a panic source if padding is ever changed.

`bundle` sets bit `b` of byte `i` when `2 * (number of vectors with that bit set) > vecs.len()`. The integer form is exact where Python compares against the float `len(vecs) / 2`, and both the empty and single-vector cases fall out of it with no special-casing. Iterate bytes outer, bits inner, `0x80 >> bit`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p mem-gods-hook`
Expected: PASS (all tests, including Task 2 and Task 3).

- [ ] **Step 5: Commit**

```bash
git add mem-gods-hook/src/bsc.rs
git commit -m "feat(mem): character-trigram grams and bit-majority bundling"
```

---

### Task 5: `encode_bits`, corpus conformance, and the parity binary

**Files:**
- Modify: `mem-gods-hook/src/bsc.rs`
- Create: `mem-gods-hook/src/bin/bsc_hex.rs`
- Modify: `tests/mem/test_bsc_port.py`

**Interfaces:**
- Consumes: `frame`, `grams`, `bundle`, `atom`, `BscEncoder::new`; and `bsc.json` from Task 1.
- Produces: `BscEncoder::encode_bits(&mut self, text: &str) -> [u8; VECTOR_BYTES]` — the function Task 12's binary calls to turn a prompt into a query vector — and the `bsc_hex` binary (`stdin` text → one line of 256 hex characters).

- [ ] **Step 1: Write the failing test**

In `bsc.rs`:

```rust
#[test]
fn blank_input_encodes_to_a_zero_vector() {
    let mut enc = BscEncoder::new(SEED, NGRAM);
    assert_eq!(enc.encode_bits(""), [0u8; VECTOR_BYTES]);
    assert_eq!(enc.encode_bits("   "), [0u8; VECTOR_BYTES]);
}

#[test]
fn punctuation_only_input_is_not_blank() {
    let mut enc = BscEncoder::new(SEED, NGRAM);
    assert_ne!(enc.encode_bits("!?;:"), [0u8; VECTOR_BYTES]);
}

#[test]
fn matches_the_committed_python_corpus() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("../tests/goldens/bsc.json")).unwrap();
    let mut enc = BscEncoder::new(
        data["seed"].as_str().unwrap(),
        data["ngram"].as_u64().unwrap() as usize,
    );

    let cases = data["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 13);

    for case in cases {
        let text = case["text"].as_str().unwrap();
        let got: String =
            enc.encode_bits(text).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(got, case["hex"].as_str().unwrap(), "text {text:?}");
    }
}
```

In `tests/mem/test_bsc_port.py`:

```python
@pytest.fixture(scope="module")
def bsc_hex():
    """Build the probe binary once; fail loudly rather than skip if cargo is absent."""
    subprocess.run(
        ["cargo", "build", "--release", "-p", "mem-gods-hook", "--bin", "bsc_hex"],
        cwd=ROOT, check=True,
    )
    exe = ROOT / "target" / "release" / ("bsc_hex.exe" if os.name == "nt" else "bsc_hex")
    assert exe.exists(), exe
    return exe


def test_rust_binary_reproduces_every_python_vector(bsc_hex):
    for case in _load()["cases"]:
        out = subprocess.run(
            [str(bsc_hex)], input=case["text"], capture_output=True, text=True, check=True,
        )
        assert out.stdout.strip() == case["hex"], repr(case["text"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p mem-gods-hook` then `python -m pytest tests/mem/test_bsc_port.py -v`
Expected: FAIL — `encode_bits` not found; pytest fails building `bsc_hex`.

- [ ] **Step 3: Implement `encode_bits` and the probe binary**

```rust
/// Encode text to one 128-byte hypervector, bit-identical to sqac's encoder.
pub fn encode_bits(&mut self, text: &str) -> [u8; VECTOR_BYTES] {
    let framed = frame(text);
    if framed.trim().is_empty() {
        return [0u8; VECTOR_BYTES];
    }
    let atoms: Vec<[u8; VECTOR_BYTES]> =
        grams(&framed).iter().map(|g| self.atom(g)).collect();
    bundle(&atoms)
}
```

`mem-gods-hook/src/bin/bsc_hex.rs`:

```rust
use std::io::{self, Read};

use mem_gods_hook::bsc::{BscEncoder, NGRAM, SEED};

fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).expect("stdin utf-8");
    let mut enc = BscEncoder::new(SEED, NGRAM);
    let hex: String = enc.encode_bits(&text).iter().map(|b| format!("{b:02x}")).collect();
    println!("{hex}");
}
```

The binary is a debugging and test surface, not part of the hook's shipped path. Reading the whole of stdin is correct here because the encoder strips trailing whitespace anyway, so a trailing newline from the shell is harmless — that is the same property that makes `frame` the right place to absorb it.

- [ ] **Step 4: Run tests to verify they pass**

Run:
```bash
cargo test -p mem-gods-hook
python -m pytest tests/mem/test_bsc_port.py -v
python -m pytest -q
```
Expected: all Rust tests pass; `tests/mem/test_bsc_port.py` passes 3 tests including 13 hex comparisons through the binary; the full Python suite stays at 49 passed plus the 3 new ones.

- [ ] **Step 5: Commit**

```bash
git add mem-gods-hook/src/bsc.rs mem-gods-hook/src/bin/bsc_hex.rs tests/mem/test_bsc_port.py
git commit -m "feat(mem): bit-exact BSC encode_bits with Python parity harness"
```

---

## What Task 12 still needs after this plan

This plan removes the *encoder* as a blocker. It does not make `tests/mem/test_hook_conformance.py` pass, because that test compares whole JSON documents and the binary still has to reproduce five Python behaviours. Each is a decision of its own, so they belong in a second plan rather than pad this one:

| Piece | What the port must reproduce |
|---|---|
| `injection.wrap_untrusted` | 230-character prefix, the body, then `"\n</SQAC_UNTRUSTED>"` — 248 characters of overhead around every item (measured: 267 total for an 18-character body). Spec §5.7 makes sanitising non-optional. |
| SQLite reads | `agent_state` for T0 ordered by `SECTION_ORDER` rank then `key`; `fact_current`; `skill WHERE retired_at IS NULL`. Needs a SQLite crate decision (`rusqlite` with `bundled`, most likely, so Windows needs no system library). |
| Ranking | `VectorStore.scan` ranks by **integer** Hamming distance, tie-broken by ascending id. Never a float similarity: `sqac._simd.bulk_similarity` returns similarity, and the Python side converts back with `round(1024 * (1 - s))`. |
| `estimate_tokens` | `max(1, len(text) // 4)` with `len` in **code points** — the same char/byte trap as the encoder, in the budget arithmetic rather than the grams. |
| `render_context` | 9,000-character greedy budget, whole items only, hard cap 10,000. |
| Output | Nested `hookSpecificOutput`, `{"hookEventName", "additionalContext"}`, and exit code 0 for every input including malformed JSON. |

Once both sides encode identically, hit ordering is forced: `1024` is a power of two, so `1.0 - distance / 1024.0` is exact in `f64` and the `(-score, id)` sort has no rounding ambiguity.

## Self-review notes

- Every `encode_bits` branch in `sqac/encoder.py` is covered: the normalizer is `None` in `mem_gods/vectors.py`, so it is deliberately not ported; `_permute` is never called by `encode_bits` (order-free bundling is the documented choice), so it is deliberately not ported either.
- `encode_bits_batch` and `similarity` are not ported: the first is a Python-side convenience, the second is superseded by integer popcount in the hook.
- Naming is consistent with the parent plan: `BscEncoder`, `encode_bits`, `DIMS`, `VECTOR_BYTES`, `SEED`, `NGRAM`.
- Verification commands name the package (`-p mem-gods-hook`) so they run from the repository root, matching Task 12's own command.
- The one known fidelity gap is the 55-code-point Unicode skew, which is sized by a test rather than claimed away. It is the only place this port and `sqac` can produce different bytes, and it is written down where the next reader will hit it.
