import json
import os
import pathlib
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
    "x" * 200,              # many grams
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
            [str(bsc_hex)], input=case["text"], capture_output=True, text=True,
            encoding="utf-8", check=True,
        )
        assert out.stdout.strip() == case["hex"], repr(case["text"])
