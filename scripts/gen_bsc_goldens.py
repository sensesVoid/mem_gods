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
