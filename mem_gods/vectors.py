"""Hypervector encoding for mem_gods.

Text lives in SQLite (``fact.vec``); these 128-byte records are the rerank
index. There is no sidecar file anymore: vectors are stored on the row and
scanned only over the current (live) beliefs.
"""

from __future__ import annotations

from sqac import BSCEncoder

VECTOR_BYTES = 128
DIMS = VECTOR_BYTES * 8
SEED = "sqac-v1"
NGRAM = 3
ENC_VER = 1  # bumping this invalidates exactly one rebuild

from sqac import _simd  # SIMD ships with sqac; single build, no pure-Python fallback

_encoder: BSCEncoder | None = None


def _default_encoder() -> BSCEncoder:
    global _encoder
    if _encoder is None:
        _encoder = BSCEncoder(dims=DIMS, seed=SEED, ngram=NGRAM)
    return _encoder


def encode_text(text: str, enc: BSCEncoder | None = None) -> bytes:
    """Encode text to one 128-byte hypervector."""
    return (enc or _default_encoder()).encode_bits(text)


def scan_pairs(
    query: bytes, items: list[tuple[int, bytes]], limit: int = 256
) -> list[tuple[int, int]]:
    """Rank ``(id, vector)`` pairs by Hamming distance to ``query``.

    Used by recall: the caller already holds only the live rows, so this is
    O(live) I/O with no full-file read.
    """
    if len(query) != VECTOR_BYTES:
        raise ValueError(f"query must be {VECTOR_BYTES} bytes, got {len(query)}")
    if not items or limit <= 0:
        return []
    buf = b"".join(vec for _, vec in items)
    sims = _simd.bulk_similarity(query, buf, len(items), DIMS)
    pairs = [(items[k][0], round(DIMS * (1.0 - s))) for k, s in enumerate(sims)]
    pairs.sort(key=lambda p: (p[1], p[0]))
    return pairs[:limit]