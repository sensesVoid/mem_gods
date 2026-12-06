"""Append-only hypervector sidecar.

Text lives in SQLite; these 128-byte records are a derived cache that can be
rebuilt from the facts at any time. Records are 1-based and dense, so record
``n`` occupies bytes ``(n-1)*128 .. n*128`` and lines up with ``fact.id`` n.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from sqac import BSCEncoder

VECTOR_BYTES = 128
DIMS = VECTOR_BYTES * 8
SEED = "sqac-v1"
NGRAM = 3
ENC_VER = 1  # bumping this invalidates exactly one rebuild

from sqac import _simd  # SIMD ships with sqac; single build, no pure-Python fallback

_encoder: BSCEncoder | None = None


class VectorStoreCorrupt(ValueError):
    """The sidecar does not hold a whole number of records."""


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

    Used when vectors live in SQLite (``fact.vec``): the caller already holds
    only the live rows, so this is O(live) I/O with no full-file read.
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


class VectorStore:
    """A flat file of packed hypervectors, appended and scanned as a batch."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def __len__(self) -> int:
        return self.path.stat().st_size // VECTOR_BYTES

    def append(self, fact_id: int, vec: bytes) -> None:
        if len(vec) != VECTOR_BYTES:
            raise ValueError(f"vector must be {VECTOR_BYTES} bytes, got {len(vec)}")
        expected = len(self) + 1
        if fact_id != expected:
            raise ValueError(f"records are dense: expected id {expected}, got {fact_id}")
        with self.path.open("ab") as f:
            f.write(vec)
            f.flush()
            os.fsync(f.fileno())

    def get(self, fact_id: int) -> bytes | None:
        if fact_id < 1:
            return None
        offset = (fact_id - 1) * VECTOR_BYTES
        if offset + VECTOR_BYTES > self.path.stat().st_size:
            return None
        with self.path.open("rb") as f:
            f.seek(offset)
            return f.read(VECTOR_BYTES)

    def scan_ids(
        self, query: bytes, ids: list[int], limit: int = 256
    ) -> list[tuple[int, int]]:
        """Rank only the given 1-based fact ids by Hamming distance.

        Cost is O(len(ids)), not O(total records): superseded vectors never
        crowd out live ones or slow the scan. Exact — same distances as `scan`.
        """
        if len(query) != VECTOR_BYTES:
            raise ValueError(f"query must be {VECTOR_BYTES} bytes, got {len(query)}")
        if not ids or limit <= 0:
            return []
        n = len(self)
        with self.path.open("rb") as f:
            raw = f.read(n * VECTOR_BYTES)
        valid = [i for i in ids if 1 <= i <= n]
        if not valid:
            return []
        buf = b"".join(
            raw[(i - 1) * VECTOR_BYTES: i * VECTOR_BYTES] for i in valid
        )
        sims = _simd.bulk_similarity(query, buf, len(valid), DIMS)
        pairs = [(valid[k], round(DIMS * (1.0 - s))) for k, s in enumerate(sims)]
        pairs.sort(key=lambda p: (p[1], p[0]))
        return pairs[:limit]

    def scan(self, query: bytes, limit: int = 2000) -> list[tuple[int, int]]:
        """Every record ranked by Hamming distance to ``query``, best first."""
        if len(query) != VECTOR_BYTES:
            raise ValueError(f"query must be {VECTOR_BYTES} bytes, got {len(query)}")
        n = len(self)
        if n == 0 or limit <= 0:
            return []

        with self.path.open("rb") as f:
            keys = f.read(n * VECTOR_BYTES)

        # bulk_similarity returns similarity in [0, 1]; the reader ranks by
        # distance, so convert and keep the exact integer it came from.
        sims = _simd.bulk_similarity(query, keys, n, DIMS)
        pairs = [
            (i + 1, round(DIMS * (1.0 - s)))
            for i, s in enumerate(sims)
        ]

        pairs.sort(key=lambda p: (p[1], p[0]))
        return pairs[:limit]

    def rebuild(self, pairs: Iterable[tuple[int, bytes]]) -> None:
        """Rewrite the file densely from an ordered iterable of (id, vector)."""
        tmp = self.path.with_suffix(".tmp")
        try:
            with tmp.open("wb") as f:
                expected = 1
                for fact_id, vec in pairs:
                    if fact_id != expected:
                        raise ValueError(
                            f"records are dense: expected id {expected}, got {fact_id}")
                    if len(vec) != VECTOR_BYTES:
                        raise ValueError(
                            f"vector must be {VECTOR_BYTES} bytes, got {len(vec)}")
                    f.write(vec)
                    expected += 1
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, self.path)

    def integrity(self) -> None:
        size = self.path.stat().st_size
        if size % VECTOR_BYTES:
            raise VectorStoreCorrupt(
                f"{self.path} is {size} bytes, not a multiple of {VECTOR_BYTES}")
