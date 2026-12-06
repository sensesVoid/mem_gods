"""Phase 0 (corrected) — live-set measurement for mem_gods recall.

The recall path only ranks *current* beliefs (``fact_current`` == ``tx_to IS NULL``),
but ``vectors.scan`` reads every record in ``vectors.bin``, including superseded
ones. This harness measures:

  - total facts vs live (current) facts
  - scan latency over ALL vectors (today's behaviour)
  - scan latency over LIVE-ONLY vectors (the proposed cheap fix)

If live-only scan stays under the ~50K budget at realistic 1M-scale supersession
ratios, no ANN layer is needed — a periodic vector GC + live-only scan suffices.

Run:
  python scripts/bench_hybrid.py --total 1000000 --live 40000 --queries 100
  python scripts/bench_hybrid.py --total 200000 --live 50000 --queries 50
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqac import _simd

from mem_gods.vectors import DIMS, VECTOR_BYTES, encode_text

SUBJECTS = [
    "deploy target", "storage engine", "primary language", "indent style",
    "release branch", "test framework", "ci provider", "cloud region",
    "queue broker", "cache layer", "auth provider", "log aggregator",
]
VALUES = ["staging", "production", "postgres", "rust", "tabs", "main", "pytest"]


def build_vectors(path: Path, total: int, live: int, seed: int = 42):
    """Write `total` 128-byte vectors; the first `live` are 'current', rest dead."""
    rng = random.Random(seed)
    if path.exists():
        path.unlink()
    # Write in bulk; VectorStore.append fsyncs per record, far too slow for a
    # large measurement. Records are dense, so this is the same bytes.
    with path.open("wb") as f:
        for i in range(1, total + 1):
            subj = rng.choice(SUBJECTS)
            val = rng.choice(VALUES)
            f.write(encode_text(f"The {subj} is {val} number {i}."))
    live_ids = set(range(1, live + 1))
    return live_ids


def scan_buffer(keys: bytes, ids: list[int], query: bytes, limit: int):
    """SIMD-scan a prebuilt buffer of `len(ids)` 128-byte vectors.

    This isolates scan cost from file I/O and vector gathering; production keeps
    a compact live-only artifact so no per-query gather is needed.
    """
    n = len(ids)
    if n == 0:
        return []
    sims = _simd.bulk_similarity(query, keys, n, DIMS)
    pairs = [(ids[i], round(DIMS * (1.0 - s))) for i, s in enumerate(sims)]
    pairs.sort(key=lambda p: (p[1], p[0]))
    return pairs[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=200_000)
    ap.add_argument("--live", type=int, default=50_000)
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--json", help="write report to this path")
    args = ap.parse_args()

    if args.live > args.total:
        ap.error("--live cannot exceed --total")

    root = Path("bench_hybrid_work")
    root.mkdir(parents=True, exist_ok=True)
    vec_path = root / "vectors.bin"

    print(f"Building {args.total} vectors ({args.live} live / "
          f"{args.total - args.live} superseded)...")
    t = time.perf_counter()
    live_ids = build_vectors(vec_path, args.total, args.live)
    print(f"  built in {(time.perf_counter()-t)*1000:.0f} ms, "
          f"file = {vec_path.stat().st_size / 1e6:.1f} MB")

    # Prebuild buffers so we measure scan cost, not I/O or gathering.
    raw = vec_path.read_bytes()
    all_ids = list(range(1, args.total + 1))
    live_sorted = sorted(live_ids)
    live_buf = b"".join(
        raw[(fid - 1) * VECTOR_BYTES: fid * VECTOR_BYTES] for fid in live_sorted
    )

    rng = random.Random(7)
    queries = [
        encode_text(f"what is the {rng.choice(SUBJECTS)}")
        for _ in range(args.queries)
    ]

    all_times, live_times = [], []
    for q in queries:
        t = time.perf_counter()
        scan_buffer(raw, all_ids, q, args.limit)
        all_times.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        scan_buffer(live_buf, live_sorted, q, args.limit)
        live_times.append((time.perf_counter() - t) * 1000)

    def pct(xs, p):
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))]

    report = {
        "total": args.total,
        "live": args.live,
        "live_ratio": round(args.live / args.total, 4),
        "vectors_mb": round(vec_path.stat().st_size / 1e6, 1),
        "scan_all_p50_ms": round(pct(all_times, 0.5), 3),
        "scan_all_p99_ms": round(pct(all_times, 0.99), 3),
        "scan_live_p50_ms": round(pct(live_times, 0.5), 3),
        "scan_live_p99_ms": round(pct(live_times, 0.99), 3),
        "speedup_p50": round(pct(all_times, 0.5) / max(1e-9, pct(live_times, 0.5)), 2),
    }

    print("\n" + "=" * 60)
    print("PHASE 0 — LIVE-SET MEASUREMENT")
    print("=" * 60)
    print(f"total facts      : {args.total:,}")
    print(f"live facts       : {args.live:,}  ({100*report['live_ratio']:.1f}%)")
    print(f"vectors.bin      : {report['vectors_mb']} MB")
    print(f"scan ALL  p50/p99: {report['scan_all_p50_ms']} / {report['scan_all_p99_ms']} ms")
    print(f"scan LIVE p50/p99: {report['scan_live_p50_ms']} / {report['scan_live_p99_ms']} ms")
    print(f"speedup (p50)    : {report['speedup_p50']}x")
    verdict = ("LIVE-ONLY SCAN SUFFICES (<=50K live) — no ANN needed"
               if args.live <= 50_000 else
               "live set >50K; sublinear index may be needed")
    print(f"\nVERDICT: {verdict}")
    print("=" * 60)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nReport written to {args.json}")


if __name__ == "__main__":
    main()
