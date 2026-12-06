"""End-to-end latency of the Rust hook (mem-gods-hook) on a real scope.

Builds a scope with `total` facts (`live` current, the rest superseded) plus a
populated `vectors.bin`, then times the release binary on a UserPromptSubmit
event. This measures the full path — process spawn, DB open, vectors.bin read,
live-only scan, render — so we can see whether the O(total) file read still
matters at scale.

Run:
  python scripts/bench_hook_e2e.py --total 100000 --live 25000 --runs 20
  python scripts/bench_hook_e2e.py --total 500000 --live 50000 --runs 10
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mem_gods.db import open_db
from mem_gods.vectors import encode_text

SUBJECTS = [
    "deploy target", "storage engine", "primary language", "indent style",
    "release branch", "test framework", "ci provider", "cloud region",
    "queue broker", "cache layer",
]
VALUES = ["staging", "production", "postgres", "rust", "tabs", "main", "pytest"]
SCOPE_NOW = 1_700_000_000_000


def build_scope(scope_dir: Path, total: int, live: int, seed: int = 42):
    import shutil

    rng = random.Random(seed)
    if scope_dir.exists():
        shutil.rmtree(scope_dir)
    scope_dir.mkdir(parents=True, exist_ok=True)
    conn = open_db(scope_dir)
    rows = []
    vec_chunks = []
    for i in range(1, total + 1):
        subj = rng.choice(SUBJECTS)
        val = rng.choice(VALUES)
        stmt = f"The {subj} is {val} number {i}."
        tx_to = None if i <= live else SCOPE_NOW + i
        vec = encode_text(stmt)
        # Store the vector in the row (the O(live) read path) and keep the
        # sidecar too, so the bench exercises the same code the hook will.
        rows.append((i, stmt, "fact", SCOPE_NOW, SCOPE_NOW, tx_to, 1, vec))
        vec_chunks.append(vec)
    conn.executemany(
        "INSERT INTO fact (id, statement, kind, valid_from, tx_from, tx_to, enc_ver, vec) "
        "VALUES (?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.execute(
        "INSERT INTO agent_state (scope, section, key, body, updated_at) VALUES (?,?,?,?,?)",
        (str(scope_dir), "identity", "", "You are a careful engineer.", SCOPE_NOW),
    )
    conn.commit()
    conn.close()
    (scope_dir / "vectors.bin").write_bytes(b"".join(vec_chunks))


def ensure_binary(root: Path) -> Path:
    subprocess.run(
        ["cargo", "build", "--release", "-p", "mem-gods-hook", "--bin", "mem-gods-hook"],
        cwd=root, check=True,
    )
    exe = root / "target" / "release" / (
        "mem-gods-hook.exe" if os.name == "nt" else "mem-gods-hook"
    )
    assert exe.exists(), exe
    return exe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=100_000)
    ap.add_argument("--live", type=int, default=25_000)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--json", help="write report to this path")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    scope = root / "bench_hybrid_work" / "e2e" / "scope"
    print(f"Building scope: {args.total} facts ({args.live} live)...")
    t = time.perf_counter()
    build_scope(scope, args.total, args.live)
    print(f"  built in {time.perf_counter()-t:.0f} s")

    exe = ensure_binary(root)
    event = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "prompt": "what is the deploy target?",
    })
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(scope)}

    times = []
    out_len = 0
    for _ in range(args.runs):
        t = time.perf_counter()
        proc = subprocess.run(
            [str(exe)], input=event, cwd=str(scope),
            capture_output=True, text=True, encoding="utf-8", env=env,
            check=False,
        )
        times.append((time.perf_counter() - t) * 1000)
        out_len = len(proc.stdout or "")

    def pct(xs, p):
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))]

    report = {
        "total": args.total,
        "live": args.live,
        "runs": args.runs,
        "vectors_mb": round((scope / "vectors.bin").stat().st_size / 1e6, 1),
        "e2e_p50_ms": round(pct(times, 0.5), 3),
        "e2e_p99_ms": round(pct(times, 0.99), 3),
        "output_chars": out_len,
    }

    print("\n" + "=" * 60)
    print("HOOK END-TO-END LATENCY")
    print("=" * 60)
    print(f"total / live     : {args.total:,} / {args.live:,}")
    print(f"vectors.bin      : {report['vectors_mb']} MB")
    print(f"output context   : {out_len} chars")
    print(f"e2e p50 / p99    : {report['e2e_p50_ms']} / {report['e2e_p99_ms']} ms")
    print("  (includes process spawn + full-file read + live-only scan)")
    print("=" * 60)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"Report written to {args.json}")


if __name__ == "__main__":
    main()
