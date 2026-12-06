"""Measure memory drift and context rot in mem_gods, and how well the design
resists them.

Drift = recalled memory diverges from current truth (superseded beliefs leak,
stale facts rank above fresh ones). Context rot = recall quality degrading as
the store grows / gets noisy. This harness builds a controlled scope, runs the
real recall path, and reports:

  - stale_leakage_rate : fraction of returned items that are superseded beliefs
  - precision          : fraction of returned items that are relevant to query
  - coverage           : fraction of ground-truth current facts that appear
  - budget_adherence   : max tokens injected vs T1 budget (800)
  - latency_p50/p99    : per-query recall latency (ms)

It also sweeps noise volume to produce a "rot curve": precision vs store size.

Run: python scripts/eval_drift.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mem_gods.db import open_db
from mem_gods.recall import TIER_BUDGETS, recall
from mem_gods.vectors import VectorStore, encode_text

SCOPE_NOW = 1_700_000_000_000
SCHEMA_VERSION = 1

# Distinct subject domains so queries don't all collide on shared wording.
# Each: (subject, current_value, old_value)
DOMAINS = [
    ("deploy target", "staging blue cluster", "retired production"),
    ("storage engine", "Postgres 16", "MySQL 5.7"),
    ("primary language", "Rust", "Python"),
    ("indent style", "tabs", "spaces"),
    ("release branch", "main", "develop"),
    ("test framework", "pytest", "unittest"),
    ("ci provider", "GitHub Actions", "Jenkins"),
    ("cloud region", "us-east-1", "eu-west-1"),
    ("queue broker", "RabbitMQ", "Kafka"),
    ("cache layer", "Redis 7", "Memcached"),
]


def build_scope(root: Path, n_topics: int, n_noise: int, *, supersede: bool = True):
    """Build a scope with n_topics (each: one current + one superseded fact)
    plus n_noise unrelated facts. Returns (conn, vectors, scope_str, ground_truth).
    """
    scope_dir = root / "scope"
    if scope_dir.exists():
        shutil.rmtree(scope_dir)
    scope_dir.mkdir(parents=True, exist_ok=True)
    conn = open_db(scope_dir)
    vectors = VectorStore(scope_dir / "vectors.bin")

    fact_id = 1
    ground_truth: dict[str, set[int]] = {}
    topics: list[tuple[str, int, int]] = []

    for t in range(n_topics):
        subject, cur_val, old_val = DOMAINS[t % len(DOMAINS)]
        cur_stmt = f"The {subject} is {cur_val}."
        old_stmt = f"The {subject} is {old_val}."
        cur_id = fact_id
        old_id = fact_id + 1
        fact_id += 2

        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, tx_to, enc_ver) "
            "VALUES (?,?,?,?,?,?,?)",
            (cur_id, cur_stmt, "fact", SCOPE_NOW, SCOPE_NOW, None, SCHEMA_VERSION),
        )
        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, tx_to, enc_ver) "
            "VALUES (?,?,?,?,?,?,?)",
            (old_id, old_stmt, "fact", SCOPE_NOW, SCOPE_NOW,
             (SCOPE_NOW + 1000) if supersede else None, SCHEMA_VERSION),
        )
        vectors.append(cur_id, encode_text(cur_stmt))
        vectors.append(old_id, encode_text(old_stmt))

        query = f"what is the {subject}"
        ground_truth[query] = {cur_id}
        topics.append((subject, cur_id, old_id))

    # noise facts: unrelated statements
    for i in range(n_noise):
        stmt = f"Noise fact number {i}: the weather in city {i % 50} is mild today."
        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, tx_to, enc_ver) "
            "VALUES (?,?,?,?,?,?,?)",
            (fact_id, stmt, "fact", SCOPE_NOW, SCOPE_NOW, None, SCHEMA_VERSION),
        )
        vectors.append(fact_id, encode_text(stmt))
        fact_id += 1

    conn.commit()
    return conn, vectors, str(scope_dir), ground_truth, topics


def run_queries(conn, vectors, scope, ground_truth):
    results = []
    latencies = []
    for query, expected_ids in ground_truth.items():
        t0 = time.perf_counter()
        hits = recall(conn, vectors, scope, query, tier="T1")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        returned_ids = {h.id for h in hits}
        # rank of the first expected fact (1-based); 0 if absent
        first_rank = 0
        for rank, h in enumerate(hits, start=1):
            if h.id in expected_ids:
                first_rank = rank
                break
        stale = 0
        for h in hits:
            row = conn.execute("SELECT tx_to FROM fact WHERE id=?", (h.id,)).fetchone()
            if row is not None and row["tx_to"] is not None:
                stale += 1

        relevant = len(returned_ids & expected_ids)
        total = len(hits)
        coverage = len(returned_ids & expected_ids) / max(1, len(expected_ids))
        precision = relevant / total if total else 1.0
        tokens = sum(h.tokens for h in hits)

        results.append({
            "query": query,
            "returned": sorted(returned_ids),
            "expected": sorted(expected_ids),
            "n_returned": total,
            "stale_leaked": stale,
            "precision": round(precision, 4),
            "coverage": round(coverage, 4),
            "first_expected_rank": first_rank,
            "expected_in_top1": first_rank == 1,
            "expected_in_top3": 1 <= first_rank <= 3,
            "tokens": tokens,
            "over_budget": tokens > TIER_BUDGETS["T1"],
            "latency_ms": round(dt_ms, 3),
        })
    return results, latencies


def aggregate(results, latencies):
    n = len(results)
    if n == 0:
        return {}
    total_returned = sum(r["n_returned"] for r in results)
    total_stale = sum(r["stale_leaked"] for r in results)
    precisions = [r["precision"] for r in results]
    coverages = [r["coverage"] for r in results]
    ranks = [r["first_expected_rank"] for r in results]
    mrr = statistics.fmean(1.0 / r for r in ranks if r > 0) if any(r > 0 for r in ranks) else 0.0
    top1 = sum(1 for r in results if r["expected_in_top1"]) / n
    top3 = sum(1 for r in results if r["expected_in_top3"]) / n
    over = sum(1 for r in results if r["over_budget"])
    return {
        "n_queries": n,
        "avg_precision": round(statistics.fmean(precisions), 4),
        "min_precision": round(min(precisions), 4),
        "avg_coverage": round(statistics.fmean(coverages), 4),
        "mrr": round(mrr, 4),
        "expected_top1_rate": round(top1, 4),
        "expected_top3_rate": round(top3, 4),
        "stale_leakage_rate": round(total_stale / max(1, total_returned), 4),
        "queries_over_budget": over,
        "max_tokens_injected": max((r["tokens"] for r in results), default=0),
        "latency_p50_ms": round(statistics.median(latencies), 3),
        "latency_p99_ms": round(sorted(latencies)[int(0.99 * len(latencies)) - 1], 3)
        if len(latencies) > 1 else round(latencies[0], 3),
        "latency_max_ms": round(max(latencies), 3),
    }


def rot_curve(root: Path, noise_levels, n_topics=10):
    curve = []
    for n_noise in noise_levels:
        conn, vectors, scope, gt, _ = build_scope(root / f"noise_{n_noise}", n_topics, n_noise)
        try:
            results, lats = run_queries(conn, vectors, scope, gt)
            agg = aggregate(results, lats)
            agg["n_noise"] = n_noise
            agg["n_facts"] = n_topics * 2 + n_noise
            curve.append(agg)
        finally:
            conn.close()
    return curve


def supersession_test(root: Path, n_topics=5):
    conn, vectors, scope, gt, _ = build_scope(
        root / "supersede", n_topics, 0, supersede=False
    )
    before = aggregate(*run_queries(conn, vectors, scope, gt))

    for _subject, cur_id, old_id in []:
        pass
    # supersede the old facts
    # mark every other-belief (old) fact superseded: those whose statement contains old values
    # simpler: supersede fact ids 2,4,6,... (the old ones)
    for i in range(2, n_topics * 2 + 1, 2):
        conn.execute("UPDATE fact SET tx_to=? WHERE id=?", (SCOPE_NOW + 2000, i))
    conn.commit()

    after = aggregate(*run_queries(conn, vectors, scope, gt))
    conn.close()
    return {"before_supersession": before, "after_supersession": after}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write full report to this path")
    ap.add_argument("--topics", type=int, default=10)
    ap.add_argument("--noise", type=int, nargs="+", default=[0, 50, 500, 2000])
    args = ap.parse_args()

    root = Path("eval_drift_work")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    report = {}

    conn, vectors, scope, gt, _ = build_scope(root / "baseline", args.topics, 0, supersede=True)
    try:
        results, lats = run_queries(conn, vectors, scope, gt)
        report["baseline"] = {"aggregate": aggregate(results, lats), "per_query": results}
    finally:
        conn.close()

    report["rot_curve"] = rot_curve(root, args.noise, n_topics=args.topics)
    report["supersession"] = supersession_test(root, n_topics=args.topics)

    print("=" * 70)
    print("MEM_GODS DRIFT / CONTEXT-ROT EVALUATION")
    print("=" * 70)
    b = report["baseline"]["aggregate"]
    print(f"\nBaseline ({args.topics} topics, 0 noise, supersession ON):")
    print(f"  avg precision        : {b['avg_precision']}")
    print(f"  avg coverage         : {b['avg_coverage']}")
    print(f"  MRR (1/rank)         : {b['mrr']}")
    print(f"  expected in top-1    : {b['expected_top1_rate']}")
    print(f"  expected in top-3    : {b['expected_top3_rate']}")
    print(f"  stale leakage rate   : {b['stale_leakage_rate']}")
    print(f"  queries over budget  : {b['queries_over_budget']}/{b['n_queries']}")
    print(f"  max tokens injected  : {b['max_tokens_injected']} (budget {TIER_BUDGETS['T1']})")
    print(f"  latency p50/p99      : {b['latency_p50_ms']} / {b['latency_p99_ms']} ms")

    print("\nRot curve (precision vs noise volume):")
    print(f"  {'noise':>7} {'facts':>7} {'mrr':>8} {'top1':>6} {'stale_leak':>11} {'p50ms':>8}")
    for c in report["rot_curve"]:
        print(f"  {c['n_noise']:>7} {c['n_facts']:>7} {c['mrr']:>8} "
              f"{c['expected_top1_rate']:>6} {c['stale_leakage_rate']:>11} {c['latency_p50_ms']:>8}")

    s = report["supersession"]
    print("\nSupersession effectiveness:")
    print(f"  before: mrr={s['before_supersession']['mrr']}  "
          f"top1={s['before_supersession']['expected_top1_rate']}  "
          f"stale_leak={s['before_supersession']['stale_leakage_rate']}")
    print(f"  after : mrr={s['after_supersession']['mrr']}  "
          f"top1={s['after_supersession']['expected_top1_rate']}  "
          f"stale_leak={s['after_supersession']['stale_leakage_rate']}")

    print("\n" + "=" * 70)
    baseline_ok = (b["stale_leakage_rate"] == 0.0 and b["avg_coverage"] == 1.0
                   and b["expected_top1_rate"] >= 0.9 and b["queries_over_budget"] == 0)
    print("VERDICT:", "PASS - no measurable drift/rot on baseline" if baseline_ok
          else "FAIL - drift or rot detected on baseline")
    print("=" * 70)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nFull report written to {args.json}")


if __name__ == "__main__":
    main()
