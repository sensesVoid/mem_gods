# Benchmarks

Measurements from `scripts/bench_hybrid.py` and `scripts/eval_drift.py`.

## Live-set scan (1M facts, 40K live / 960K superseded)

| Metric | Value |
|---|---|
| total facts | 1,000,000 |
| live facts | 40,000 (4.0%) |
| vectors.bin size | 128.0 MB |
| scan ALL p50/p99 | 2374.7 / 2833.0 ms |
| scan LIVE p50/p99 | 94.3 / 117.4 ms |
| speedup (p50) | 25.2x |

Verdict: live-only scan suffices (≤50K live); no ANN needed.

![scan latency](assets/bench_scan.png)

## 200K facts, 50K live / 150K superseded

| Metric | Value |
|---|---|
| scan ALL p50/p99 | 461.9 / 618.1 ms |
| scan LIVE p50/p99 | 116.4 / 169.0 ms |
| speedup (p50) | 4.0x |

## Context rot (eval_drift)

Baseline (10 topics, 0 noise): avg precision 0.1, coverage 1.0, MRR 1.0, top-1 100%, stale leakage 0.0, latency p50/p99 0.581/0.747 ms.

| noise | facts | mrr | top1 | stale_leak | p50 ms |
|---|---|---|---|---|---|
| 0 | 20 | 1.0 | 1.0 | 0.0 | 0.64 |
| 50 | 70 | 1.0 | 1.0 | 0.0 | 1.926 |
| 500 | 520 | 1.0 | 1.0 | 0.0 | 6.44 |
| 2000 | 2020 | 1.0 | 1.0 | 0.0 | 24.089 |

Verdict: PASS — no measurable drift/rot on baseline.

![context rot](assets/bench_rot.png)

## Hook end-to-end (Rust binary)

100K facts (25K live): e2e p50/p99 = 101.0 / 111.9 ms (process spawn + DB open + live-only scan + render). Output context 9133 chars.
PY
echo done