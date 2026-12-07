"""Evaluation harness for fact extraction.

Compares the validated facts produced by :func:`mem_gods.extract.extract` against
hand-labelled expected facts for a small set of transcript fixtures. Runs with a
fake (deterministic) extractor by default so it exercises the validation and
normalisation path without a model; pass ``--real`` to drive it through the
Cactus/Needle extractor when one is installed.

Run:  python -m mem_gods.extraction_eval
  or: python scripts/eval_extraction.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any

from mem_gods.extract import ExtractedFact, extract
from mem_gods.transcript import Turn

# ---------------------------------------------------------------------------
# Fixtures: each case has transcript turns, the raw tool calls a model would
# emit (possibly noisy, exercising _validate normalisation), and the facts we
# expect to survive validation.
# ---------------------------------------------------------------------------

CASES: list[dict[str, Any]] = [
    {
        "name": "bare_value_gets_rebuilt",
        "turns": [("user", "we moved the deploy target to fly.io")],
        "replies": [
            {
                "name": "remember_fact",
                "arguments": {
                    "statement": "fly.io",
                    "subject": "Deploy_Target",
                    "predicate": "Deploy Target",
                    "object": "fly.io",
                    "confidence": 0.92,
                },
            }
        ],
        "expected": [
            {
                "statement": "deploy target is fly.io",
                "subject": "deploy target",
                "predicate": "deploy_target",
                "object": "fly.io",
            }
        ],
    },
    {
        "name": "clean_phrase_passes_through",
        "turns": [("user", "storage is Postgres 16")],
        "replies": [
            {
                "name": "remember_fact",
                "arguments": {
                    "statement": "Storage is Postgres 16.",
                    "subject": "storage",
                    "predicate": "storage_engine",
                    "object": "Postgres 16",
                    "confidence": 0.9,
                },
            }
        ],
        "expected": [
            {
                "statement": "Storage is Postgres 16.",
                "subject": "storage",
                "predicate": "storage_engine",
                "object": "Postgres 16",
            }
        ],
    },
    {
        "name": "malformed_call_is_dropped",
        "turns": [("user", "hello")],
        "replies": [
            {"name": "remember_fact", "arguments": {"statement": 42}},
            {
                "name": "remember_fact",
                "arguments": {
                    "statement": "Releases ship from main.",
                    "subject": "releases",
                    "predicate": "release_branch",
                    "object": "main",
                    "confidence": 0.8,
                },
            },
        ],
        "expected": [
            {
                "statement": "Releases ship from main.",
                "subject": "releases",
                "predicate": "release_branch",
                "object": "main",
            }
        ],
    },
    {
        "name": "empty_list_yields_nothing",
        "turns": [("user", "just chatting")],
        "replies": [],
        "expected": [],
    },
    {
        "name": "array_of_facts_expands",
        "turns": [("user", "we use tabs and pytest")],
        "replies": [
            {
                "name": "remember_fact",
                "arguments": {
                    "facts": [
                        {
                            "statement": "Indent with tabs.",
                            "subject": "indent style",
                            "predicate": "indent_style",
                            "object": "tabs",
                            "confidence": 0.7,
                        },
                        {
                            "statement": "Tests use pytest.",
                            "subject": "test framework",
                            "predicate": "test_framework",
                            "object": "pytest",
                            "confidence": 0.7,
                        },
                    ]
                },
            }
        ],
        "expected": [
            {
                "statement": "Indent with tabs.",
                "subject": "indent style",
                "predicate": "indent_style",
                "object": "tabs",
            },
            {
                "statement": "Tests use pytest.",
                "subject": "test framework",
                "predicate": "test_framework",
                "object": "pytest",
            },
        ],
    },
]


class FakeExtractor:
    """Deterministic extractor: returns the case's canned replies."""

    def __init__(self, replies):
        self.replies = replies

    def call(self, tools, prompt):
        return list(self.replies)


def _fact_key(fact: ExtractedFact | dict) -> tuple:
    if isinstance(fact, ExtractedFact):
        return (fact.statement, fact.subject, fact.predicate, fact.object)
    return (fact["statement"], fact["subject"], fact["predicate"], fact["object"])


def run_case(case: dict[str, Any], model=None) -> dict[str, Any]:
    turns = [Turn(role, text, i) for i, (role, text) in enumerate(case["turns"])]
    if model is None:
        model = FakeExtractor(case["replies"])
    actual = extract(turns, model)
    expected = case["expected"]

    actual_keys = [_fact_key(f) for f in actual]
    expected_keys = [_fact_key(e) for e in expected]

    # Precision/recall over statement sets.
    actual_set = set(actual_keys)
    expected_set = set(expected_keys)
    tp = len(actual_set & expected_set)
    precision = tp / len(actual_set) if actual_set else (1.0 if not expected_set else 0.0)
    recall = tp / len(expected_set) if expected_set else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 1.0

    return {
        "name": case["name"],
        "passed": actual_set == expected_set,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "actual": [asdict(f) for f in actual],
        "expected": expected,
    }


def run(model_factory=None) -> dict[str, Any]:
    results = []
    for case in CASES:
        model = model_factory(case) if model_factory is not None else None
        results.append(run_case(case, model))
    passed = sum(1 for r in results if r["passed"])
    return {
        "cases": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate fact extraction.")
    ap.add_argument("--json", help="write full report to this path")
    ap.add_argument("--real", action="store_true", help="use the Cactus/Needle extractor")
    args = ap.parse_args(argv)

    model_factory = None
    if args.real:
        try:
            from mem_gods.needle import NeedleExtractor

            extractor = NeedleExtractor()
            model_factory = lambda case: extractor
        except Exception as exc:  # noqa: BLE001
            print(f"real extractor unavailable ({exc}); using fake", file=sys.stderr)

    report = run(model_factory)
    print("=" * 60)
    print("MEM_GODS EXTRACTION EVALUATION")
    print("=" * 60)
    for r in report["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['name']}: p={r['precision']} r={r['recall']} f1={r['f1']}")
        if not r["passed"]:
            print(f"         actual:   {r['actual']}")
            print(f"         expected: {r['expected']}")
    print("-" * 60)
    print(f"  {report['passed']}/{report['cases']} cases passed")
    print("=" * 60)

    if args.json:
        from pathlib import Path

        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nFull report written to {args.json}")

    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

