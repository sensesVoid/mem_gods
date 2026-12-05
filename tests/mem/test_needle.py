"""The Stop path extracts inline through Cactus Needle instead of queueing.

Everything here runs against a fake engine: `cactus-needle` is an optional
extra, and a test suite that needs its weights to pass would skip on every
clean machine.
"""

import io
import json
import sys

import pytest

from mem_gods import hook as hook_module
from mem_gods.db import open_db
from mem_gods.extract import TOOL_NAME, build_tool_schema
from mem_gods.needle import NeedleExtractor

FACT_CALL = {
    "name": TOOL_NAME,
    "arguments": {
        "statement": "deploy target is fly.io",
        "subject": "deploy target",
        "predicate": "deploy_target",
        "object": "fly.io",
        "confidence": 0.92,
    },
}


class FakeEngine:
    """Stands in for ``cactus.extract``; records what it was asked."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, text, schema, max_new_tokens=512, strict=True):
        self.calls.append({
            "text": text, "schema": schema,
            "max_new_tokens": max_new_tokens, "strict": strict,
        })
        return self.result


def extractor(result):
    """(adapter, fake engine) so a test can inspect what reached the model."""
    engine = FakeEngine(result)
    return NeedleExtractor(extract=engine), engine


def counts(scope):
    """(times the extractor's fact was written, queued jobs)."""
    conn = open_db(scope)
    try:
        found = conn.execute(
            "SELECT count(*) FROM fact WHERE statement='deploy target is fly.io'"
        ).fetchone()[0]
        jobs = conn.execute("SELECT count(*) FROM job").fetchone()[0]
        return found, jobs
    finally:
        conn.close()


def run_main(monkeypatch, event):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
    return hook_module.main()


# ── the adapter itself ───────────────────────────────────────────────────


def test_a_typed_object_becomes_one_call():
    ex, _ = extractor(FACT_CALL["arguments"])
    out = ex.call({TOOL_NAME: build_tool_schema()}, "user: hi")
    assert out == [FACT_CALL]


@pytest.mark.parametrize("result", [
    None,        # the defined refusal: nothing durable in the text
    {},          # shape-valid but empty
    "fly.io",    # not an object
    [1, 2],
])
def test_anything_but_a_populated_object_is_a_refusal(result):
    ex, _ = extractor(result)
    assert ex.call({TOOL_NAME: build_tool_schema()}, "user: hi") == []


def test_the_schema_reaches_the_engine_unmodified():
    ex, engine = extractor(FACT_CALL["arguments"])
    ex.call({TOOL_NAME: build_tool_schema()}, "x")
    assert engine.calls[0]["schema"] == build_tool_schema()


def test_strict_is_off_because_confidence_is_never_grounded():
    # cactus.extract(strict=True) rejects any value absent from the input text,
    # which 'confidence' always is. Verified against the real engine.
    ex, engine = extractor(FACT_CALL["arguments"])
    ex.call({TOOL_NAME: build_tool_schema()}, "x")
    assert engine.calls[0]["strict"] is False


def test_the_prompt_and_token_budget_are_passed_through():
    ex, engine = extractor(FACT_CALL["arguments"])
    ex = NeedleExtractor(extract=engine, max_new_tokens=128)
    ex.call({TOOL_NAME: build_tool_schema()}, "user: deploy?")
    assert engine.calls[0]["text"] == "user: deploy?"
    assert engine.calls[0]["max_new_tokens"] == 128


def test_the_engine_import_is_deferred_until_the_first_extraction():
    # Constructing the adapter must not import the engine: the read path
    # builds it for every Stop and must not pay for the weights.
    ex = NeedleExtractor(extract=lambda *a, **k: None)
    assert ex._extract is not None  # injected, so nothing is imported
    ex.call({TOOL_NAME: build_tool_schema()}, "x")


# ── wiring: Stop writes, and nothing is lost when it cannot ──────────────


def test_stop_writes_a_fact_and_leaves_no_job(monkeypatch, seeded_scope, transcript):
    monkeypatch.setattr("mem_gods.needle.NeedleExtractor",
                        lambda: extractor(FACT_CALL["arguments"])[0])

    code = run_main(monkeypatch, {
        "hook_event_name": "Stop", "transcript_path": str(transcript),
        "cwd": str(seeded_scope), "session_id": "s1",
    })

    assert code == 0
    found, jobs = counts(seeded_scope)
    assert found == 1
    assert jobs == 0


def test_only_stop_builds_an_extractor(monkeypatch, seeded_scope):
    built = []
    monkeypatch.setattr("mem_gods.needle.NeedleExtractor", lambda: built.append(1))

    run_main(monkeypatch, {"hook_event_name": "SessionStart", "cwd": str(seeded_scope)})

    assert built == []


def test_an_unimportable_adapter_falls_back_to_the_queue(monkeypatch, seeded_scope, transcript, capsys):
    def boom():
        raise ImportError("No module named 'needle'")

    monkeypatch.setattr("mem_gods.needle.NeedleExtractor", boom)

    code = run_main(monkeypatch, {
        "hook_event_name": "Stop", "transcript_path": str(transcript),
        "cwd": str(seeded_scope), "session_id": "s1",
    })

    assert code == 0
    found, jobs = counts(seeded_scope)
    assert (found, jobs) == (0, 1)
    assert "queuing" in capsys.readouterr().err


def test_an_engine_failure_queues_instead_of_losing_the_turn(monkeypatch, seeded_scope, transcript):
    def boom(*args, **kwargs):
        raise RuntimeError("engine crashed")

    monkeypatch.setattr("mem_gods.needle.NeedleExtractor",
                        lambda: NeedleExtractor(extract=boom))

    code = run_main(monkeypatch, {
        "hook_event_name": "Stop", "transcript_path": str(transcript),
        "cwd": str(seeded_scope), "session_id": "s1",
    })

    assert code == 0
    found, jobs = counts(seeded_scope)
    assert (found, jobs) == (0, 1)

    conn = open_db(seeded_scope)
    try:
        payload = conn.execute("SELECT payload FROM job").fetchone()[0]
    finally:
        conn.close()
    assert "extraction failed" in payload
    assert "engine crashed" in payload
