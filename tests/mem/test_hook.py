"""Task 11: the hook delivers memory on every event without a tool call."""

import io
import json
import sys
from pathlib import Path

import mem_gods.hook as hook_module
from mem_gods.db import UnsupportedStorage, open_db
from mem_gods.hook import handle
from mem_gods.render import MAX_HOOK_CHARS


def count_episodes(scope):
    conn = open_db(Path(scope))
    try:
        return conn.execute("SELECT count(*) FROM episode").fetchone()[0]
    finally:
        conn.close()


def count_delivery(scope):
    conn = open_db(Path(scope))
    try:
        return conn.execute("SELECT count(*) FROM delivery").fetchone()[0]
    finally:
        conn.close()


def test_user_prompt_submit_returns_nested_context(seeded_scope):
    out = handle({"hook_event_name": "UserPromptSubmit", "prompt": "deploy target?",
                  "cwd": str(seeded_scope)})
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert out["hookSpecificOutput"]["additionalContext"]


def test_session_start_injects_t0(seeded_scope):
    out = handle({"hook_event_name": "SessionStart", "cwd": str(seeded_scope)})
    assert out["hookSpecificOutput"]["additionalContext"]


def test_stop_records_episode(seeded_scope, transcript):
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(seeded_scope)})
    assert count_episodes(seeded_scope) >= 1


def test_payload_never_exceeds_cap(seeded_scope):
    out = handle({"hook_event_name": "UserPromptSubmit", "prompt": "x" * 8000,
                  "cwd": str(seeded_scope)})
    assert len(out["hookSpecificOutput"]["additionalContext"]) <= MAX_HOOK_CHARS


def test_unknown_event_is_a_silent_noop(seeded_scope):
    assert handle({"hook_event_name": "Notification"}) == {}


def test_t1_injection_is_logged(seeded_scope):
    handle({"hook_event_name": "UserPromptSubmit", "prompt": "deploy target?",
            "session_id": "s1", "cwd": str(seeded_scope)})
    assert count_delivery(seeded_scope) >= 1


def test_main_explains_an_unusable_scope_on_stderr(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise UnsupportedStorage("scope lives on a synced drive")

    monkeypatch.setattr(hook_module, "open_db", refuse)
    monkeypatch.setattr(
        sys, "stdin",
        io.StringIO(json.dumps({"hook_event_name": "SessionStart", "cwd": "."})),
    )

    assert hook_module.main() == 0
    assert "scope lives on a synced drive" in capsys.readouterr().err


def test_stop_with_model_extracts_fact(seeded_scope, transcript, stub_model):
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(seeded_scope), "session_id": "s1"}, model=stub_model)
    conn = open_db(Path(seeded_scope))
    try:
        found = conn.execute(
            "SELECT count(*) FROM fact WHERE statement='deploy target is fly.io'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert found == 1


def test_stop_with_model_extracts_every_fact(seeded_scope, transcript):
    import conftest

    model = conftest.StubModel([conftest.FACT_CALL, conftest.FACT_CALL])
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(seeded_scope), "session_id": "s1"}, model=model)
    conn = open_db(Path(seeded_scope))
    try:
        found = conn.execute(
            "SELECT count(*) FROM fact WHERE statement='deploy target is fly.io'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert found == 2


def test_session_start_warns_on_stderr_when_degraded(seeded_scope, capsys):
    out = handle({"hook_event_name": "SessionStart", "cwd": str(seeded_scope)})

    assert "memory degraded" in capsys.readouterr().err
    assert out["hookSpecificOutput"]["additionalContext"]


def test_session_start_is_quiet_when_healthy(tmp_path, capsys):
    from mem_gods.vectors import encode_text

    scope = tmp_path / "healthy"
    conn = open_db(scope)
    conn.execute(
        "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver, vec)"
        " VALUES (1,?,?,?,?,?,?)",
        ("Releases ship from main.", "fact", 1, 1, 1,
         encode_text("Releases ship from main.")),
    )
    conn.close()

    handle({"hook_event_name": "SessionStart", "cwd": str(scope)})

    assert "degraded" not in capsys.readouterr().err
