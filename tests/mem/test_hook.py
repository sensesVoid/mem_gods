"""Task 11: the hook delivers memory on every event without a tool call."""

from pathlib import Path

from mem_gods.db import open_db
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
