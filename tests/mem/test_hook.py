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

    second = {
        "name": conftest.FACT_CALL["name"],
        "arguments": dict(
            conftest.FACT_CALL["arguments"],
            statement="releases ship from main",
            subject="release source",
            predicate="release_source",
            object="main",
        ),
    }
    model = conftest.StubModel([conftest.FACT_CALL, second])
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(seeded_scope), "session_id": "s1"}, model=model)
    conn = open_db(Path(seeded_scope))
    try:
        found = conn.execute(
            "SELECT count(*) FROM fact WHERE statement IN (?,?)",
            ("deploy target is fly.io", "releases ship from main"),
        ).fetchone()[0]
    finally:
        conn.close()
    assert found == 2


def test_fact_records_the_episode_it_came_from(tmp_path):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        '{"role":"user","content":"the deploy target is fly.io","ts":1}\n'
        '{"role":"assistant","content":"noted","ts":2}\n',
        encoding="utf-8",
    )

    class OnlyFlyIo:
        def call(self, tools, prompt):
            if "fly.io" not in prompt:
                return []
            return [{"arguments": {
                "statement": "the deploy target is fly.io",
                "subject": "deploy target", "predicate": "deploy_target",
                "object": "fly.io", "confidence": 0.9,
            }}]

    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(tmp_path)}, model=OnlyFlyIo())

    conn = open_db(tmp_path)
    try:
        row = conn.execute(
            "SELECT e.raw FROM fact f JOIN episode e ON e.id = f.episode_id"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None and "fly.io" in row["raw"]


def test_a_restated_fact_is_stored_once(tmp_path):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        '{"role":"user","content":"the deploy target is fly.io","ts":1}\n'
        '{"role":"assistant","content":"so the deploy target is fly.io","ts":2}\n',
        encoding="utf-8",
    )

    class Always:
        def call(self, tools, prompt):
            return [{"arguments": {
                "statement": "the deploy target is fly.io",
                "subject": "deploy target", "predicate": "deploy_target",
                "object": "fly.io", "confidence": 0.9,
            }}]

    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(tmp_path)}, model=Always())

    conn = open_db(tmp_path)
    try:
        found = conn.execute(
            "SELECT count(*) FROM fact WHERE statement='the deploy target is fly.io'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert found == 1


def test_stored_tool_output_is_redacted(tmp_path):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        '{"role":"user","content":"key is AKIAIOSFODNN7EXAMPLE","ts":1}\n',
        encoding="utf-8",
    )

    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(tmp_path)})

    conn = open_db(tmp_path)
    try:
        raw = conn.execute("SELECT raw FROM episode").fetchone()["raw"]
    finally:
        conn.close()
    assert "AKIAIOSFODNN7EXAMPLE" not in raw
    assert "[REDACTED]" in raw


def test_session_start_warns_on_stderr_when_degraded(tmp_path, capsys):
    scope = tmp_path / "scope"
    conn = open_db(scope)
    conn.execute(
        "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver, vec)"
        " VALUES (1, 'Releases ship from main.', 'fact', 1, 1, 1, NULL)"
    )
    conn.execute(
        "INSERT INTO agent_state (scope, section, key, body, updated_at) VALUES (?,?,?,?,?)",
        (str(scope), "identity", "", "You are a careful engineer.", 1),
    )
    conn.close()

    out = handle({"hook_event_name": "SessionStart", "cwd": str(scope)})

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


def test_session_start_drains_a_queued_extraction(tmp_path):
    import conftest

    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        '{"role":"user","content":"deploy target is fly.io","ts":1}\n',
        encoding="utf-8",
    )
    scope = tmp_path / "scope"

    # No extractor at Stop: the work waits instead of being dropped.
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(scope)})
    conn = open_db(scope)
    assert conn.execute(
        "SELECT count(*) FROM job WHERE kind='extract' AND done_at IS NULL"
    ).fetchone()[0] == 1
    conn.close()

    # The next session picks it up without anyone running a command.
    handle({"hook_event_name": "SessionStart", "cwd": str(scope)},
           model=conftest.StubModel([conftest.FACT_CALL]))

    conn = open_db(scope)
    try:
        assert conn.execute(
            "SELECT count(*) FROM fact WHERE statement='deploy target is fly.io'"
        ).fetchone()[0] == 1
        job = conn.execute("SELECT attempts, done_at FROM job").fetchone()
        assert job["attempts"] == 1 and job["done_at"] is not None
        assert conn.execute(
            "SELECT count(*) FROM episode WHERE consumed_at IS NULL"
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_a_failing_retry_is_abandoned_after_three_sessions(tmp_path, capsys):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"role":"user","content":"hello","ts":1}\n', encoding="utf-8")
    scope = tmp_path / "scope"
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(scope)})

    class Broken:
        def call(self, tools, prompt):
            raise RuntimeError("engine exploded")

    for _ in range(hook_module.JOB_MAX_ATTEMPTS):
        handle({"hook_event_name": "SessionStart", "cwd": str(scope)}, model=Broken())

    conn = open_db(scope)
    try:
        job = conn.execute("SELECT attempts, done_at FROM job").fetchone()
    finally:
        conn.close()
    assert job["attempts"] == hook_module.JOB_MAX_ATTEMPTS
    assert job["done_at"] is None  # never finished, and no longer retried
    assert "abandoned" in capsys.readouterr().err

    # A later session must not build an extractor for a job that gave up.
    calls = []

    class Counting:
        def call(self, tools, prompt):
            calls.append(prompt)
            return []

    handle({"hook_event_name": "SessionStart", "cwd": str(scope)}, model=Counting())
    assert calls == []

    # Its unread episodes are not silent: SessionStart health names them.
    err = capsys.readouterr().err
    assert "gave up after" in err
    assert "stay unread" in err


def test_session_start_does_not_touch_the_extractor_when_nothing_is_queued(
    seeded_scope, monkeypatch
):
    def boom():
        raise AssertionError("extractor built with an empty queue")

    monkeypatch.setattr(hook_module, "_needle_extractor", boom)

    out = handle({"hook_event_name": "SessionStart", "cwd": str(seeded_scope)})

    assert out["hookSpecificOutput"]["additionalContext"]


def test_retention_runs_from_stop_once_a_day(tmp_path, monkeypatch):
    import types

    clock = {"now": 1_700_000_000.0}
    monkeypatch.setattr(hook_module, "time", types.SimpleNamespace(time=lambda: clock["now"]))
    scope = tmp_path / "scope"
    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"role":"user","content":"first turn","ts":1}\n', encoding="utf-8")

    handle({"hook_event_name": "Stop", "transcript_path": str(transcript), "cwd": str(scope)})

    # Text from long ago that no fact points at.
    now_ms = int(clock["now"] * 1000)
    conn = open_db(scope)
    conn.execute(
        "INSERT INTO episode (id, scope, session, created_at, role, kind, raw, enc_ver)"
        " VALUES (999, ?, 'old', ?, 'user', 'turn', 'ancient text', 1)",
        (str(scope), now_ms - 40 * 86_400_000),
    )
    conn.close()

    # Next day, with a second real Stop: the stale episode goes, fresh ones stay.
    clock["now"] += 86_400 + 1
    transcript.write_text(
        '{"role":"user","content":"first turn","ts":1}\n'
        '{"role":"user","content":"second turn","ts":2}\n',
        encoding="utf-8",
    )
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript), "cwd": str(scope)})

    conn = open_db(scope)
    try:
        ids = {row[0] for row in conn.execute("SELECT id FROM episode")}
        prefs = {row[0] for row in conn.execute("SELECT raw FROM episode")}
        ran_at = conn.execute("SELECT value FROM meta WHERE key='prune_at'").fetchone()
    finally:
        conn.close()
    assert 999 not in ids
    assert "first turn" in prefs and "second turn" in prefs
    assert ran_at is not None

    # Another Stop an hour later does not prune again.
    before = int(clock["now"] * 1000)
    clock["now"] += 3_600
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript), "cwd": str(scope)})
    conn = open_db(scope)
    try:
        assert int(conn.execute("SELECT value FROM meta WHERE key='prune_at'").fetchone()[0]) == before
    finally:
        conn.close()


def test_session_start_stops_draining_when_the_budget_is_spent(tmp_path, monkeypatch):
    import types

    clock = {"time": 1_700_000_000.0, "monotonic": 0.0}
    monkeypatch.setattr(hook_module, "time", types.SimpleNamespace(
        time=lambda: clock["time"], monotonic=lambda: clock["monotonic"]))
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        "".join(
            f'{{"role":"user","content":"turn {i}","ts":1}}\n' for i in range(3)
        ),
        encoding="utf-8",
    )
    scope = tmp_path / "scope"
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(scope)})

    class Slow:
        def call(self, tools, prompt):
            clock["monotonic"] += hook_module.DRAIN_BUDGET_S  # every call eats the budget
            return []

    handle({"hook_event_name": "SessionStart", "cwd": str(scope)}, model=Slow())

    conn = open_db(scope)
    try:
        unread = conn.execute(
            "SELECT count(*) FROM episode WHERE consumed_at IS NULL"
        ).fetchone()[0]
        job = conn.execute("SELECT attempts, done_at FROM job").fetchone()
    finally:
        conn.close()
    assert unread == 2  # exactly one episode started, the rest deferred
    assert job["attempts"] == 0 and job["done_at"] is None  # progress, not failure

    # The next session continues where the deadline left off.
    handle({"hook_event_name": "SessionStart", "cwd": str(scope)}, model=Slow())
    conn = open_db(scope)
    try:
        assert conn.execute(
            "SELECT count(*) FROM episode WHERE consumed_at IS NULL"
        ).fetchone()[0] == 1
    finally:
        conn.close()


def test_a_prompt_naming_a_skill_id_injects_that_body(seeded_scope):
    conn = open_db(Path(seeded_scope))
    try:
        conn.execute(
            "INSERT INTO skill (name, body, pattern, trigger_keys, version)"
            " VALUES (?,?,?,?,?)",
            ("Rollback", "Run the rollback, then page the on-call.", "procedure",
             '["unrelated-trigger"]', 1),
        )
        skill_id = conn.execute("SELECT max(id) FROM skill").fetchone()[0]
    finally:
        conn.close()

    out = handle({
        "hook_event_name": "UserPromptSubmit",
        "cwd": str(seeded_scope),
        "session_id": "s1",
        "prompt": f"follow skill {skill_id} for this incident",
    })

    packet = out["hookSpecificOutput"]["additionalContext"]
    assert "Run the rollback, then page the on-call." in packet


def test_turn_ids_stay_distinct_when_a_session_id_has_like_wildcards(seeded_scope):
    """``a%b`` and ``aXb`` must not count each other's turns."""
    event = {"hook_event_name": "UserPromptSubmit", "cwd": str(seeded_scope),
             "prompt": "deploy target"}
    handle({**event, "session_id": "aXb"})
    handle({**event, "session_id": "a%b"})

    conn = open_db(Path(seeded_scope))
    try:
        ids = [r[0] for r in conn.execute("SELECT DISTINCT turn_id FROM delivery")]
    finally:
        conn.close()
    assert "a%b:1" in ids  # not "a%b:2" from counting aXb's turn


def test_an_abandoned_job_is_retried_once_the_cooldown_passes(tmp_path, capsys):
    import conftest

    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"role":"user","content":"hello","ts":1}\n', encoding="utf-8")
    scope = tmp_path / "scope"
    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(scope)})

    class Broken:
        def call(self, tools, prompt):
            raise RuntimeError("engine exploded")

    for _ in range(hook_module.JOB_MAX_ATTEMPTS):
        handle({"hook_event_name": "SessionStart", "cwd": str(scope)}, model=Broken())
    capsys.readouterr()

    # Nothing happens while the window is closed...
    calls = []

    class Counting:
        def call(self, tools, prompt):
            calls.append(prompt)
            return []

    handle({"hook_event_name": "SessionStart", "cwd": str(scope)}, model=Counting())
    assert calls == []

    # ...and the work resumes once it opens, without anyone running a command.
    conn = open_db(scope)
    try:
        conn.execute("UPDATE meta SET value='0' WHERE key LIKE 'extract.revive:%'")
    finally:
        conn.close()

    handle({"hook_event_name": "SessionStart", "cwd": str(scope)},
           model=conftest.StubModel([conftest.FACT_CALL]))

    conn = open_db(scope)
    try:
        job = conn.execute("SELECT attempts, done_at FROM job").fetchone()
        assert job["done_at"] is not None
    finally:
        conn.close()
