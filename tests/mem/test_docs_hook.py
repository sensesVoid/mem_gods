"""Task 4: SessionStart ingests documents without risking the session."""

import mem_gods.hook as hook_module
from mem_gods.db import open_db
from mem_gods.hook import handle


def test_session_start_ingests_markdown(tmp_path):
    (tmp_path / "notes.md").write_text(
        "# Notes\n\nThe deploy target is staging.", encoding="utf-8"
    )

    handle({"hook_event_name": "SessionStart", "cwd": str(tmp_path)})

    conn = open_db(tmp_path)
    assert conn.execute("SELECT count(*) FROM doc").fetchone()[0] == 1
    conn.close()


def test_ingest_failure_does_not_break_session_start(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(hook_module, "ingest", boom)

    out = handle({"hook_event_name": "SessionStart", "cwd": str(tmp_path)})

    assert out == {}
