"""Task 1: schema creation, WAL bootstrap, and idempotent open."""

import pytest

import mem_gods.db as db
from mem_gods.db import open_db


def test_open_creates_schema(tmp_path):
    conn = open_db(tmp_path)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    assert {"episode", "fact", "skill", "task", "agent_state",
            "tension", "job", "delivery", "fact_current"} <= names


def test_open_is_idempotent(tmp_path):
    open_db(tmp_path).close()
    assert open_db(tmp_path).execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_busy_timeout_set(tmp_path):
    conn = open_db(tmp_path)
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 5000


def test_wal_unsupported_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_journal_mode", lambda c: "delete")
    with pytest.raises(db.UnsupportedStorage):
        open_db(tmp_path)
