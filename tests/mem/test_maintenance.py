"""Row vectors heal themselves on session end; no command is involved."""

from mem_gods.db import open_db
from mem_gods.hook import handle
from mem_gods.maintenance import backfill_row_vectors
from mem_gods.vectors import encode_text


def _scope_with_missing(tmp_path):
    scope = tmp_path / "scope"
    conn = open_db(scope)
    for fact_id, statement, has_vec in (
        (1, "Deploys go to staging.", True),
        (2, "Releases ship from main.", False),
        (3, "Storage is Postgres.", False),
    ):
        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver, vec)"
            " VALUES (?,?,?,?,?,?,?)",
            (fact_id, statement, "fact", 1, 1, 1,
             encode_text(statement) if has_vec else None),
        )
    conn.close()
    return scope


def test_backfill_fills_only_missing(tmp_path):
    conn = open_db(_scope_with_missing(tmp_path))
    assert backfill_row_vectors(conn) == 2
    rows = conn.execute("SELECT id, vec FROM fact").fetchall()
    assert all(r["vec"] is not None for r in rows)
    assert {r["id"]: bytes(r["vec"]) for r in rows}[2] == encode_text(
        "Releases ship from main."
    )
    conn.close()


def test_backfill_is_a_noop_once_healed(tmp_path):
    conn = open_db(_scope_with_missing(tmp_path))
    backfill_row_vectors(conn)
    assert backfill_row_vectors(conn) == 0
    conn.close()


def test_backfill_respects_the_batch_limit(tmp_path):
    conn = open_db(_scope_with_missing(tmp_path))
    assert backfill_row_vectors(conn, limit=1) == 1
    remaining = conn.execute("SELECT COUNT(*) FROM fact WHERE vec IS NULL").fetchone()[0]
    assert remaining == 1
    conn.close()


def test_stop_heals_a_legacy_scope(seeded_scope, transcript):
    """The hook does the migration; an agent never runs a command."""
    conn = open_db(seeded_scope)
    before = conn.execute("SELECT COUNT(*) FROM fact WHERE vec IS NULL").fetchone()[0]
    conn.close()
    assert before > 0  # the fixture writes pre-vec rows, like an old scope

    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(seeded_scope)})

    conn = open_db(seeded_scope)
    after = conn.execute("SELECT COUNT(*) FROM fact WHERE vec IS NULL").fetchone()[0]
    conn.close()
    assert after == 0
