"""Row vectors heal themselves on session end; no command is involved."""

from mem_gods.db import open_db
from mem_gods.hook import handle
from mem_gods.maintenance import DAY_MS, backfill_row_vectors, prune, prune_if_due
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


def test_stop_heals_a_legacy_scope(tmp_path, transcript):
    """The hook does the migration; an agent never runs a command."""
    scope = _scope_with_missing(tmp_path)
    conn = open_db(scope)
    before = conn.execute("SELECT COUNT(*) FROM fact WHERE vec IS NULL").fetchone()[0]
    conn.close()
    assert before > 0  # the fixture writes pre-vec rows, like an old scope

    handle({"hook_event_name": "Stop", "transcript_path": str(transcript),
            "cwd": str(scope)})

    conn = open_db(scope)
    after = conn.execute("SELECT COUNT(*) FROM fact WHERE vec IS NULL").fetchone()[0]
    conn.close()
    assert after == 0


def test_prune_keeps_episodes_that_facts_reference(tmp_path):
    old, now = 1_000, 10**15
    conn = open_db(tmp_path / "scope")
    for episode_id, created in ((1, old), (2, old), (3, now)):
        conn.execute(
            "INSERT INTO episode (id, scope, session, created_at, role, kind, raw, enc_ver)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (episode_id, "s", "s", created, "user", "turn", f"t{episode_id}", 1),
        )
    conn.execute(
        "INSERT INTO fact (episode_id, statement, kind, valid_from, tx_from, enc_ver)"
        " VALUES (1,'x','fact',1,1,1)"
    )
    conn.execute(
        "INSERT INTO delivery (turn_id, tier, item_kind, item_id, created_at)"
        " VALUES ('s:1','T1','fact',1,?)", (old,)
    )
    conn.execute(
        "INSERT INTO job (kind, payload, created_at) VALUES ('extract','{}',?)", (old,)
    )

    removed = prune(conn, now_ms=now, days=30)

    assert removed["episode"] == 1  # id 2: old and unreferenced
    assert removed["delivery"] == 1
    assert removed["job"] == 1
    ids = {row[0] for row in conn.execute("SELECT id FROM episode")}
    assert ids == {1, 3}  # provenance and recent text survive
    conn.close()


def test_prune_runs_at_most_once_a_day(tmp_path):
    now = 10**15
    conn = open_db(tmp_path / "scope")
    assert prune_if_due(conn, now, days=30) is not None
    assert prune_if_due(conn, now + 1_000, days=30) is None
    assert prune_if_due(conn, now + DAY_MS + 1, days=30) is not None
    conn.close()
