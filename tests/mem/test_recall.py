"""Task 4: tiered recall that assembles a packet under a token budget."""

from mem_gods.db import open_db
from mem_gods.recall import recall, record_delivery
from mem_gods.vectors import VectorStore, encode_text


def test_t1_respects_budget(seeded):
    hits = recall(*seeded, query="deploy target", budget_tokens=40)
    assert sum(h.tokens for h in hits) <= 40


def test_only_current_beliefs(seeded):
    hits = recall(*seeded, query="deploy target")
    assert all("retired" not in h.text for h in hits)


def test_t0_returns_agent_state_only(seeded):
    hits = recall(*seeded, query="", tier="T0")
    assert hits and all(h.kind == "agent" for h in hits)


def test_empty_store_returns_empty(empty):
    assert recall(*empty, query="anything") == []


def test_whitespace_query_returns_empty(seeded):
    assert recall(*seeded, query="   ") == []


def test_t1_uses_row_vectors_without_sidecar(tmp_path):
    """Vectors stored in fact.vec are read straight from SQLite (no vectors.bin)."""
    scope_dir = tmp_path / "scope"
    conn = open_db(scope_dir)
    stmt = "The deploy target is staging."
    conn.execute(
        "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver, vec)"
        " VALUES (?,?,?,?,?,?,?)",
        (1, stmt, "fact", 1, 1, 1, encode_text(stmt)),
    )
    conn.commit()
    vectors = VectorStore(scope_dir / "vectors.bin")  # deliberately empty
    hits = recall(conn, vectors, str(scope_dir), "deploy target")
    assert any(h.kind == "fact" and h.id == 1 for h in hits)
    conn.close()


def test_delivery_is_logged_append_only(seeded):
    conn = seeded[0]
    hits = recall(*seeded, query="deploy target", budget_tokens=40)
    record_delivery(conn, "s1:3", hits, "T1")
    assert conn.execute("SELECT count(*) FROM delivery").fetchone()[0] == len(hits)
