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


def _skills(hits):
    return [h for h in hits if h.kind == "skill"]


def test_a_trigger_matches_whole_words_only(seeded):
    assert not _skills(recall(*seeded, query="they prematurely released it"))
    assert _skills(recall(*seeded, query="deploy this now"))


def test_an_explicit_skill_id_injects_that_body(seeded):
    hits = _skills(recall(*seeded, query="follow skill 1 for this"))
    assert len(hits) == 1
    assert hits[0].id == 1
    assert "make deploy" in hits[0].text
    assert hits[0].why == "T1:skill#1"


def test_only_one_implicit_skill_fits_a_turn(seeded):
    conn = seeded[0]
    for name in ("deploy checklist", "deploy rollback", "deploy hotfix"):
        conn.execute(
            "INSERT INTO skill (name, body, pattern, trigger_keys, version)"
            " VALUES (?,?,?,?,?)",
            (name, f"Body for {name}.", "procedure", '["deploy"]', 1),
        )

    hits = _skills(recall(*seeded, query="deploy"))

    assert len(hits) == 1  # the rest wait for a turn that names them


def test_a_long_skill_body_is_clipped_not_dropped(seeded, monkeypatch):
    import mem_gods.recall as recall_module

    monkeypatch.setattr(recall_module, "SKILL_BODY_TOKENS", 20)
    seeded[0].execute(
        "UPDATE skill SET body=? WHERE id=1",
        ("\n".join(f"step {i}: do the thing" for i in range(40)),),
    )

    hits = _skills(recall(*seeded, query="deploy"))

    assert len(hits) == 1
    assert hits[0].text.endswith("[truncated]")
    assert hits[0].text.splitlines()[-2].startswith("step ")  # cut on a line


def test_a_retired_skill_cannot_be_referenced(seeded):
    seeded[0].execute("UPDATE skill SET retired_at=1 WHERE id=1")

    assert _skills(recall(*seeded, query="follow skill 1")) == []


def test_a_malformed_trigger_list_does_not_break_the_turn(seeded):
    seeded[0].execute("UPDATE skill SET trigger_keys='not json' WHERE id=1")

    assert recall(*seeded, query="deploy")
