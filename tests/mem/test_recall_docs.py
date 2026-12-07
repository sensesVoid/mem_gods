"""Task 3: doc chunks join T1 recall after FTS narrowing and vector rerank."""

from mem_gods.db import open_db
from mem_gods.recall import recall
from mem_gods.vectors import encode_text


def _doc(conn, path, title):
    conn.execute(
        "INSERT INTO doc (scope, path, title, updated_at) VALUES ('s',?,?,1)",
        (path, title),
    )
    return conn.execute("SELECT id FROM doc WHERE path=?", (path,)).fetchone()[0]


def _chunk(conn, doc_id, text):
    conn.execute(
        "INSERT INTO doc_chunk (doc_id, ordinal, text, token_count, vec)"
        " VALUES (?,?,?,?,?)",
        (doc_id, 0, text, 6, encode_text(text)),
    )


def test_t1_returns_a_doc_chunk_for_a_matching_query(tmp_path):
    conn = open_db(tmp_path / "scope")
    doc_id = _doc(conn, "a.md", "A")
    _chunk(conn, doc_id, "The deploy target is staging.")
    hits = recall(conn, "s", "deploy target")
    assert any(h.kind == "doc" and h.id == 1 for h in hits)
    conn.close()


def test_doc_hits_rank_below_facts(tmp_path):
    conn = open_db(tmp_path / "scope")
    conn.execute(
        "INSERT INTO fact (statement, kind, valid_from, tx_from, enc_ver, vec)"
        " VALUES (?,?,?,?,?,?)",
        ("The deploy target is staging.", "fact", 1, 1, 1,
         encode_text("The deploy target is staging.")),
    )
    doc_id = _doc(conn, "a.md", "A")
    _chunk(conn, doc_id, "The deploy target is staging.")
    hits = recall(conn, "s", "deploy target")
    assert hits[0].kind == "fact"
    conn.close()


def test_doc_recall_expands_linked_documents(tmp_path):
    conn = open_db(tmp_path / "scope")
    a = _doc(conn, "a.md", "Deploy")
    b = _doc(conn, "b.md", "Rollback")
    _chunk(conn, a, "The deploy target is staging.")
    _chunk(conn, b, "Run the rollback procedure.")
    conn.execute(
        "INSERT INTO doc_link (src_doc_id, dst_doc_id, kind) VALUES (?,?,?)",
        (a, b, "link"),
    )
    hits = recall(conn, "s", "deploy target")
    assert any(h.kind == "doc" and h.id == 2 for h in hits)
    conn.close()


def test_fts_syntax_characters_do_not_raise(tmp_path):
    conn = open_db(tmp_path / "scope")
    assert recall(conn, "s", 'deploy AND "target" * :') == []
    conn.close()
