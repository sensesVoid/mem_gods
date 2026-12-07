"""Task 1: doc tables and the FTS5 index that keeps chunks searchable."""

from mem_gods.db import open_db


def _doc_id(conn):
    conn.execute("INSERT INTO doc (scope, path, updated_at) VALUES ('s','a.md',1)")
    return conn.execute("SELECT id FROM doc").fetchone()[0]


def test_open_creates_doc_tables(tmp_path):
    conn = open_db(tmp_path)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    assert {"doc", "doc_chunk", "doc_link", "doc_chunk_fts"} <= names


def test_chunk_insert_is_searchable_and_delete_clears_it(tmp_path):
    conn = open_db(tmp_path)
    doc_id = _doc_id(conn)
    conn.execute(
        "INSERT INTO doc_chunk (doc_id, ordinal, text, token_count, vec)"
        " VALUES (?,?,?,?,?)", (doc_id, 0, "deploy target is staging", 5, b"x" * 128))
    chunk_id = conn.execute("SELECT id FROM doc_chunk").fetchone()[0]
    hit = conn.execute(
        "SELECT rowid FROM doc_chunk_fts WHERE doc_chunk_fts MATCH 'deploy'").fetchall()
    assert [r[0] for r in hit] == [chunk_id]
    conn.execute("DELETE FROM doc_chunk WHERE id=?", (chunk_id,))
    assert conn.execute(
        "SELECT count(*) FROM doc_chunk_fts WHERE doc_chunk_fts MATCH 'deploy'"
    ).fetchone()[0] == 0
