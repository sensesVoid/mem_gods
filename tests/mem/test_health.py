"""The session-start health probe: bounded, quiet unless something is wrong."""

from mem_gods.db import open_db
from mem_gods.health import problems
from mem_gods.vectors import VectorStore, encode_text


def _add(conn, fact_id, statement, vec=True):
    conn.execute(
        "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver, vec)"
        " VALUES (?,?,?,?,?,?,?)",
        (fact_id, statement, "fact", 1, 1, 1,
         encode_text(statement) if vec else None),
    )


def test_healthy_scope_reports_nothing(tmp_path):
    scope = tmp_path / "scope"
    conn = open_db(scope)
    _add(conn, 1, "Releases ship from main.")
    VectorStore(scope / "vectors.bin").append(1, encode_text("Releases ship from main."))

    assert problems(conn, scope) == []
    conn.close()


def test_missing_row_vectors_are_reported(tmp_path):
    scope = tmp_path / "scope"
    conn = open_db(scope)
    _add(conn, 1, "Releases ship from main.", vec=False)

    assert any("no row vector" in p for p in problems(conn, scope))
    conn.close()


def test_sidecar_that_cannot_cover_the_rows_is_reported(tmp_path):
    scope = tmp_path / "scope"
    conn = open_db(scope)
    _add(conn, 1, "First.", vec=False)
    _add(conn, 2, "Second.", vec=False)
    VectorStore(scope / "vectors.bin").append(1, encode_text("First."))  # only one slot

    assert any("covers 1 of 2" in p for p in problems(conn, scope))
    conn.close()


def test_malformed_sidecar_is_reported(tmp_path):
    scope = tmp_path / "scope"
    conn = open_db(scope)
    _add(conn, 1, "Releases ship from main.")
    (scope / "vectors.bin").write_bytes(b"\x00" * 7)

    assert any("not a whole number" in p for p in problems(conn, scope))
    conn.close()
