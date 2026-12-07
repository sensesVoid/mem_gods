"""mem-gods compact: backfill row vectors (sidecar no longer maintained)."""

from mem_gods.cli import compact
from mem_gods.db import open_db
from mem_gods.vectors import encode_text


def _seed(scope_dir):
    conn = open_db(scope_dir)

    def add(fact_id, statement, with_vec):
        vec = encode_text(statement) if with_vec else None
        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver, vec)"
            " VALUES (?,?,?,?,?,?,?)",
            (fact_id, statement, "fact", 1, 1, 1, vec),
        )

    add(1, "The deploy target is staging.", with_vec=True)
    add(2, "Releases ship from main.", with_vec=False)
    add(4, "Storage is Postgres.", with_vec=True)  # id 3 is a gap
    conn.commit()
    conn.close()


def test_compact_backfills_row_vectors(tmp_path):
    scope = tmp_path / "scope"
    _seed(scope)

    report = compact(scope)
    assert report["backfilled"] == 1

    conn = open_db(scope)
    rows = conn.execute("SELECT id, vec FROM fact ORDER BY id").fetchall()
    assert all(r["vec"] is not None for r in rows)
    assert {r["id"]: bytes(r["vec"]) for r in rows}[2] == encode_text(
        "Releases ship from main."
    )
    conn.close()

    # The sidecar is no longer rebuilt by compact; row vectors are the source.
    conn = open_db(scope)
    rows = conn.execute("SELECT id, vec FROM fact ORDER BY id").fetchall()
    assert {r["id"]: bytes(r["vec"]) for r in rows}[2] == encode_text(
        "Releases ship from main."
    )
    conn.close()


def test_compact_is_idempotent(tmp_path):
    scope = tmp_path / "scope"
    _seed(scope)
    compact(scope)
    assert compact(scope)["backfilled"] == 0


def test_docs_status_and_manual_ingest(tmp_path, capsys, monkeypatch):
    from mem_gods.cli import main

    scope = tmp_path / "scope"
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "deploy.md").write_text("The deploy target is staging.\nSee [[rollback]].", encoding="utf-8")
    (notes / "rollback.md").write_text("Run make rollback.", encoding="utf-8")
    monkeypatch.setenv("MEM_GODS_NOTES_DIR", str(notes))

    assert main(["docs", "--scope", str(scope)]) == 0
    empty = capsys.readouterr().out
    assert "docs      : 0" in empty

    assert main(["docs", "--ingest", "--scope", str(scope)]) == 0
    out = capsys.readouterr().out
    assert "ingested  : 2 documents" in out
    assert "docs      : 2" in out
    assert "links     : 1" in out

    conn = open_db(scope)
    assert conn.execute("SELECT count(*) FROM doc").fetchone()[0] == 2
    assert conn.execute("SELECT count(*) FROM doc_link").fetchone()[0] == 1
    conn.close()


def test_docs_json_output(tmp_path, capsys, monkeypatch):
    import json

    from mem_gods.cli import main

    scope = tmp_path / "scope"
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "deploy.md").write_text("The deploy target is staging.", encoding="utf-8")
    monkeypatch.setenv("MEM_GODS_NOTES_DIR", str(notes))

    assert main(["docs", "--ingest", "--json", "--scope", str(scope)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["docs"] == 1
    assert payload["chunks"] == 1
    assert payload["ingest"]["docs"] == 1


def test_docs_watch_runs_a_cycle(tmp_path, capsys, monkeypatch):
    import json

    from mem_gods.cli import docs_watch

    scope = tmp_path / "scope"
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "deploy.md").write_text("The deploy target is staging.", encoding="utf-8")
    monkeypatch.setenv("MEM_GODS_NOTES_DIR", str(notes))

    assert docs_watch(scope, interval=0, iterations=1, as_json=True) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["docs"] == 1
    assert payload["ingest"]["docs"] == 1


def test_skill_lists_ids_and_prints_a_body(tmp_path, capsys):
    from mem_gods.cli import main

    scope = tmp_path / "scope"
    conn = open_db(scope)
    conn.execute(
        "INSERT INTO skill (name, body, pattern, trigger_keys, version)"
        " VALUES (?,?,?,?,?)",
        ("Deploy procedure", "Run make deploy.\nThen watch.", "procedure", '["deploy"]', 1),
    )
    conn.execute(
        "INSERT INTO skill (name, body, pattern, trigger_keys, version, retired_at)"
        " VALUES (?,?,?,?,?,?)",
        ("Old", "gone", "procedure", '["old"]', 1, 5),
    )
    conn.close()

    assert main(["skill", "--scope", str(scope)]) == 0
    listing = capsys.readouterr().out
    assert "Deploy procedure" in listing
    assert "Old" not in listing  # retired skills are not offered

    assert main(["skill", "1", "--scope", str(scope)]) == 0
    assert capsys.readouterr().out == "Run make deploy.\nThen watch.\n"

    assert main(["skill", "99", "--scope", str(scope)]) == 1
