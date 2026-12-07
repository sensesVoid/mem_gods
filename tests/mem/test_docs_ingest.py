"""Task 2: ingest markdown/plain text into docs, chunks, vectors, and links."""

from pathlib import Path

from mem_gods.db import open_db
from mem_gods.docs import chunk_text, extract_links, ingest
from mem_gods.recall import estimate_tokens


def test_chunk_text_respects_the_cap_and_keeps_all_words():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 50 for i in range(20))
    chunks = chunk_text(text, max_tokens=40)
    assert chunks and all(estimate_tokens(c) <= 40 for c in chunks)
    assert "Paragraph 0" in " ".join(chunks)
    assert "Paragraph 19" in " ".join(chunks)


def test_extract_links_finds_wikilinks_and_markdown():
    text = "See [[Deploy Target]] and [notes](notes/ops.md) and [[Deploy Target]]."
    assert extract_links(text) == ["Deploy Target", "notes/ops.md"]


def test_extract_links_finds_reference_style_links():
    text = (
        "See [notes][ops], [ops], and [ops][].\n\n"
        '[ops]: <notes/ops.md> "Ops"\n'
        "[unused]: notes/unused.md\n"
    )
    assert extract_links(text) == ["notes/ops.md"]


def test_extract_links_finds_multiline_reference_definitions():
    text = "See [ops].\n\n[ops]:\n  <notes/ops.md>\n"
    assert extract_links(text) == ["notes/ops.md"]


def test_ingest_resolves_reference_style_links(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "deploy.md").write_text(
        "See [ops][runbook].\n\n[runbook]: rollback.md\n", encoding="utf-8"
    )
    (notes / "rollback.md").write_text("Run make rollback.", encoding="utf-8")
    conn = open_db(tmp_path / "scope")
    assert ingest(conn, "s", 1, roots=[notes])["links"] == 1
    conn.close()


def test_ingest_stores_docs_chunks_and_links(tmp_path):
    scope = tmp_path / "scope"
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "deploy.md").write_text(
        "# Deploy\n\nThe deploy target is staging.\n\nSee [[Rollback]].", encoding="utf-8"
    )
    (notes / "rollback.md").write_text(
        "# Rollback\n\nRun make rollback.", encoding="utf-8"
    )
    conn = open_db(scope)
    report = ingest(conn, str(scope), now=1, roots=[notes])
    assert report["docs"] == 2 and report["chunks"] >= 2 and report["links"] == 1
    assert conn.execute("SELECT count(*) FROM doc_link").fetchone()[0] == 1
    conn.close()


def test_ingest_is_idempotent_and_updates_changed_files(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    path = notes / "a.md"
    path.write_text("first version", encoding="utf-8")
    conn = open_db(tmp_path / "scope")
    assert ingest(conn, "s", 1, roots=[notes])["docs"] == 1
    assert ingest(conn, "s", 2, roots=[notes])["docs"] == 0
    path.write_text("second version", encoding="utf-8")
    assert ingest(conn, "s", 3, roots=[notes])["docs"] == 1
    text = conn.execute("SELECT text FROM doc_chunk").fetchone()[0]
    assert "second" in text
    conn.close()


def test_ingest_normalizes_relative_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("notes").mkdir()
    Path("notes/a.md").write_text("deploy", encoding="utf-8")
    conn = open_db(Path("scope"))
    assert ingest(conn, "s", 1, roots=[Path("notes")])["docs"] == 1
    assert ingest(conn, "s", 2, roots=[Path("notes")])["docs"] == 0
    conn.close()


def test_ingest_removes_deleted_files_and_broken_links(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("[[gone]]", encoding="utf-8")
    (notes / "b.md").write_text("b", encoding="utf-8")
    conn = open_db(tmp_path / "scope")
    ingest(conn, "s", 1, roots=[notes])
    (notes / "b.md").unlink()
    report = ingest(conn, "s", 2, roots=[notes])
    assert report["deleted"] == 1
    assert conn.execute("SELECT count(*) FROM doc").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM doc_link").fetchone()[0] == 0
    conn.close()


def test_a_new_target_completes_an_existing_link(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("See [[b]].", encoding="utf-8")
    conn = open_db(tmp_path / "scope")
    assert ingest(conn, "s", 1, roots=[notes])["links"] == 0
    (notes / "b.md").write_text("b", encoding="utf-8")
    assert ingest(conn, "s", 2, roots=[notes])["links"] == 1
    conn.close()


def test_ingest_removes_a_doc_that_becomes_unreadable(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    path = notes / "a.md"
    path.write_text("deploy", encoding="utf-8")
    conn = open_db(tmp_path / "scope")
    assert ingest(conn, "s", 1, roots=[notes])["docs"] == 1
    path.write_bytes(b"\xff\xfe\xfa")
    assert ingest(conn, "s", 2, roots=[notes])["skipped"] == 1
    assert conn.execute("SELECT count(*) FROM doc").fetchone()[0] == 0
    conn.close()


def test_ingest_skips_non_utf8_and_huge_files(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "bad.md").write_bytes(b"\xff\xfe\xfa")
    (notes / "huge.md").write_text("x" * 2_000_000, encoding="utf-8")
    conn = open_db(tmp_path / "scope")
    report = ingest(conn, "s", 1, roots=[notes])
    assert report["docs"] == 0 and report["skipped"] == 2
    conn.close()
