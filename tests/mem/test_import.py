"""Task 10: bring an existing cartridge into SQLite without duplicating it."""

import json

import pytest

from mem_gods.import_cartridge import import_cartridge
from mem_gods.recall import recall


def test_kinds_map_to_tables(cartridge_fixture, tmp_db):
    rep = import_cartridge(cartridge_fixture, *tmp_db, scope="test")
    assert rep.facts == 2 and rep.skills == 1 and rep.episodes == 1


def test_import_is_idempotent(cartridge_fixture, tmp_db):
    import_cartridge(cartridge_fixture, *tmp_db, scope="test")
    rep = import_cartridge(cartridge_fixture, *tmp_db, scope="test")
    assert rep.skipped == 4


def test_vault_cartridge_refuses(cartridge_fixture, vault_fixture, tmp_db):
    with pytest.raises(ValueError):
        import_cartridge(vault_fixture, *tmp_db, scope="test")


def test_secret_facts_are_refused_and_prose_is_redacted(tmp_path, tmp_db):
    import conftest
    from sqac.format import CartridgeHeader, write_cartridge

    path = tmp_path / "leaky.sqac"
    write_cartridge(path, CartridgeHeader(name="leaky"), {}, [
        conftest._cartridge_entry(
            conftest.KIND_FACT, "api key is AKIAIOSFODNN7EXAMPLE", "s1"
        ),
        conftest._cartridge_entry(
            conftest.KIND_TURN, "export KEY=AKIAIOSFODNN7EXAMPLE", "s2"
        ),
    ])

    rep = import_cartridge(path, *tmp_db, scope="test")

    assert rep.facts == 0
    assert rep.skipped == 1
    conn = tmp_db[0]
    statements = [row["statement"] for row in conn.execute("SELECT statement FROM fact")]
    assert not any("AKIAIOSFODNN7EXAMPLE" in s for s in statements)
    raw = conn.execute("SELECT raw FROM episode").fetchone()["raw"]
    assert "AKIAIOSFODNN7EXAMPLE" not in raw
    assert "[REDACTED]" in raw


def test_a_fact_already_live_is_not_stored_twice(tmp_path, tmp_db):
    import conftest
    from sqac.format import CartridgeHeader, write_cartridge

    conn = tmp_db[0]
    conn.execute(
        "INSERT INTO fact (statement, kind, valid_from, tx_from, enc_ver)"
        " VALUES (?,?,?,?,?)",
        ("Deploy target is staging.", "fact", 1, 1, 1),
    )
    path = tmp_path / "duplicate.sqac"
    write_cartridge(path, CartridgeHeader(name="duplicate"), {}, [
        conftest._cartridge_entry(
            conftest.KIND_FACT, "Deploy target is staging.", "d1"
        ),
    ])

    rep = import_cartridge(path, *tmp_db, scope="test")

    assert rep.facts == 0
    assert rep.skipped == 1
    count = conn.execute(
        "SELECT count(*) FROM fact WHERE statement='Deploy target is staging.'"
    ).fetchone()[0]
    assert count == 1


def test_a_superseded_identical_statement_does_not_block_the_import(tmp_path, tmp_db):
    import conftest
    from sqac.format import CartridgeHeader, write_cartridge

    conn = tmp_db[0]
    conn.execute(
        "INSERT INTO fact (statement, kind, valid_from, tx_from, tx_to, enc_ver)"
        " VALUES (?,?,?,?,?,?)",
        ("Deploy target is staging.", "fact", 1, 1, 2, 1),
    )
    from mem_gods.vectors import encode_text

    tmp_db[1].append(1, encode_text("Deploy target is staging."))
    path = tmp_path / "again.sqac"
    write_cartridge(path, CartridgeHeader(name="again"), {}, [
        conftest._cartridge_entry(
            conftest.KIND_FACT, "Deploy target is staging.", "a1"
        ),
    ])

    rep = import_cartridge(path, *tmp_db, scope="test")

    assert rep.facts == 1  # the old row is history, not a live duplicate


def test_an_imported_skill_gets_a_name_and_trigger_keys(tmp_path, tmp_db):
    import conftest
    from sqac.format import CartridgeHeader, write_cartridge

    path = tmp_path / "skill.sqac"
    write_cartridge(path, CartridgeHeader(name="skill"), {}, [
        conftest._cartridge_entry(
            conftest.KIND_SKILL,
            "# Deploy procedure\nRun make deploy, then watch the logs.",
            "k1",
        ),
    ])

    import_cartridge(path, *tmp_db, scope="test")

    conn = tmp_db[0]
    row = conn.execute("SELECT name, body, trigger_keys FROM skill").fetchone()
    assert row["name"] == "Deploy procedure"
    assert row["body"].startswith("# Deploy procedure")
    assert "deploy" in json.loads(row["trigger_keys"])


def test_an_imported_skill_is_findable_by_its_trigger(tmp_path, tmp_db):
    import conftest
    from sqac.format import CartridgeHeader, write_cartridge

    path = tmp_path / "skill.sqac"
    write_cartridge(path, CartridgeHeader(name="skill"), {}, [
        conftest._cartridge_entry(conftest.KIND_SKILL, "Deploy procedure\nRun it.", "k1"),
    ])
    import_cartridge(path, *tmp_db, scope="test")

    hits = recall(tmp_db[0], tmp_db[1], "test", query="ready to deploy?")

    assert any(h.kind == "skill" for h in hits)
