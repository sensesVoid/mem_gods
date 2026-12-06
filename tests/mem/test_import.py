"""Task 10: bring an existing cartridge into SQLite without duplicating it."""

import pytest

from mem_gods.import_cartridge import import_cartridge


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
