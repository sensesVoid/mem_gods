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
