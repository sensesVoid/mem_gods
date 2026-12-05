"""Task 9: vault is never indexed, and secrets never become memories."""

from mem_gods.guard import is_indexable, looks_sensitive


def test_vault_rows_are_never_indexable():
    assert is_indexable("vault", "generic") is False
    assert is_indexable("memory", "fact") is True


def test_api_key_detected():
    assert looks_sensitive("sk-live-9f2a8c7b1d4e6f0a2b3c4d5e") is True


def test_plain_sentence_not_flagged():
    assert looks_sensitive("we deploy on Fridays") is False
