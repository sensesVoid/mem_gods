"""Shared fixtures for mem_gods tests."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqac.format import CartridgeHeader, Entry, write_cartridge
from sqac.store import KIND_FACT, KIND_SKILL, KIND_TURN

from mem_gods.db import SCHEMA_VERSION, open_db
from mem_gods.vectors import VectorStore, encode_text

SCOPE_NOW = 1_700_000_000_000


@pytest.fixture
def repo(tmp_path):
    """A real git repository, so scope resolution is exercised against git."""
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(
        ["git", "init", "-q", str(root)],
        check=True,
        capture_output=True,
    )
    return root


def _make_scope(root):
    scope_dir = root / "scope"
    conn = open_db(scope_dir)
    return conn, VectorStore(scope_dir / "vectors.bin"), str(scope_dir)


@pytest.fixture
def empty(tmp_path):
    """An open, seeded-empty scope: no facts, no state, no vectors."""
    conn, vectors, scope = _make_scope(tmp_path)
    yield conn, vectors, scope
    conn.close()


@pytest.fixture
def seeded(tmp_path):
    """A scope with current beliefs, one retired belief, state and a skill."""
    conn, vectors, scope = _make_scope(tmp_path)

    def add_fact(fact_id, statement, tx_to=None):
        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, tx_to, enc_ver)"
            " VALUES (?,?,?,?,?,?,?)",
            (fact_id, statement, "fact", SCOPE_NOW, SCOPE_NOW, tx_to, SCHEMA_VERSION),
        )
        vectors.append(fact_id, encode_text(statement))

    add_fact(1, "The deploy target is the staging blue cluster.")
    add_fact(2, "The deploy target is retired production.", tx_to=SCOPE_NOW + 1000)
    add_fact(3, "Releases ship from the main branch.")
    add_fact(4, "Never force-push to main.")
    add_fact(5, "Storage is Postgres 16.")

    conn.execute(
        "INSERT INTO agent_state (scope, section, key, body, updated_at) VALUES (?,?,?,?,?)",
        (scope, "identity", "", "You are a careful engineer.", SCOPE_NOW),
    )
    conn.execute(
        "INSERT INTO agent_state (scope, section, key, body, updated_at) VALUES (?,?,?,?,?)",
        (scope, "preference", "indent", "Prefer tabs over spaces.", SCOPE_NOW),
    )
    conn.execute(
        "INSERT INTO skill (name, body, pattern, trigger_keys, version) VALUES (?,?,?,?,?)",
        ("deploy", "Run make deploy.", "procedure", '["deploy","release"]', 1),
    )

    yield conn, vectors, scope
    conn.close()


@dataclass
class FactPair:
    """Two competing beliefs about the same thing, in one scope."""

    conn: object
    old_id: int
    new_id: int


@pytest.fixture
def pair(tmp_path):
    conn = open_db(tmp_path / "scope")

    def add(fact_id, statement):
        conn.execute(
            "INSERT INTO fact (id, statement, kind, valid_from, tx_from, enc_ver)"
            " VALUES (?,?,?,?,?,?)",
            (fact_id, statement, "fact", SCOPE_NOW, SCOPE_NOW, SCHEMA_VERSION),
        )

    add(1, "The deploy target is staging.")
    add(2, "The deploy target is production.")
    yield FactPair(conn, 1, 2)
    conn.close()


class StubModel:
    """Stands in for a tool-calling extractor; records what it was asked."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def call(self, tools, prompt):
        self.calls.append((tools, prompt))
        return self.replies


FACT_CALL = {
    "name": "remember_fact",
    "arguments": {
        "statement": "deploy target is fly.io",
        "subject": "deploy target",
        "predicate": "deploy_target",
        "object": "fly.io",
        "confidence": 0.92,
    },
}


@pytest.fixture
def stub_model():
    return StubModel([FACT_CALL])


@pytest.fixture
def stub_model_refusing():
    """Returns nothing rather than guessing — the extractor's defined silence."""
    return StubModel([])


@pytest.fixture
def stub_model_bad_args():
    return StubModel([{"name": "remember_fact", "arguments": {"statement": 42}}])


@pytest.fixture
def transcript(tmp_path):
    """A two-line JSONL transcript, as a harness writes it."""
    path = tmp_path / "transcript.jsonl"
    path.write_text(
        '{"role":"user","content":"hello","ts":1000}\n'
        '{"role":"assistant","content":"hi","ts":1001}\n',
        encoding="utf-8",
    )
    return path


@pytest.fixture
def seeded_scope(seeded):
    """The seeded scope as a directory the hook can open itself."""
    return Path(seeded[2])


@pytest.fixture
def tmp_db(tmp_path):
    """An open scope as (connection, vector store), for importer tests."""
    scope_dir = tmp_path / "scope"
    conn = open_db(scope_dir)
    yield conn, VectorStore(scope_dir / "vectors.bin")
    conn.close()


def _cartridge_entry(kind, content, mem_id):
    return Entry(
        key_bits=bytearray(128),
        payload={
            "content": content,
            "key_norm": content.lower(),
            "meta": {"mem_id": mem_id},
            "source": "fixture",
            "kind": kind,
            "trust": 0.9,
        },
        kind=kind,
    )


@pytest.fixture
def cartridge_fixture(tmp_path):
    """Two facts, one skill, one turn — the four importable kinds."""
    path = tmp_path / "test.sqac"
    write_cartridge(path, CartridgeHeader(name="test"), {}, [
        _cartridge_entry(KIND_FACT, "Deploy target is staging.", "m1"),
        _cartridge_entry(KIND_FACT, "Releases ship from main.", "m2"),
        _cartridge_entry(KIND_SKILL, "Run make deploy.", "m3"),
        _cartridge_entry(KIND_TURN, "user asked about deploy", "m4"),
    ])
    return path


@pytest.fixture
def vault_fixture(tmp_path):
    path = tmp_path / "vault.sqac"
    header = CartridgeHeader(name="vault", extra={"store_type": "vault"})
    write_cartridge(path, header, {}, [
        _cartridge_entry(KIND_FACT, "Secret rotation window is Tuesday.", "v1"),
    ])
    return path
