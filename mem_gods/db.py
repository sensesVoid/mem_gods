"""Database open and schema bootstrap for mem_gods.

The scope directory holds ``memory.db`` (SQLite, WAL) and, once Task 3 lands,
``vectors.bin``. SQLite is the source of truth; everything else is derived.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1
DB_NAME = "memory.db"
BUSY_TIMEOUT_MS = 5000
MMAP_SIZE = 268435456

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class UnsupportedStorage(ValueError):
    """The scope directory cannot host a WAL database (synced or network path)."""


def _journal_mode(conn: sqlite3.Connection) -> str:
    row = conn.execute("PRAGMA journal_mode").fetchone()
    return str(row[0]).lower() if row else ""


def check_wal_supported(conn: sqlite3.Connection, path: Path) -> None:
    """Refuse to run where WAL silently degrades.

    A scope on OneDrive, Dropbox or SMB reports a different journal mode after
    the ``journal_mode=WAL`` pragma; continuing would corrupt quietly, so this
    raises instead of falling back to ``delete``.
    """
    mode = _journal_mode(conn)
    if mode != "wal":
        raise UnsupportedStorage(
            f"{path} does not support SQLite WAL (journal_mode={mode!r}). "
            "Move the memory scope off a synced or network path."
        )


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def open_db(scope_dir: Path) -> sqlite3.Connection:
    """Open (creating if needed) the memory database for a scope directory."""
    scope_dir = Path(scope_dir)
    scope_dir.mkdir(parents=True, exist_ok=True)
    path = scope_dir / DB_NAME

    # isolation_level=None: autocommit, so explicit transactions in Task 6 are
    # the only transactions and busy_timeout governs every write.
    conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    # Named-column rows everywhere: callers index by column name, not position.
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute(f"PRAGMA mmap_size={MMAP_SIZE}")

    check_wal_supported(conn, path)
    init_schema(conn)
    return conn
