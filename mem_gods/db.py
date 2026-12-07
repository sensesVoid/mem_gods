"""Database open and schema bootstrap for mem_gods.

The scope directory holds ``memory.db`` (SQLite, WAL). SQLite is the source of truth;
hypervectors are stored on the ``fact`` row.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import suppress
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


def _rebuild_doc_fts(conn: sqlite3.Connection) -> None:
    """Repair an empty FTS index over a non-empty doc_chunk table."""
    chunks = conn.execute("SELECT COUNT(*) FROM doc_chunk").fetchone()[0]
    indexed = conn.execute("SELECT COUNT(*) FROM doc_chunk_fts").fetchone()[0]
    if chunks and not indexed:
        conn.execute("INSERT INTO doc_chunk_fts(doc_chunk_fts) VALUES('rebuild')")


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply additive migrations to databases created by older versions."""
    fact_cols = {row[1] for row in conn.execute("PRAGMA table_info(fact)")}
    if "vec" not in fact_cols:
        conn.execute("ALTER TABLE fact ADD COLUMN vec BLOB")

    episode_cols = {row[1] for row in conn.execute("PRAGMA table_info(episode)")}
    if "consumed_at" not in episode_cols:
        conn.execute("ALTER TABLE episode ADD COLUMN consumed_at INTEGER")
        # The old batch extractor processed episodes in id order and stamped
        # every fact with the first of them, so everything up to the newest
        # referenced episode is already done. Mark it, or the upgrade would
        # re-extract (and duplicate) the whole history on the next Stop.
        conn.execute(
            "UPDATE episode SET consumed_at = CAST(strftime('%s','now') AS INTEGER) * 1000"
            " WHERE consumed_at IS NULL AND id <= COALESCE("
            "  (SELECT MAX(episode_id) FROM fact WHERE episode_id IS NOT NULL), 0)"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_episode_unconsumed"
        " ON episode(scope, created_at) WHERE consumed_at IS NULL"
    )

    delivery_cols = {row[1] for row in conn.execute("PRAGMA table_info(delivery)")}
    if "created_at" not in delivery_cols:
        conn.execute("ALTER TABLE delivery ADD COLUMN created_at INTEGER")
    # The view's ``*`` was expanded when it was created, so a pre-vec view does
    # not expose the new column. Recreate it if needed.
    view_cols = {row[1] for row in conn.execute("PRAGMA table_info(fact_current)")}
    if "vec" not in view_cols:
        conn.execute("DROP VIEW IF EXISTS fact_current")
        conn.execute("CREATE VIEW fact_current AS SELECT * FROM fact WHERE tx_to IS NULL")

    _rebuild_doc_fts(conn)


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    _migrate(conn)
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
    _restrict_permissions(path)
    return conn


def _restrict_permissions(path: Path) -> None:
    """Owner-only, best effort: the database holds transcript text.

    SQLite creates the file with the process umask (commonly 0644), which on a
    shared machine lets another local user read everything memory has stored.
    Windows inherits per-user ACLs, so this only matters on POSIX.
    """
    if os.name == "nt":
        return
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        with suppress(OSError):
            os.chmod(candidate, 0o600)
