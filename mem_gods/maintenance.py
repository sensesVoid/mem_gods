"""Self-maintenance that the hook runs itself — agents never call anything.

The hypervector on each fact is derived state. Rows written by older versions
lack it, and readers fall back to the sidecar for those rows. This backfills
them a bounded batch at a time, so the fast row-vector path takes over by
itself. A fully migrated scope does no work at all: the partial index on NULL
vectors makes the "anything missing?" probe cheap.
"""

from __future__ import annotations

import os
import sqlite3

from mem_gods.vectors import encode_text

BATCH = 5000
DAY_MS = 86_400_000
PRUNE_INTERVAL_MS = DAY_MS
DEFAULT_RETENTION_DAYS = 30


def backfill_row_vectors(conn: sqlite3.Connection, limit: int | None = BATCH) -> int:
    """Store ``vec`` for facts that lack it; return how many rows were filled.

    ``limit=None`` does the whole remaining backlog (the offline ``compact``
    command); the hook uses the default batch so session end stays bounded.
    """
    sql = "SELECT id, statement FROM fact WHERE vec IS NULL ORDER BY id"
    params: tuple[object, ...] = ()
    if limit is not None:
        sql += " LIMIT ?"
        params = (limit,)
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return 0

    own_tx = not conn.in_transaction
    if own_tx:
        conn.execute("BEGIN IMMEDIATE")
    try:
        for row in rows:
            conn.execute(
                "UPDATE fact SET vec=? WHERE id=?",
                (encode_text(row["statement"]), row["id"]),
            )
        if own_tx:
            conn.execute("COMMIT")
    except BaseException:
        if own_tx:
            conn.execute("ROLLBACK")
        raise
    return len(rows)


def retention_days() -> int:
    raw = os.environ.get("MEM_GODS_RETENTION_DAYS", "").strip()
    try:
        days = int(raw) if raw else DEFAULT_RETENTION_DAYS
    except ValueError:
        return DEFAULT_RETENTION_DAYS
    return days if days > 0 else DEFAULT_RETENTION_DAYS


def prune(conn: sqlite3.Connection, now_ms: int, days: int) -> dict[str, int]:
    """Age out what nothing depends on; the databases otherwise grow forever.

    Episodes a fact points at are kept: provenance outlives raw text. Open
    tensions are kept for the human decision they are waiting on.
    """
    cutoff = now_ms - days * DAY_MS
    return {
        "episode": conn.execute(
            "DELETE FROM episode WHERE created_at < ? AND id NOT IN"
            " (SELECT episode_id FROM fact WHERE episode_id IS NOT NULL)",
            (cutoff,),
        ).rowcount,
        "delivery": conn.execute(
            "DELETE FROM delivery WHERE created_at IS NOT NULL AND created_at < ?",
            (cutoff,),
        ).rowcount,
        "job": conn.execute(
            "DELETE FROM job WHERE created_at < ?", (cutoff,)
        ).rowcount,
        "tension": conn.execute(
            "DELETE FROM tension WHERE status != 'open' AND created_at < ?",
            (cutoff,),
        ).rowcount,
    }


def prune_if_due(conn: sqlite3.Connection, now_ms: int, days: int | None = None):
    """Prune at most once a day, so a busy Stop stays cheap."""
    row = conn.execute("SELECT value FROM meta WHERE key='prune_at'").fetchone()
    try:
        last = int(row[0]) if row else 0
    except (TypeError, ValueError):
        last = 0
    if now_ms - last < PRUNE_INTERVAL_MS:
        return None

    removed = prune(conn, now_ms, retention_days() if days is None else days)
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('prune_at', ?)"
        " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(now_ms),),
    )
    return removed
